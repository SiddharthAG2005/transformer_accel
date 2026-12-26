"""Unified MX-FlashAttn engine & drop-in PyTorch attention module."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .config import MXFlashAttnConfig
from .hadamard import fwht_last_dim
from .plumbing import apply_rope_hw, rms_norm_hw
from .quantize import (
    mx_mxfp4_qk_dot_aligned,
    mx_mxint5_qk_dot_aligned,
    quantize_mxfp4,
    quantize_mxint5,
    quantize_tensor,
)
from .softmax import attention_softmax_pv


def mx_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: MXFlashAttnConfig,
    causal: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    apply_rope: bool = False,
    positions: Optional[torch.Tensor] = None,
    rope_interleaved: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run full attention (optional RoPE -> QKV Quant -> QK^T -> Softmax -> PV).

    Args:
        q: (..., S_q, D)
        k: (..., S_k, D)
        v: (..., S_k, D)
        cfg: MXFlashAttnConfig selecting precision, Softmax, Norm, and RoPE modes.
        causal: Apply causal lower-triangular mask.
        attn_mask: Optional boolean mask (True = attend), broadcastable to (..., S_q, S_k).
        apply_rope: Whether to apply RoPE to Q and K before quantization.
        positions: Optional 1D position indices for RoPE.
        rope_interleaved: RoPE pair layout (False = Llama half-split, True = even/odd).

    Returns:
        (out, stats) where `out` has shape (..., S_q, D).
    """
    d = q.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    # Optional RoPE before MX quantization (matches RTL pipeline: Norm -> Proj -> RoPE -> FWHT -> MX_Quant)
    if apply_rope:
        q, k = apply_rope_hw(q, k, cfg.rope, positions=positions, interleaved=rope_interleaved)

    # Optional Zero-DSP Walsh-Hadamard outlier smoothing (FWHT-16 or FWHT-64)
    # Invariance: (Q H)(K H)^T = Q K^T; Softmax(QK^T)(V H) = (Softmax(QK^T)V) H
    use_fwht = cfg.hadamard_size > 1 and (d % cfg.hadamard_size == 0)
    if use_fwht:
        q = fwht_last_dim(q, block_size=cfg.hadamard_size, normalize=True)
        k = fwht_last_dim(k, block_size=cfg.hadamard_size, normalize=True)
        if cfg.hadamard_v:
            v = fwht_last_dim(v, block_size=cfg.hadamard_size, normalize=True)

    fmt = cfg.qkv_format
    if fmt in ("mxfp4_k16", "mxfp4_k32") and cfg.shared_max_align:
        k_blk = 16 if fmt == "mxfp4_k16" else 32
        q_mx = quantize_mxfp4(q, block_size=k_blk)
        k_mx = quantize_mxfp4(k, block_size=k_blk)
        v_mx = quantize_mxfp4(v, block_size=k_blk)

        # Exact RTL Shared-Max Aligned integer dot product (Q11.2 -> ldexp by e_max - 2)
        s_mant, e_max = mx_mxfp4_qk_dot_aligned(q_mx, k_mx)
        scores = torch.ldexp(s_mant.to(torch.float32), e_max - 2) * inv_sqrt_d
        v_q = v_mx.dequantize()
    elif fmt == "mxint5_k16" and cfg.shared_max_align:
        q_mx = quantize_mxint5(q, block_size=16)
        k_mx = quantize_mxint5(k, block_size=16)
        v_mx = quantize_mxint5(v, block_size=16)

        s_mant, e_max = mx_mxint5_qk_dot_aligned(q_mx, k_mx)
        scores = torch.ldexp(s_mant.to(torch.float32), e_max) * inv_sqrt_d
        v_q = v_mx.dequantize()
    else:
        q_q = quantize_tensor(q, fmt, clip_percentile=cfg.static_clip_percentile)
        k_q = quantize_tensor(k, fmt, clip_percentile=cfg.static_clip_percentile)
        v_q = quantize_tensor(v, fmt, clip_percentile=cfg.static_clip_percentile)
        scores = torch.matmul(q_q, k_q.transpose(-2, -1)) * inv_sqrt_d

    out, stats = attention_softmax_pv(
        scores=scores,
        v=v_q,
        cfg=cfg.softmax,
        causal=causal,
        attn_mask=attn_mask,
    )

    # Self-inverse FWHT on O if V was rotated (mathematically equivalent to folding H into W_O offline)
    if use_fwht and cfg.hadamard_v:
        out = fwht_last_dim(out, block_size=cfg.hadamard_size, normalize=True)

    if cfg.quantize_output and fmt in ("mxfp4_k16", "mxfp4_k32"):
        k_blk = 16 if fmt == "mxfp4_k16" else 32
        out = quantize_mxfp4(out, block_size=k_blk).dequantize()

    return out, stats


class MXFlashTransformerBlock(nn.Module):
    """Reusable Transformer block supporting runtime swapping of MXFlashAttnConfig.

    Used by Tiny-ViT, Audio KWS, and Particle/Jet Transformer benchmarks so a
    single FP32-trained checkpoint can be evaluated across every hardware mode.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        use_rope: bool = False,
        causal: bool = False,
        dropout: float = 0.0,
        hw_cfg: Optional[MXFlashAttnConfig] = None,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.causal = causal
        self.hw_cfg = hw_cfg
        self.use_ste_qat = False

        self.norm1_weight = nn.Parameter(torch.ones(d_model))
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2_weight = nn.Parameter(torch.ones(d_model))
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def set_hw_config(self, cfg: Optional[MXFlashAttnConfig]) -> None:
        self.hw_cfg = cfg

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, s, d = x.shape
        if self.hw_cfg is None:
            # Fast native PyTorch path for training
            ms1 = x.pow(2).mean(dim=-1, keepdim=True) + 1e-6
            xn = x * torch.rsqrt(ms1) * self.norm1_weight
            qkv = self.qkv(xn).reshape(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if self.use_rope:
                from .config import RoPEConfig
                q, k = apply_rope_hw(q, k, RoPEConfig(mode="exact"))
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if self.causal:
                mask = torch.tril(torch.ones(s, s, dtype=torch.bool, device=x.device))
                scores = scores.masked_fill(~mask, float("-inf"))
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask.to(torch.bool), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
            attn_out = torch.matmul(probs, v)
        elif self.use_ste_qat:
            from .qat import ste_mx_flash_attention, ste_rms_norm_hw

            xn = ste_rms_norm_hw(x, self.hw_cfg, weight=self.norm1_weight)
            qkv = self.qkv(xn).reshape(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn_out = ste_mx_flash_attention(
                q,
                k,
                v,
                self.hw_cfg,
                causal=self.causal,
                attn_mask=attn_mask,
                apply_rope=self.use_rope,
            )
        else:
            xn = rms_norm_hw(x, self.hw_cfg.rmsnorm, weight=self.norm1_weight)
            qkv = self.qkv(xn).reshape(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn_out, _ = mx_flash_attention(
                q,
                k,
                v,
                self.hw_cfg,
                causal=self.causal,
                attn_mask=attn_mask,
                apply_rope=self.use_rope,
            )

        attn_out = attn_out.transpose(1, 2).reshape(b, s, d)
        x = x + self.drop(self.proj(attn_out))

        if self.hw_cfg is None:
            ms2 = x.pow(2).mean(dim=-1, keepdim=True) + 1e-6
            xn2 = x * torch.rsqrt(ms2) * self.norm2_weight
        elif self.use_ste_qat:
            from .qat import ste_rms_norm_hw
            xn2 = ste_rms_norm_hw(x, self.hw_cfg, weight=self.norm2_weight)
        else:
            xn2 = rms_norm_hw(x, self.hw_cfg.rmsnorm, weight=self.norm2_weight)

        x = x + self.drop(self.fc2(self.act(self.fc1(xn2))))
        return x
