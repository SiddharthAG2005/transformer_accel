"""Hardware-in-the-Loop Straight-Through Estimator (STE) QAT & Native Base-2 Training.

Implements SW-HW co-design training where:
- Forward pass runs our 100% bit-exact hardware datapath (FWHT-16/64, MXFP4-k16,
  Q14.6 + 6b CSD Base-2 Online Softmax, shift_rmsnorm, shift_rope).
- Backward pass uses smooth differentiable STE gradients (`y = y_diff + (y_hw - y_diff).detach()`),
  enabling rapid 3-10 epoch QAT fine-tuning on CPU or Colab GPU (T4/A100).
- Supports `native_base2=True`: trains directly with 2^(QK^T/sqrt(d)) instead of exp(),
  eliminating the log2(e) CSD multiplier in Phase-2 SystemVerilog RTL!
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .attention import MXFlashTransformerBlock, mx_flash_attention
from .config import MXFlashAttnConfig
from .plumbing import apply_rope_hw, rms_norm_hw


def ste_rms_norm_hw(
    x: torch.Tensor,
    cfg: MXFlashAttnConfig,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact `shift_rmsnorm` forward with exact differentiable RMSNorm STE backward."""
    ms = x.pow(2).mean(dim=-1, keepdim=True) + cfg.rmsnorm.eps
    y_diff = x * torch.rsqrt(ms)
    if weight is not None:
        y_diff = y_diff * weight
    if not torch.is_grad_enabled() or cfg.rmsnorm.mode == "exact":
        return rms_norm_hw(x, cfg.rmsnorm, weight=weight)
    with torch.no_grad():
        y_hw = rms_norm_hw(x, cfg.rmsnorm, weight=weight)
    return y_diff + (y_hw - y_diff).detach()


def ste_mx_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: MXFlashAttnConfig,
    causal: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    apply_rope: bool = False,
) -> torch.Tensor:
    """Bit-exact MX-FlashAttn forward with smooth differentiable STE backward."""
    if not torch.is_grad_enabled():
        out, _ = mx_flash_attention(q, k, v, cfg, causal=causal, attn_mask=attn_mask, apply_rope=apply_rope)
        return out

    # Smooth differentiable surrogate for backward gradients
    q_d, k_d = q, k
    if apply_rope:
        from .config import RoPEConfig
        q_d, k_d = apply_rope_hw(q_d, k_d, RoPEConfig(mode="exact"))
    d = q_d.shape[-1]
    scores = torch.matmul(q_d, k_d.transpose(-2, -1)) / math.sqrt(float(d))
    if causal:
        s_q, s_k = scores.shape[-2], scores.shape[-1]
        mask = torch.tril(torch.ones(s_q, s_k, dtype=torch.bool, device=scores.device))
        scores = scores.masked_fill(~mask, float("-inf"))
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask.to(torch.bool), float("-inf"))

    # If native_base2=True, train directly with base-2 softmax: 2^s = exp(s * ln(2))
    if cfg.softmax.native_base2:
        probs = torch.softmax(scores * math.log(2.0), dim=-1)
    else:
        probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
    y_diff = torch.matmul(probs, v)

    # Bit-exact hardware forward
    with torch.no_grad():
        y_hw, _ = mx_flash_attention(q, k, v, cfg, causal=causal, attn_mask=attn_mask, apply_rope=apply_rope)

    return y_diff + (y_hw - y_diff).detach()


def enable_ste_qat(model: nn.Module, hw_cfg: MXFlashAttnConfig) -> None:
    """Switch all `MXFlashTransformerBlock` modules in `model` into Hardware-in-the-Loop STE QAT mode."""
    for mod in model.modules():
        if isinstance(mod, MXFlashTransformerBlock):
            mod.set_hw_config(hw_cfg)
            mod.use_ste_qat = True


def disable_ste_qat(model: nn.Module, hw_cfg: Optional[MXFlashAttnConfig] = None) -> None:
    """Switch `MXFlashTransformerBlock` modules back to pure inference mode."""
    for mod in model.modules():
        if isinstance(mod, MXFlashTransformerBlock):
            mod.use_ste_qat = False
            mod.set_hw_config(hw_cfg)
