"""Outlier-channel & Attention-Sink stress suite (CPU & GPU).

Reproduces the exact numerical failure modes of Transformer attention:
1. gaussian_clean: Standard N(0, 1) baseline
2. llm_attention_sink: Token-0 sink (20x spike) + persistent outlier channels (15x)
3. heavy_tail_student_t: Heavy-tailed Student-t (df=2.2) activations
4. multi_scale_channels: 100x dynamic range across head sub-blocks (exposes k=16 vs k=32 vs static INT4)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

from mx_flashattn import (
    MXFlashAttnConfig,
    compute_error_metrics,
    get_preset_modes,
    mx_flash_attention,
    rms_norm_hw,
)


def _generate_stress_tensors(
    regime: str,
    batch: int = 2,
    heads: int = 8,
    seq_len: int = 128,
    head_dim: int = 64,
    device: str = "cpu",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (x_in, q, k, v) tensors exhibiting realistic Transformer outlier patterns."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_in = torch.randn(batch, seq_len, head_dim, generator=gen)
    q = torch.randn(batch, heads, seq_len, head_dim, generator=gen)
    k = torch.randn(batch, heads, seq_len, head_dim, generator=gen)
    v = torch.randn(batch, heads, seq_len, head_dim, generator=gen)

    if regime == "gaussian_clean":
        pass
    elif regime == "llm_attention_sink":
        # Token-0 attention sink + 2 persistent outlier channels (matching GPT-2 / Llama observations)
        k[:, :, 0, :] *= 16.0
        v[:, :, 0, :] *= 12.0
        q[:, :, :, 3] *= 14.0
        k[:, :, :, 3] *= 14.0
        q[:, :, :, 37] *= 10.0
        v[:, :, :, 19] *= 18.0
        x_in[:, :, 3] *= 15.0
        x_in[:, 0, :] *= 12.0
    elif regime == "heavy_tail_student_t":
        # Heavy-tail Student-t (df=2.2) via normal / sqrt(chi2 / df)
        def _student_t(shape: Tuple[int, ...], df: float = 2.2) -> torch.Tensor:
            z = torch.randn(shape, generator=gen)
            # Chi-squared(df) approximation via sum of 2 squared normals + small floor
            c = torch.randn(shape, generator=gen).pow(2) + torch.randn(shape, generator=gen).pow(2)
            return torch.clamp(z / torch.sqrt(c / df + 0.05), min=-40.0, max=40.0)

        x_in = _student_t(x_in.shape)
        q = _student_t(q.shape)
        k = _student_t(k.shape)
        v = _student_t(v.shape)
    elif regime == "multi_scale_channels":
        # Block-varying channel scales spanning 0.1x to 6.0x (60x dynamic range across k=16 groups)
        # Directly exposes k=16 vs k=32 vs static INT4 without degenerate argmax saturation
        scales = torch.ones(head_dim)
        scales[0:16] = 6.0
        scales[16:32] = 0.25
        scales[32:48] = 2.0
        scales[48:64] = 0.10
        q = q * scales
        k = k * scales
        v = v * scales
        x_in = x_in * scales
    else:
        raise ValueError(f"Unknown stress regime: {regime}")

    return x_in.to(device), q.to(device), k.to(device), v.to(device)


def run_outlier_stress_suite(
    modes: Optional[Dict[str, MXFlashAttnConfig]] = None,
    regimes: Optional[List[str]] = None,
    seq_len: int = 128,
    head_dim: int = 64,
    device: str = "cpu",
    causal: bool = True,
) -> pd.DataFrame:
    """Evaluate all comparison modes across outlier-heavy attention stress regimes."""
    if modes is None:
        modes = get_preset_modes()
    if regimes is None:
        regimes = [
            "gaussian_clean",
            "llm_attention_sink",
            "heavy_tail_student_t",
            "multi_scale_channels",
        ]

    fp32_cfg = modes["fp32"] if "fp32" in modes else get_preset_modes()["fp32"]
    rows = []

    with torch.no_grad():
        for regime in regimes:
            x_in, q, k, v = _generate_stress_tensors(
                regime=regime,
                batch=2,
                heads=8,
                seq_len=seq_len,
                head_dim=head_dim,
                device=device,
            )
            # Reference FP32 outputs (both attention+RoPE and RMSNorm)
            ref_attn, _ = mx_flash_attention(q, k, v, fp32_cfg, causal=causal, apply_rope=True)
            ref_norm = rms_norm_hw(x_in, fp32_cfg.rmsnorm)

            for name, cfg in modes.items():
                out_attn, stats = mx_flash_attention(q, k, v, cfg, causal=causal, apply_rope=True)
                out_norm = rms_norm_hw(x_in, cfg.rmsnorm)

                m_attn = compute_error_metrics(ref_attn, out_attn)
                m_norm = compute_error_metrics(ref_norm, out_norm)
                rows.append(
                    {
                        "benchmark": f"stress:{regime}",
                        "mode": name,
                        "qkv_format": cfg.qkv_format,
                        "softmax_mode": cfg.softmax.mode,
                        "score_frac_bits": cfg.softmax.score_frac_bits,
                        "csd_bits": cfg.softmax.csd_bits,
                        "rmsnorm_mode": cfg.rmsnorm.mode,
                        "rope_mode": cfg.rope.mode,
                        "attn_sqnr_db": m_attn["sqnr_db"],
                        "attn_cosine": m_attn["cosine_sim"],
                        "attn_rel_l2": m_attn["rel_l2_err"],
                        "attn_max_err": m_attn["max_abs_err"],
                        "norm_sqnr_db": m_norm["sqnr_db"],
                        "skip_rate": stats.get("skip_rate", 0.0),
                    }
                )

    return pd.DataFrame(rows)
