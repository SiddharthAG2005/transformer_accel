"""Bit-exact 1-Pass Streaming Base-2 Online Softmax + Fused PV Accumulator.

Models `mx_online_softmax.sv` and `mx_pv_accum.sv`:
- Folds 1/sqrt(d) and log2(e) via 3-term CSD (1 + 2^-1 - 2^-4 + 2^-8 = 1.44140625)
- Quantizes base-2 score z_j to fixed-point Q(score_int_bits).(score_frac_bits) (e.g., Q8.4 vs Q8.6)
- Uses ONLY ONE 2^(-Delta) LUT6 + barrel shifter per key step
- Supports 2-way associative Ping-Pong (Even/Odd keys) matching the 200MHz RTL pipeline
- Multiplier-free E2M1 * p_j via shared `3*p_j = p_j + (p_j << 1)` + shift/mux
- Final 1/L via CLZ + LUT6 reciprocal
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .config import SoftmaxConfig
from .primitives import build_pow2_neg_frac_lut, build_recip_lut


# 3-term CSD approximation of log2(e) = 1.44269504...
# 1 + 2^-1 - 2^-4 + 2^-8 = 1.44140625 (relative error 0.089%, 3 shift-adds, 0 DSP)
LOG2E_CSD = 1.0 + 0.5 - 0.0625 + (1.0 / 256.0)
LOG2E_EXACT = math.log2(math.e)


def _quantize_fixed(x: torch.Tensor, int_bits: int, frac_bits: int) -> torch.Tensor:
    """Saturating fixed-point quantization to signed Q(int_bits).(frac_bits)."""
    scale = float(1 << frac_bits)
    max_val = float(1 << (int_bits - 1)) - (1.0 / scale)
    min_val = -float(1 << (int_bits - 1))
    return torch.clamp(torch.floor(x * scale + 0.5) / scale, min=min_val, max=max_val)


def _hw_clz_recip(l_val: torch.Tensor, recip_lut: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """Hardware CLZ + LUT6 reciprocal: 1 / l_val = 2^(-e) * LUT[m_top]."""
    safe_l = torch.clamp(l_val, min=2.0**-30)
    exp = torch.floor(torch.log2(safe_l)).to(torch.int32)
    mant = torch.ldexp(safe_l, -exp) - 1.0  # in [0, 1)
    idx = torch.clamp(
        torch.floor(mant * float(1 << mant_bits)).to(torch.long),
        min=0,
        max=(1 << mant_bits) - 1,
    )
    inv_m = recip_lut[idx]
    return torch.ldexp(inv_m, -exp)


def _eval_pow2_neg_hw(
    delta: torch.Tensor,
    pow2_lut: torch.Tensor,
    score_frac_bits: int,
    cutoff_shift: int,
) -> torch.Tensor:
    """Evaluate 2^(-delta) for delta >= 0 using LUT6(delta_frac) >> delta_int."""
    delta_nonneg = torch.clamp(delta, min=0.0)
    delta_int = torch.floor(delta_nonneg).to(torch.int32)
    frac_scale = 1 << score_frac_bits
    delta_frac_idx = torch.clamp(
        torch.round((delta_nonneg - delta_int.to(torch.float32)) * float(frac_scale)).to(torch.long),
        min=0,
        max=frac_scale - 1,
    )
    lut_val = pow2_lut[delta_frac_idx]
    # Zero out whenever delta_int >= cutoff_shift (matches hardware CE-gating / zero-skip)
    valid = delta_int < cutoff_shift
    safe_shift = torch.clamp(delta_int, min=0, max=30)
    return torch.where(valid, torch.ldexp(lut_val, -safe_shift), torch.zeros_like(lut_val))


def _stream_online_accum(
    z_seq: torch.Tensor,          # (..., S_q, S_step) quantized Q8.F base-2 scores
    v_seq: torch.Tensor,          # (..., S_step, D) value vectors (MXFP4 dequantized or float)
    valid_seq: torch.Tensor,      # (..., S_q, S_step) bool mask (True = valid key)
    pow2_lut: torch.Tensor,
    cfg: SoftmaxConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single streaming online-softmax lane over S_step keys.

    Matches `mx_online_softmax.sv` + `mx_pv_accum.sv`:
    - Tracks running max `m`, running denominator `l`, and running numerator `o`.
    - Tracks skip count (keys with delta_int >= cutoff_shift for power/sparsity metrics).
    """
    device = z_seq.device
    batch_q_shape = z_seq.shape[:-1]  # (..., S_q)
    s_step = z_seq.shape[-1]
    d = v_seq.shape[-1]

    neg_inf = float(-(1 << (cfg.score_int_bits - 1)))
    m = torch.full(batch_q_shape, neg_inf, dtype=torch.float32, device=device)
    l = torch.zeros(batch_q_shape, dtype=torch.float32, device=device)
    o = torch.zeros((*batch_q_shape, d), dtype=torch.float32, device=device)
    has_any = torch.zeros(batch_q_shape, dtype=torch.bool, device=device)
    skipped_keys = torch.zeros((), dtype=torch.long, device=device)

    for j in range(s_step):
        z_j = z_seq[..., j]          # (..., S_q)
        val_j = valid_seq[..., j]    # (..., S_q)
        v_j = v_seq[..., j, :].unsqueeze(-2)  # (..., 1, D)

        # First valid key initializes M without rescaling old O=0, L=0
        first_valid = val_j & (~has_any)
        is_new_max = val_j & has_any & (z_j > m)
        is_keep_max = val_j & has_any & (z_j <= m)

        # Single hardware |z_j - m| -> single 2^(-Delta) LUT6 unit
        delta = torch.where(is_new_max, z_j - m, m - z_j)
        w = _eval_pow2_neg_hw(delta, pow2_lut, cfg.score_frac_bits, cfg.cutoff_shift)

        # Track dynamically skipped keys (delta_int >= cutoff_shift on keep-max branch)
        skipped_keys = skipped_keys + (is_keep_max & (w == 0.0)).sum()

        # Update M
        m_next = torch.where(first_valid | is_new_max, z_j, m)

        # Rescale factor for old (L, O): 0 on first_valid, w on is_new_max, 1 otherwise
        alpha_old = torch.where(
            first_valid,
            torch.zeros_like(w),
            torch.where(is_new_max, w, torch.ones_like(w)),
        )
        # Weight for current V_j: 1 on first_valid or is_new_max, w on is_keep_max, 0 if masked
        p_cur = torch.where(
            first_valid | is_new_max,
            torch.ones_like(w),
            torch.where(is_keep_max, w, torch.zeros_like(w)),
        )

        # Note: for MXFP4 V_j, p_cur * V_j is mathematically identical to the RTL
        # shared `3*p_cur` + shift/mux decomposition because E2M1 in {0, +/-{1,3}*2^s}
        # is exact with zero rounding error before accumulator addition!
        l_next = l * alpha_old + p_cur
        o_next = o * alpha_old.unsqueeze(-1) + p_cur.unsqueeze(-1) * v_j

        # Freeze state on masked keys
        m = torch.where(val_j, m_next, m)
        l = torch.where(val_j, l_next, l)
        o = torch.where(val_j.unsqueeze(-1), o_next, o)
        has_any = has_any | val_j

    return m, l, o, skipped_keys


def _merge_ping_pong(
    m_e: torch.Tensor,
    l_e: torch.Tensor,
    o_e: torch.Tensor,
    m_o: torch.Tensor,
    l_o: torch.Tensor,
    o_o: torch.Tensor,
    pow2_lut: torch.Tensor,
    cfg: SoftmaxConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-cycle associative online-softmax merge of Even and Odd ping-pong accumulators."""
    has_e = l_e > 0.0
    has_o = l_o > 0.0
    both = has_e & has_o

    e_wins = m_e >= m_o
    delta = torch.abs(m_e - m_o)
    w = _eval_pow2_neg_hw(delta, pow2_lut, cfg.score_frac_bits, cfg.cutoff_shift)

    scale_e = torch.where(both, torch.where(e_wins, torch.ones_like(w), w), has_e.to(torch.float32))
    scale_o = torch.where(both, torch.where(e_wins, w, torch.ones_like(w)), has_o.to(torch.float32))

    l_tot = l_e * scale_e + l_o * scale_o
    o_tot = o_e * scale_e.unsqueeze(-1) + o_o * scale_o.unsqueeze(-1)
    return l_tot, o_tot


def attention_softmax_pv(
    scores: torch.Tensor,           # (..., S_q, S_k) pre-scaled by 1/sqrt(d)
    v: torch.Tensor,                # (..., S_k, D)
    cfg: SoftmaxConfig,
    causal: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """Execute Softmax(scores) @ V under the specified SoftmaxConfig mode.

    Args:
        scores: Scaled dot-product scores (Q @ K^T / sqrt(d)), shape (..., S_q, S_k)
        v: Value tensor, shape (..., S_k, D)
        cfg: SoftmaxConfig selecting exact_exp, base2_online_exact, or base2_online_hw
        causal: Apply causal lower-triangular mask (k <= q)
        attn_mask: Optional boolean mask (True = attend, False = mask out), broadcastable to (..., S_q, S_k)

    Returns:
        (out, stats_dict) where `out` has shape (..., S_q, D).
    """
    device = scores.device
    s_q, s_k = scores.shape[-2], scores.shape[-1]

    # Build boolean valid mask
    valid = torch.ones(scores.shape, dtype=torch.bool, device=device)
    if causal:
        q_idx = torch.arange(s_q, device=device).unsqueeze(-1)
        k_idx = torch.arange(s_k, device=device).unsqueeze(-2)
        valid = valid & (k_idx <= q_idx)
    if attn_mask is not None:
        valid = valid & attn_mask.to(torch.bool)

    if cfg.mode == "exact_exp":
        masked = scores.masked_fill(~valid, float("-inf"))
        probs = torch.softmax(masked, dim=-1)
        probs = torch.where(torch.isnan(probs), torch.zeros_like(probs), probs)
        out = torch.matmul(probs, v)
        return out, {"skip_rate": 0.0}

    if cfg.mode == "base2_online_exact":
        # Ideal base-2 online softmax without LUT/CSD quantization
        z = scores * LOG2E_EXACT
        masked = z.masked_fill(~valid, float("-inf"))
        m = masked.amax(dim=-1, keepdim=True)
        w = torch.where(valid, torch.pow(2.0, masked - m), torch.zeros_like(z))
        l = torch.clamp(w.sum(dim=-1, keepdim=True), min=1e-30)
        out = torch.matmul(w / l, v)
        return out, {"skip_rate": 0.0}

    if cfg.mode == "base2_online_hw":
        # Hardware base-2 conversion:
        # - Standard PTQ: z_j = quant_Q(I.F)(score * log2e_csd)
        # - SW-HW Co-Design native_base2=True: z_j = quant_Q(I.F)(score) (0 log2(e) multiplier!)
        if cfg.native_base2:
            z_q = _quantize_fixed(scores, cfg.score_int_bits, cfg.score_frac_bits)
        else:
            log2e_mult = LOG2E_CSD if cfg.approx_log2e else LOG2E_EXACT
            z_q = _quantize_fixed(scores * log2e_mult, cfg.score_int_bits, cfg.score_frac_bits)

        pow2_lut = build_pow2_neg_frac_lut(
            frac_bits=cfg.score_frac_bits,
            out_bits=cfg.lut_out_bits,
            csd_bits=cfg.csd_bits,
            csd_max_terms=cfg.csd_max_terms,
            device=device,
        )
        recip_lut = build_recip_lut(
            mant_bits=cfg.recip_lut_bits,
            out_bits=cfg.recip_out_bits,
            device=device,
        )

        if cfg.ping_pong_2way and s_k >= 2:
            # 2-way associative Even/Odd ping-pong (exact RTL 200MHz pipeline!)
            m_e, l_e, o_e, sk_e = _stream_online_accum(
                z_q[..., 0::2], v[..., 0::2, :], valid[..., 0::2], pow2_lut, cfg
            )
            m_o, l_o, o_o, sk_o = _stream_online_accum(
                z_q[..., 1::2], v[..., 1::2, :], valid[..., 1::2], pow2_lut, cfg
            )
            l_tot, o_tot = _merge_ping_pong(m_e, l_e, o_e, m_o, l_o, o_o, pow2_lut, cfg)
            skipped = sk_e + sk_o
        else:
            _, l_tot, o_tot, skipped = _stream_online_accum(z_q, v, valid, pow2_lut, cfg)

        # Final O / L via hardware CLZ + LUT6 reciprocal
        inv_l = _hw_clz_recip(l_tot, recip_lut, cfg.recip_lut_bits)
        inv_l = torch.where(l_tot > 0.0, inv_l, torch.zeros_like(inv_l))
        out = o_tot * inv_l.unsqueeze(-1)

        total_valid = max(int(valid.sum().item()), 1)
        skip_rate = float(skipped.item()) / float(total_valid)
        return out, {"skip_rate": skip_rate}

    raise ValueError(f"Unknown SoftmaxMode: {cfg.mode}")
