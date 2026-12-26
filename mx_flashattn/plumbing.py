"""Bit-exact multiplier-free Transformer plumbing: shift_rmsnorm & shift_rope.

Models:
- `shift_rmsnorm.sv`: LUT6 magnitude squarer -> sum -> CLZ (e = 2q + r) ->
  5-bit {r, m[3:0]} LUT6_2 inv_sqrt -> barrel shift (or fused E8M0 scale shift).
- `shift_rope.sv`:
  - `shift_csd`: Quarter-wave 5b/6b CSD 2x2 shift-add rotation (0 DSP, 2 cycles)
  - `shift_cordic`: Unrolled N-stage radix-2 shift-add Micro-CORDIC (0 ROM, 0 DSP)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .config import RMSNormConfig, RoPEConfig
from .primitives import build_inv_sqrt_lut, quantize_scalar_csd


# =============================================================================
# 1. Exact vs. Shift-RMSNorm (CLZ + LUT6_2 inv_sqrt)
# =============================================================================
def rms_norm_hw(
    x: torch.Tensor,
    cfg: RMSNormConfig,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply RMSNorm on the last dimension of `x`.

    Args:
        x: Input tensor of shape (..., D)
        cfg: RMSNormConfig (`exact` or `shift_rmsnorm`)
        weight: Optional learned gamma of shape (D,) (in hardware, folded offline into W_Q/K/V)
    """
    x_f32 = x.to(torch.float32)

    if cfg.mode == "exact":
        ms = x_f32.pow(2).mean(dim=-1, keepdim=True) + cfg.eps
        out = x_f32 * torch.rsqrt(ms)
        if weight is not None:
            out = out * weight.to(torch.float32)
        return out

    if cfg.mode == "shift_rmsnorm":
        device = x_f32.device

        # 1) LUT6 magnitude squarer: quantize |x| to `squarer_mag_bits` relative to
        #    vector power-of-2 ceiling (exact block-aligned bit extraction in RTL)
        ax = x_f32.abs()
        max_ax = ax.amax(dim=-1, keepdim=True)
        is_zero = max_ax == 0.0
        safe_max = torch.where(is_zero, torch.ones_like(max_ax), max_ax)
        # Power-of-2 ceiling >= max_ax so |x| / 2^e_in in [0, 1)
        e_in = torch.floor(torch.log2(safe_max)).to(torch.int32) + 1
        norm_mag = torch.ldexp(ax, -e_in)  # in [0, 1)
        levels = float(1 << cfg.squarer_mag_bits)
        q_mag_int = torch.clamp(torch.floor(norm_mag * levels), min=0.0, max=levels - 1.0)
        # Exact 6-bit -> 12-bit LUT6 squarer output, scaled back by 2^(2*e_in)
        sq_lut = torch.ldexp((q_mag_int / levels).pow(2), 2 * e_in)
        sq_lut = torch.where(is_zero, torch.zeros_like(sq_lut), sq_lut)

        # 2) Mean of squares + eps (divide by D=64 is wire shift >> 6)
        ms = sq_lut.mean(dim=-1, keepdim=True) + cfg.eps

        # 3) CLZ priority encoder: e = floor(log2(ms)) = 2*q + r
        e = torch.floor(torch.log2(torch.clamp(ms, min=2.0**-60))).to(torch.int32)
        r = (e & 1).to(torch.long)            # parity bit in {0, 1}
        q = torch.bitwise_right_shift(e, 1)   # floor(e / 2)

        # 4) Top `inv_sqrt_mant_bits` fractional bits of normalized mantissa in [0, 1)
        mant = torch.ldexp(ms, -e) - 1.0
        n_m = 1 << cfg.inv_sqrt_mant_bits
        m_idx = torch.clamp(torch.floor(mant * float(n_m)).to(torch.long), min=0, max=n_m - 1)
        lut_addr = (r << cfg.inv_sqrt_mant_bits) | m_idx

        inv_sqrt_lut = build_inv_sqrt_lut(
            mant_bits=cfg.inv_sqrt_mant_bits,
            out_bits=cfg.inv_sqrt_out_bits,
            device=device,
        )
        inv_mant = inv_sqrt_lut[lut_addr]  # (..., 1)

        # 5) Scale by 2^(-q) * inv_mant (in hardware 2^(-q) fuses into MXFP4 E8M0 scale!)
        inv_rms = torch.ldexp(inv_mant, -q)
        out = x_f32 * inv_rms
        if weight is not None:
            out = out * weight.to(torch.float32)
        return out

    raise ValueError(f"Unknown RMSNormMode: {cfg.mode}")


# =============================================================================
# 2. Exact vs. Shift-RoPE (CSD Quarter-Wave Table & Unrolled Micro-CORDIC)
# =============================================================================
def _compute_rope_angles(
    seq_len: int,
    head_dim: int,
    base: float,
    device: torch.device,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute RoPE angles theta[p, m] of shape (S, head_dim // 2)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) * 2.0 / head_dim))
    if positions is None:
        pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    else:
        pos = positions.to(dtype=torch.float32, device=device)
    return torch.outer(pos, inv_freq)  # (S, D/2)


def _rotate_pairs_cordic(
    x0: torch.Tensor,
    x1: torch.Tensor,
    theta: torch.Tensor,
    stages: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-accurate N-stage radix-2 shift-add Micro-CORDIC rotation (0 DSP, 0 ROM).

    Maps angle to [-pi/2, pi/2] via exact quadrant wire swaps/negations, runs
    `stages` shift-add iterations, and applies 6-bit CSD CORDIC gain compensation.
    """
    # Wrap theta to [-pi, pi]
    two_pi = 2.0 * math.pi
    ang = torch.remainder(theta + math.pi, two_pi) - math.pi

    # Quadrant pre-rotation into [-pi/2, pi/2] (pure wire swap + sign flip in RTL)
    gt_half = ang > (math.pi / 2.0)
    lt_neg_half = ang < (-math.pi / 2.0)

    # Rotate by -pi/2 when ang > pi/2: (x, y) -> (-y, x), z = ang - pi/2
    # Wait: R(ang) = R(ang - pi/2) * R(+pi/2), and R(+pi/2)(x, y) = (-y, x)
    # Similarly R(-pi/2)(x, y) = (y, -x), z = ang + pi/2
    x = torch.where(gt_half, -x1, torch.where(lt_neg_half, x1, x0))
    y = torch.where(gt_half, x0, torch.where(lt_neg_half, -x0, x1))
    z = torch.where(gt_half, ang - (math.pi / 2.0), torch.where(lt_neg_half, ang + (math.pi / 2.0), ang))

    # Broadcast z to match x, y
    while z.ndim < x.ndim:
        z = z.unsqueeze(0)

    # N shift-add radix-2 CORDIC stages
    gain = 1.0
    for i in range(stages):
        atan_i = math.atan(2.0 ** (-i))
        gain *= 1.0 / math.sqrt(1.0 + 2.0 ** (-2 * i))
        d = torch.where(z >= 0.0, 1.0, -1.0)
        shift_factor = 2.0 ** (-i)
        x_next = x - d * (y * shift_factor)
        y_next = y + d * (x * shift_factor)
        z = z - d * atan_i
        x, y = x_next, y_next

    # Apply 6-bit CSD CORDIC gain K_N (2-3 shift-adds, 0 DSP)
    k_csd, _ = quantize_scalar_csd(gain, frac_bits=6, max_terms=3)
    return x * k_csd, y * k_csd


def apply_rope_hw(
    q: torch.Tensor,
    k: torch.Tensor,
    cfg: RoPEConfig,
    positions: Optional[torch.Tensor] = None,
    interleaved: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings (RoPE) to Q and K under exact/CSD/CORDIC mode.

    Args:
        q: Tensor of shape (..., S, D)
        k: Tensor of shape (..., S, D)
        cfg: RoPEConfig (`exact`, `shift_csd`, or `shift_cordic`)
        positions: Optional 1D tensor of token positions (length S)
        interleaved: False = Llama/HuggingFace half-split `(x[:D/2], x[D/2:])`;
                     True  = adjacent pairs `(x[0::2], x[1::2])`.
    """
    device = q.device
    s, d = q.shape[-2], q.shape[-1]
    theta = _compute_rope_angles(s, d, cfg.rope_base, device, positions)  # (S, D/2)

    def _split(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if interleaved:
            return t[..., 0::2], t[..., 1::2]
        half = d // 2
        return t[..., :half], t[..., half:]

    def _merge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if interleaved:
            return torch.stack([a, b], dim=-1).flatten(-2)
        return torch.cat([a, b], dim=-1)

    q0, q1 = _split(q.to(torch.float32))
    k0, k1 = _split(k.to(torch.float32))

    if cfg.mode == "exact":
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        q_out = _merge(q0 * cos_t - q1 * sin_t, q0 * sin_t + q1 * cos_t)
        k_out = _merge(k0 * cos_t - k1 * sin_t, k0 * sin_t + k1 * cos_t)
        return q_out, k_out

    if cfg.mode == "shift_csd":
        # Quantize every cos/sin entry to bounded-term CSD (quarter-wave RTL ROM)
        cos_np = torch.cos(theta).detach().cpu().numpy()
        sin_np = torch.sin(theta).detach().cpu().numpy()
        cos_q = torch.empty_like(theta, device="cpu")
        sin_q = torch.empty_like(theta, device="cpu")
        for r in range(cos_np.shape[0]):
            for c in range(cos_np.shape[1]):
                cos_q[r, c] = quantize_scalar_csd(float(cos_np[r, c]), cfg.csd_bits, cfg.csd_max_terms)[0]
                sin_q[r, c] = quantize_scalar_csd(float(sin_np[r, c]), cfg.csd_bits, cfg.csd_max_terms)[0]
        cos_t = cos_q.to(device)
        sin_t = sin_q.to(device)
        q_out = _merge(q0 * cos_t - q1 * sin_t, q0 * sin_t + q1 * cos_t)
        k_out = _merge(k0 * cos_t - k1 * sin_t, k0 * sin_t + k1 * cos_t)
        return q_out, k_out

    if cfg.mode == "shift_cordic":
        qo0, qo1 = _rotate_pairs_cordic(q0, q1, theta, cfg.cordic_stages)
        ko0, ko1 = _rotate_pairs_cordic(k0, k1, theta, cfg.cordic_stages)
        return _merge(qo0, qo1), _merge(ko0, ko1)

    raise ValueError(f"Unknown RoPEMode: {cfg.mode}")
