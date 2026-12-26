"""Bit-exact quantizers and Shared-Max Aligned MX dot-product engines.

Supports all Phase 1 comparison formats:
- fp32, fp16
- static_int8, static_int4 (symmetric static baseline — shows outlier collapse)
- mxfp4_k32 (OCP MX Spec v1.0 standard k=32, E2M1 + E8M0)
- mxfp4_k16 (Our Xilinx RAMB36E1 72-bit exact k=16, E2M1 + E8M0)
- mxint5_k16 (Bonus 5-bit signed mantissa + E8M0 block-floating-point)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

from .config import QuantFormat
from .primitives import E2M1_CODE_TO_FLOAT, E2M1_CODE_TO_X2


@dataclass
class MXFP4Tensor:
    """Exact bit-level representation of an OCP MXFP4 tensor."""

    codes_u4: torch.Tensor   # uint8, shape (..., G, k), values in [0, 15]
    exp_e8m0: torch.Tensor   # uint8, shape (..., G), biased by 127 (0 if is_zero)
    is_zero: torch.Tensor    # bool,  shape (..., G)
    block_size: int
    orig_dim: int

    def dequantize(self) -> torch.Tensor:
        """Exact dequantization back to float32: E2M1[code] * 2^(exp_e8m0 - 127)."""
        lut = torch.tensor(E2M1_CODE_TO_FLOAT, dtype=torch.float32, device=self.codes_u4.device)
        vals = lut[self.codes_u4.to(torch.long)]  # (..., G, k)
        scales = torch.where(
            self.is_zero,
            torch.zeros_like(self.exp_e8m0, dtype=torch.float32),
            torch.ldexp(
                torch.ones_like(self.exp_e8m0, dtype=torch.float32),
                self.exp_e8m0.to(torch.int32) - 127,
            ),
        )
        out = (vals * scales.unsqueeze(-1)).reshape(*self.codes_u4.shape[:-2], -1)
        return out[..., : self.orig_dim]


@dataclass
class MXINT5Tensor:
    """Exact bit-level representation of an MXINT5 (5-bit signed + E8M0) tensor."""

    mant_s5: torch.Tensor    # int8,  shape (..., G, k), values in [-15, +15]
    exp_e8m0: torch.Tensor   # uint8, shape (..., G), biased by 127 (0 if is_zero)
    is_zero: torch.Tensor    # bool,  shape (..., G)
    block_size: int
    orig_dim: int

    def dequantize(self) -> torch.Tensor:
        scales = torch.where(
            self.is_zero,
            torch.zeros_like(self.exp_e8m0, dtype=torch.float32),
            torch.ldexp(
                torch.ones_like(self.exp_e8m0, dtype=torch.float32),
                self.exp_e8m0.to(torch.int32) - 127,
            ),
        )
        out = (self.mant_s5.to(torch.float32) * scales.unsqueeze(-1)).reshape(
            *self.mant_s5.shape[:-2], -1
        )
        return out[..., : self.orig_dim]


def _pad_last_dim(x: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, int]:
    orig_dim = x.shape[-1]
    rem = orig_dim % block_size
    if rem == 0:
        return x, orig_dim
    pad = block_size - rem
    return torch.nn.functional.pad(x, (0, pad), value=0.0), orig_dim


def quantize_mxfp4(x: torch.Tensor, block_size: int = 16) -> MXFP4Tensor:
    """OCP MX Spec v1.0 compliant MXFP4 quantizer (E2M1 + E8M0, RNE rounding).

    Matches `mx_quantize.sv` (bitwise-OR + CLZ shared exponent with emax=2,
    followed by 1-LUT6-per-bit E2M1 RNE encoding).
    """
    x_f32 = x.to(torch.float32)
    x_pad, orig_dim = _pad_last_dim(x_f32, block_size)
    g = x_pad.shape[-1] // block_size
    blocks = x_pad.reshape(*x_pad.shape[:-1], g, block_size)

    # OCP MX v1.0 shared exponent: floor(log2(max_abs)) - emax (emax=2 for E2M1)
    max_abs = blocks.abs().amax(dim=-1)
    is_zero = max_abs == 0.0
    safe_max = torch.where(is_zero, torch.ones_like(max_abs), max_abs)
    msb = torch.floor(torch.log2(safe_max)).to(torch.int32)
    shared_exp_unbiased = torch.clamp(msb - 2, min=-126, max=127)
    exp_e8m0 = torch.where(
        is_zero,
        torch.zeros_like(shared_exp_unbiased, dtype=torch.uint8),
        (shared_exp_unbiased + 127).to(torch.uint8),
    )

    # Normalize into E2M1 range [-6.0, +6.0] (with saturation above 6.0)
    inv_scale = torch.where(
        is_zero,
        torch.zeros_like(max_abs, dtype=torch.float32),
        torch.ldexp(torch.ones_like(max_abs, dtype=torch.float32), -shared_exp_unbiased),
    )
    scaled = blocks * inv_scale.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8)
    a = scaled.abs()

    # Exact Round-to-Nearest-Even (RNE) thresholds for E2M1:
    # Levels: 0(0.0), 1(0.5), 2(1.0), 3(1.5), 4(2.0), 5(3.0), 6(4.0), 7(6.0)
    # Even codes (0, 2, 4, 6) win exact midpoint ties.
    mag = torch.zeros_like(sign, dtype=torch.uint8)
    mag = torch.where(a > 0.25, torch.full_like(mag, 1), mag)
    mag = torch.where(a >= 0.75, torch.full_like(mag, 2), mag)
    mag = torch.where(a > 1.25, torch.full_like(mag, 3), mag)
    mag = torch.where(a >= 1.75, torch.full_like(mag, 4), mag)
    mag = torch.where(a > 2.50, torch.full_like(mag, 5), mag)
    mag = torch.where(a >= 3.50, torch.full_like(mag, 6), mag)
    mag = torch.where(a > 5.00, torch.full_like(mag, 7), mag)

    # Canonicalize signed zero to +0 (4'b0000)
    codes_u4 = torch.where(mag == 0, torch.zeros_like(mag), (sign << 3) | mag)
    return MXFP4Tensor(
        codes_u4=codes_u4,
        exp_e8m0=exp_e8m0,
        is_zero=is_zero,
        block_size=block_size,
        orig_dim=orig_dim,
    )


def quantize_mxint5(x: torch.Tensor, block_size: int = 16) -> MXINT5Tensor:
    """Block-floating-point MXINT5 (5-bit signed [-15, +15] + 8-bit E8M0)."""
    x_f32 = x.to(torch.float32)
    x_pad, orig_dim = _pad_last_dim(x_f32, block_size)
    g = x_pad.shape[-1] // block_size
    blocks = x_pad.reshape(*x_pad.shape[:-1], g, block_size)

    max_abs = blocks.abs().amax(dim=-1)
    is_zero = max_abs == 0.0
    safe_max = torch.where(is_zero, torch.ones_like(max_abs), max_abs)
    # emax=3 maps max_abs in [8, 16) -> [8, 15]
    msb = torch.floor(torch.log2(safe_max)).to(torch.int32)
    shared_exp_unbiased = torch.clamp(msb - 3, min=-126, max=127)
    exp_e8m0 = torch.where(
        is_zero,
        torch.zeros_like(shared_exp_unbiased, dtype=torch.uint8),
        (shared_exp_unbiased + 127).to(torch.uint8),
    )

    inv_scale = torch.where(
        is_zero,
        torch.zeros_like(max_abs, dtype=torch.float32),
        torch.ldexp(torch.ones_like(max_abs, dtype=torch.float32), -shared_exp_unbiased),
    )
    scaled = blocks * inv_scale.unsqueeze(-1)
    mant_s5 = torch.clamp(torch.round(scaled), min=-15.0, max=15.0).to(torch.int8)
    return MXINT5Tensor(
        mant_s5=mant_s5,
        exp_e8m0=exp_e8m0,
        is_zero=is_zero,
        block_size=block_size,
        orig_dim=orig_dim,
    )


def quantize_static_int(
    x: torch.Tensor,
    bits: int,
    clip_percentile: float = 100.0,
) -> torch.Tensor:
    """Symmetric per-tensor/per-head static INT quantization (ap_fixed baseline).

    Models static FPGA fixed-point where a single scale governs the whole tensor
    (causing catastrophic dynamic-range loss under outlier channels / attention sinks).
    """
    x_f32 = x.to(torch.float32)
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8
    # Compute static scale over the entire (S, D) head matrix
    flat = x_f32.abs().reshape(*x_f32.shape[:-2], -1)
    if clip_percentile >= 100.0:
        amax = flat.amax(dim=-1, keepdim=True)
    else:
        amax = torch.quantile(flat, clip_percentile / 100.0, dim=-1, keepdim=True)
    amax = amax.unsqueeze(-1)
    scale = torch.where(amax > 0, amax / float(qmax), torch.ones_like(amax))
    q = torch.clamp(torch.round(x_f32 / scale), min=-qmax, max=qmax)
    return q * scale


def quantize_tensor(
    x: torch.Tensor,
    fmt: QuantFormat,
    clip_percentile: float = 100.0,
) -> torch.Tensor:
    """Fake-quantize `x` in any supported format and return dequantized float32 tensor."""
    if fmt == "fp32":
        return x.to(torch.float32)
    if fmt == "fp16":
        return x.to(torch.float16).to(torch.float32)
    if fmt == "static_int8":
        return quantize_static_int(x, bits=8, clip_percentile=clip_percentile)
    if fmt == "static_int4":
        return quantize_static_int(x, bits=4, clip_percentile=clip_percentile)
    if fmt == "mxfp4_k32":
        return quantize_mxfp4(x, block_size=32).dequantize()
    if fmt == "mxfp4_k16":
        return quantize_mxfp4(x, block_size=16).dequantize()
    if fmt == "mxint5_k16":
        return quantize_mxint5(x, block_size=16).dequantize()
    raise ValueError(f"Unknown quantization format: {fmt}")


def mx_mxfp4_qk_dot_aligned(
    q_mx: MXFP4Tensor,
    k_mx: MXFP4Tensor,
    align_shift_cap: int = 15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact RTL Shared-Max Aligned MXFP4 QK^T dot product (`mx_dot_k16.sv`).

    Computes exact integer dot products over each k-element block (using the
    exact E2M1xE2M1 1-LUT6-per-bit table scaled by 4 = Q11.2), then aligns the
    G = D/k block sums to `E_max = max_g(E_q[g] + E_k[g])` using exact integer
    arithmetic right-shifts capped at `align_shift_cap`.

    Args:
        q_mx: MXFP4Tensor with codes_u4 shape (..., S_q, G, k)
        k_mx: MXFP4Tensor with codes_u4 shape (..., S_k, G, k)
        align_shift_cap: Hardware barrel-shifter max right shift (15 for 4-bit shift amt)

    Returns:
        (s_mant_int, e_max_unbiased):
            s_mant_int: int32 tensor (..., S_q, S_k), exact aligned integer sum (in Q?.2)
            e_max_unbiased: int32 tensor (..., S_q, S_k), unbiased exponent so that
                            real_dot = s_mant_int * 2^(e_max_unbiased - 2)
    """
    device = q_mx.codes_u4.device
    code_to_x2 = torch.tensor(E2M1_CODE_TO_X2, dtype=torch.float32, device=device)

    # Exact integer representations in [-12, +12]
    # Products are integers in [-144, +144]; sum over k<=32 is in [-4608, +4608],
    # which is 100% exact inside float32 (24-bit mantissa) for fast GPU matmul!
    q_x2 = code_to_x2[q_mx.codes_u4.to(torch.long)]  # (..., S_q, G, k)
    k_x2 = code_to_x2[k_mx.codes_u4.to(torch.long)]  # (..., S_k, G, k)

    # Per-block exact integer dot product: (..., S_q, S_k, G)
    # Using einsum over k; float32 represents integers up to 2^24 exactly.
    block_sum = torch.einsum("...qgm,...kgm->...qkg", q_x2, k_x2).to(torch.int32)

    # Per-block unbiased exponent: (E_q - 127) + (E_k - 127)
    eq = q_mx.exp_e8m0.to(torch.int32) - 127  # (..., S_q, G)
    ek = k_mx.exp_e8m0.to(torch.int32) - 127  # (..., S_k, G)
    block_exp = eq.unsqueeze(-2) + ek.unsqueeze(-3)  # (..., S_q, S_k, G)

    # Zero-block mask: either Q block or K block is all-zero, or block_sum == 0
    zero_blk = q_mx.is_zero.unsqueeze(-2) | k_mx.is_zero.unsqueeze(-3) | (block_sum == 0)
    block_sum = torch.where(zero_blk, torch.zeros_like(block_sum), block_sum)

    # Shared-Max exponent across active blocks g in [0, G-1]
    neg_inf_exp = torch.full_like(block_exp, -1024)
    e_max = torch.where(zero_blk, neg_inf_exp, block_exp).amax(dim=-1)  # (..., S_q, S_k)
    all_zero = e_max <= -1000
    e_max = torch.where(all_zero, torch.zeros_like(e_max), e_max)

    # Exact RTL arithmetic right-shift alignment: sum_g >> min(e_max - exp_g, cap)
    shift = torch.clamp(e_max.unsqueeze(-1) - block_exp, min=0, max=align_shift_cap)
    # If diff > align_shift_cap, hardware zeroes out the underflowed block
    underflow = (e_max.unsqueeze(-1) - block_exp) > align_shift_cap
    aligned = torch.where(
        zero_blk | underflow,
        torch.zeros_like(block_sum),
        torch.bitwise_right_shift(block_sum, shift),
    )

    s_mant = aligned.sum(dim=-1).to(torch.int32)
    return s_mant, e_max


def mx_mxint5_qk_dot_aligned(
    q_mx: MXINT5Tensor,
    k_mx: MXINT5Tensor,
    align_shift_cap: int = 15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact RTL Shared-Max Aligned MXINT5 QK^T dot product."""
    q_m = q_mx.mant_s5.to(torch.float32)
    k_m = k_mx.mant_s5.to(torch.float32)
    # Max per-block sum for k=16: 16 * 225 = 3600 (exact in float32)
    block_sum = torch.einsum("...qgm,...kgm->...qkg", q_m, k_m).to(torch.int32)

    eq = q_mx.exp_e8m0.to(torch.int32) - 127
    ek = k_mx.exp_e8m0.to(torch.int32) - 127
    block_exp = eq.unsqueeze(-2) + ek.unsqueeze(-3)

    zero_blk = q_mx.is_zero.unsqueeze(-2) | k_mx.is_zero.unsqueeze(-3) | (block_sum == 0)
    block_sum = torch.where(zero_blk, torch.zeros_like(block_sum), block_sum)

    neg_inf_exp = torch.full_like(block_exp, -1024)
    e_max = torch.where(zero_blk, neg_inf_exp, block_exp).amax(dim=-1)
    all_zero = e_max <= -1000
    e_max = torch.where(all_zero, torch.zeros_like(e_max), e_max)

    shift = torch.clamp(e_max.unsqueeze(-1) - block_exp, min=0, max=align_shift_cap)
    underflow = (e_max.unsqueeze(-1) - block_exp) > align_shift_cap
    aligned = torch.where(
        zero_blk | underflow,
        torch.zeros_like(block_sum),
        torch.bitwise_right_shift(block_sum, shift),
    )
    return aligned.sum(dim=-1).to(torch.int32), e_max
