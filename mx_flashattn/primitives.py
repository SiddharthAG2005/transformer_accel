"""Bit-exact hardware primitives matching Xilinx Artix-7 (PYNQ-Z2) RTL.

Contains:
- OCP MXFP4 (E2M1 + E8M0) exact tables & 1-LUT6-per-bit E2M1xE2M1 product LUT
- Xilinx RAMB36E1 (512 x 72 SDP) exact 72-bit block packer/unpacker
- Canonical Signed Digit (CSD) quantization for shift-add rescaling & RoPE
- Base-2 fractional LUT6 (2^(-frac)), CLZ inv_sqrt LUT6_2, and CLZ 1/m LUT6
- Export helpers for Xilinx LUT6 64-bit INIT hex strings (used in Phase 2 RTL)
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch


# =============================================================================
# 1. OCP MXFP4 E2M1 Exact Tables (bias = 1)
# =============================================================================
# 3-bit magnitude index {e[1:0], m[0]} -> exact integer 2 * |val|
E2M1_MAG_X2: Tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12)
E2M1_MAG_FLOAT: Tuple[float, ...] = tuple(v / 2.0 for v in E2M1_MAG_X2)

# Full 4-bit code [0..15] -> float value (bit 3 = sign, bits 2:0 = magnitude)
E2M1_CODE_TO_FLOAT: Tuple[float, ...] = tuple(
    (-1.0 if (c & 8) else 1.0) * E2M1_MAG_FLOAT[c & 7] for c in range(16)
)

# Full 4-bit code [0..15] -> exact integer 2 * val in [-12, +12]
E2M1_CODE_TO_X2: Tuple[int, ...] = tuple(
    (-1 if (c & 8) else 1) * E2M1_MAG_X2[c & 7] for c in range(16)
)

# E2M1 exact 3b x 3b = 6b LUT6 product table:
# index = (mag_a << 3) | mag_b -> (2*|a|)*(2*|b|) in [0, 144] (8-bit unsigned Q6.2)
E2M1_MUL_LUT6_TABLE: Tuple[int, ...] = tuple(
    E2M1_MAG_X2[(idx >> 3) & 7] * E2M1_MAG_X2[idx & 7] for idx in range(64)
)

# Decomposed {0, 1, 3} << shift form of E2M1 magnitudes for multiplier-free p*V:
# val = (mult_sel) * 2^(shift_exp) where mult_sel in {0, 1, 3}, shift_exp in {-1, 0, 1, 2}
E2M1_MULT_SEL: Tuple[int, ...] = (0, 1, 1, 3, 1, 3, 1, 3)
E2M1_SHIFT_EXP: Tuple[int, ...] = (0, -1, 0, -1, 1, 0, 2, 1)


def export_lut6_init_e2m1_mul() -> List[str]:
    """Return the 8 Xilinx LUT6 64-bit INIT hex strings for exact E2M1xE2M1 magnitude multiply.

    In SystemVerilog (Phase 2), bit `b` of the 8-bit unsigned product `p[7:0]`
    is literally a single Artix-7 `LUT6 #(.INIT(64'h...))` primitive indexed by `{mag_a[2:0], mag_b[2:0]}`.
    """
    inits: List[str] = []
    for bit in range(8):
        word = 0
        for idx, val in enumerate(E2M1_MUL_LUT6_TABLE):
            if (val >> bit) & 1:
                word |= 1 << idx
        inits.append(f"64'h{word:016X}")
    return inits


# =============================================================================
# 2. Xilinx RAMB36E1 (512 x 72 SDP) Exact 72-bit Packer / Unpacker
# =============================================================================
def pack_ramb36_72b(codes_u4: np.ndarray, exp_e8m0: np.ndarray) -> np.ndarray:
    """Pack MXFP4 (k=16) blocks into exact 72-bit RAMB36E1 SDP words.

    Layout matching Xilinx RAMB36E1 Simple Dual-Port (512 x 72):
      - bits [63:0]  -> DO[63:0]  (16 x 4-bit E2M1 codes, lane i at [4i+3:4i])
      - bits [71:64] -> DOP[7:0]  (8-bit E8M0 shared exponent)

    Args:
        codes_u4: uint8 array of shape (..., 16) with values in [0, 15].
        exp_e8m0: uint8 array of shape (...) with values in [0, 255].

    Returns:
        Structured/object array of Python ints (exact 72-bit unsigned) with shape (...).
    """
    codes_u4 = np.asarray(codes_u4, dtype=np.uint64)
    exp_e8m0 = np.asarray(exp_e8m0, dtype=np.uint64)
    if codes_u4.shape[-1] != 16:
        raise ValueError(f"RAMB36E1 72-bit packing requires k=16, got {codes_u4.shape[-1]}")

    # Pack 16 nibbles into uint64 DO[63:0]
    do64 = np.zeros(codes_u4.shape[:-1], dtype=np.uint64)
    for lane in range(16):
        do64 |= (codes_u4[..., lane] & np.uint64(0xF)) << np.uint64(4 * lane)

    # Combine DOP[7:0] << 64 | DO[63:0] into exact 72-bit Python integers
    flat_do = do64.reshape(-1)
    flat_dop = (exp_e8m0 & np.uint64(0xFF)).reshape(-1)
    words = np.empty(flat_do.shape, dtype=object)
    for i in range(flat_do.size):
        words[i] = (int(flat_dop[i]) << 64) | int(flat_do[i])
    return words.reshape(do64.shape)


def unpack_ramb36_72b(words_72b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack 72-bit RAMB36E1 SDP words back into (codes_u4[..., 16], exp_e8m0[...])."""
    orig_shape = words_72b.shape
    flat = words_72b.reshape(-1)
    codes = np.zeros((flat.size, 16), dtype=np.uint8)
    exps = np.zeros((flat.size,), dtype=np.uint8)
    for i, w in enumerate(flat):
        wi = int(w)
        exps[i] = (wi >> 64) & 0xFF
        do64 = wi & ((1 << 64) - 1)
        for lane in range(16):
            codes[i, lane] = (do64 >> (4 * lane)) & 0xF
    return codes.reshape(orig_shape + (16,)), exps.reshape(orig_shape)


def export_ramb36_hex(words_72b: np.ndarray, path: str) -> None:
    """Write 72-bit words as 18-hex-digit lines for Vivado/Verilator $readmemh."""
    flat = words_72b.reshape(-1)
    with open(path, "w", encoding="utf-8") as f:
        for w in flat:
            f.write(f"{int(w):018X}\n")


# =============================================================================
# 3. Canonical Signed Digit (CSD) Conversion & Bounded-Term Quantization
# =============================================================================
def int_to_csd_digits(val: int, width: int) -> List[int]:
    """Convert signed integer `val` into standard Canonical Signed Digit representation.

    Returns list `d` of length `width + 1` with `d[i] in {-1, 0, +1}` such that
    `sum(d[i] * 2^i) == val` and no two adjacent digits are non-zero.
    """
    neg = val < 0
    x = abs(int(val))
    digits = [0] * (width + 2)
    carry = 0
    for i in range(width + 2):
        b0 = (x >> i) & 1
        b1 = (x >> (i + 1)) & 1
        s = b0 + carry
        if s == 0:
            digits[i] = 0
            carry = 0
        elif s == 2:
            digits[i] = 0
            carry = 1
        else:  # s == 1
            if b1 == 1:
                digits[i] = -1
                carry = 1
            else:
                digits[i] = 1
                carry = 0
    if neg:
        digits = [-d for d in digits]
    return digits[: width + 1]


def quantize_scalar_csd(
    value: float,
    frac_bits: int,
    max_terms: int = 3,
) -> Tuple[float, List[Tuple[int, int]]]:
    """Quantize a real scalar to fixed-point `frac_bits` with at most `max_terms` CSD terms.

    Returns:
        (quantized_float, terms) where `terms` is a list of `(sign, bit_pos)`
        meaning `quantized_float = sum(sign * 2^(bit_pos - frac_bits))`.
    """
    scale = 1 << frac_bits
    q_int = int(round(value * scale))
    if q_int == 0:
        return 0.0, []

    width = max(frac_bits + 2, q_int.bit_length() + 1)
    csd = int_to_csd_digits(q_int, width)

    # Keep the `max_terms` most significant non-zero CSD digits (matches RTL shift-add cap)
    nz = [(pos, d) for pos, d in enumerate(csd) if d != 0]
    nz.sort(key=lambda t: t[0], reverse=True)
    kept = nz[:max_terms]

    approx_int = sum(d * (1 << pos) for pos, d in kept)
    # If keeping only top `max_terms` introduced rounding error, check nearest valid CSD within +/-1 LSB
    if len(nz) > max_terms:
        best_err = abs(value * scale - approx_int)
        best_kept = kept
        for delta in (-2, -1, 1, 2):
            cand_int = q_int + delta
            cand_csd = int_to_csd_digits(cand_int, width)
            cand_nz = [(pos, d) for pos, d in enumerate(cand_csd) if d != 0]
            if len(cand_nz) <= max_terms:
                err = abs(value * scale - cand_int)
                if err < best_err:
                    best_err = err
                    best_kept = sorted(cand_nz, key=lambda t: t[0], reverse=True)
                    approx_int = cand_int
        kept = best_kept

    return approx_int / float(scale), [(d, pos) for pos, d in kept]


# =============================================================================
# 4. Exact LUT6 Tables for Base-2 Softmax, CLZ inv_sqrt, and CLZ Reciprocal
# =============================================================================
def build_pow2_neg_frac_lut(
    frac_bits: int = 6,
    out_bits: int = 6,
    csd_bits: int | None = 6,
    csd_max_terms: int = 3,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build exact LUT for 2^(-f / 2^frac_bits), f in [0, 2^frac_bits - 1].

    Maps fractional delta `f` to value in (0.5, 1.0].
    When `csd_bits` is set, each table entry is quantized to a bounded-term CSD
    fixed-point value (matching multiplier-free RTL rescaling).
    """
    n = 1 << frac_bits
    entries = []
    for f in range(n):
        exact = 2.0 ** (-f / float(n))
        if csd_bits is not None:
            q_val, _ = quantize_scalar_csd(exact, csd_bits, max_terms=csd_max_terms)
        else:
            scale = 1 << out_bits
            q_val = round(exact * scale) / float(scale)
        entries.append(q_val)
    return torch.tensor(entries, dtype=torch.float32, device=device)


def build_inv_sqrt_lut(
    mant_bits: int = 4,
    out_bits: int = 6,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build CLZ `inv_sqrt` LUT indexed by `{parity_r (1b), mant_frac (mant_bits)}`.

    For input `v = 2^e * (1 + m)` with `e = 2q + r` (r in {0, 1}), `m in [0, 1)`:
        1 / sqrt(v) = 2^(-q) * LUT[{r, quant(m)}]
    where:
        r = 0 -> 1 / sqrt(1 + m_mid)         in (0.707, 1.0]
        r = 1 -> 1 / sqrt(2 * (1 + m_mid))   in (0.5, 0.707]
    For mant_bits=4 -> 32 entries = 5-bit address (fits in Artix-7 LUT6_2!).
    """
    n_m = 1 << mant_bits
    scale = 1 << out_bits
    entries = []
    for r in (0, 1):
        for idx in range(n_m):
            # Bin midpoint improves RMS accuracy over floor endpoint
            m_mid = (idx + 0.5) / float(n_m)
            exact = 1.0 / math.sqrt((2.0 if r else 1.0) * (1.0 + m_mid))
            q_val = round(exact * scale) / float(scale)
            entries.append(q_val)
    return torch.tensor(entries, dtype=torch.float32, device=device)


def build_recip_lut(
    mant_bits: int = 4,
    out_bits: int = 8,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build CLZ reciprocal LUT indexed by `mant_frac (mant_bits)` for 1 / (1 + m)."""
    n_m = 1 << mant_bits
    scale = 1 << out_bits
    entries = []
    for idx in range(n_m):
        m_mid = (idx + 0.5) / float(n_m)
        exact = 1.0 / (1.0 + m_mid)
        q_val = round(exact * scale) / float(scale)
        entries.append(q_val)
    return torch.tensor(entries, dtype=torch.float32, device=device)


def clz_floor_log2_int(x_int: torch.Tensor) -> torch.Tensor:
    """Hardware-exact floor(log2(x)) for positive integers x_int >= 1 (CLZ priority encoder).

    Returns -1 where x_int == 0.
    """
    x_safe = torch.clamp(x_int.to(torch.float64), min=1.0)
    # float64 has 53 bits of exact mantissa -> floor(log2) is exact for all <=52-bit ints
    msb = torch.floor(torch.log2(x_safe)).to(torch.int32)
    return torch.where(x_int > 0, msb, torch.full_like(msb, -1))


def bitwise_or_reduce_last_dim(x_u32: torch.Tensor) -> torch.Tensor:
    """Bit-exact bitwise OR reduction across the last dimension (matches mx_quantize OR-tree).

    Works on CPU and CUDA PyTorch tensors without Python element loops.
    """
    # Tree reduction over last dim of size k (typically 16 or 32)
    cur = x_u32
    while cur.shape[-1] > 1:
        n = cur.shape[-1]
        half = n // 2
        merged = torch.bitwise_or(cur[..., :half], cur[..., half : 2 * half])
        if n % 2 == 1:
            merged = torch.cat([merged, cur[..., -1:]], dim=-1)
        cur = merged
    return cur.squeeze(-1)
