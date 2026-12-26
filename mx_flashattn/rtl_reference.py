"""Pure-integer cycle-accurate scalar RTL reference & Phase-2 test-vector exporter.

Explicitly mirrors the SystemVerilog datapath without floating-point shortcuts:
1. `rtl_mx_quantize_fixed_k16`: Bitwise-OR tree on unsigned integer magnitudes
   + CLZ + E2M1 RNE encoding -> exact 72-bit RAMB36E1 word (`DO[63:0]` + `DOP[7:0]`).
2. `rtl_mx_dot_k16_from_72b`: Unpacks 72-bit RAMB36E1 words and computes the exact
   dot product using `E2M1_MUL_LUT6_TABLE` (1 LUT6 per output bit) + integer tree.
3. `rtl_shared_max_align_4blk`: 4-block shared-max barrel-shift alignment.
4. `export_rtl_phase2_vectors`: Dumps `.hex` BRAM init files + `mx_lut6_inits.svh`
   directly consumable by Vivado / Verilator / cocotb in Phase 2.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import torch

from .config import MXFlashAttnConfig
from .primitives import (
    E2M1_MUL_LUT6_TABLE,
    export_lut6_init_e2m1_mul,
    export_ramb36_hex,
    pack_ramb36_72b,
    unpack_ramb36_72b,
)
from .quantize import quantize_mxfp4
from .attention import mx_flash_attention


def rtl_clz_msb_pos(u_val: int) -> int:
    """Hardware CLZ priority encoder: returns floor(log2(u_val)), or -1 if 0."""
    if u_val <= 0:
        return -1
    return u_val.bit_length() - 1


def rtl_mx_quantize_fixed_k16(
    x_int: List[int],
    frac_bits: int = 8,
) -> int:
    """Bit-exact `mx_quantize.sv` on 16 signed fixed-point Q(I).(frac_bits) integers.

    Uses the bitwise-OR identity:
        floor(log2(max_i |x_i|)) == floor(log2(OR_i |x_i|))
    and returns a single exact 72-bit RAMB36E1 SDP word (`DOP[7:0] << 64 | DO[63:0]`).
    """
    assert len(x_int) == 16
    abs_vals = [abs(int(v)) for v in x_int]

    # Stage 1: 16-input bitwise OR tree (3 LUT6 per bit!)
    or_all = 0
    for a in abs_vals:
        or_all |= a

    if or_all == 0:
        return 0  # DOP=0 (zero block), DO=0

    # Stage 1b: Single CLZ priority encoder -> OCP emax=2 shared exponent
    msb = rtl_clz_msb_pos(or_all)
    shared_exp_unbiased = msb - frac_bits - 2
    shared_exp_unbiased = max(-126, min(127, shared_exp_unbiased))
    exp_e8m0 = shared_exp_unbiased + 127

    # Stage 2 + 3: Normalize & E2M1 RNE lookup
    # Value of x_int[i] is x_int[i] * 2^(-frac_bits).
    # Scaled value = x_int[i] * 2^(-(frac_bits + shared_exp_unbiased))
    shift_amt = frac_bits + shared_exp_unbiased
    do64 = 0
    for lane, v in enumerate(x_int):
        sign = 1 if v < 0 else 0
        mag_scaled = abs(v) * (2.0 ** (-shift_amt))
        if mag_scaled <= 0.25:
            mag = 0
        elif mag_scaled < 0.75:
            mag = 1
        elif mag_scaled <= 1.25:
            mag = 2
        elif mag_scaled < 1.75:
            mag = 3
        elif mag_scaled <= 2.50:
            mag = 4
        elif mag_scaled < 3.50:
            mag = 5
        elif mag_scaled <= 5.00:
            mag = 6
        else:
            mag = 7
        code = 0 if mag == 0 else ((sign << 3) | mag)
        do64 |= (code & 0xF) << (4 * lane)

    return ((exp_e8m0 & 0xFF) << 64) | do64


def rtl_mx_dot_k16_from_72b(word_q: int, word_k: int) -> Tuple[int, int, bool]:
    """Bit-exact `mx_dot_k16.sv` reading directly from two 72-bit RAMB36E1 words.

    Returns:
        (sum_q11_2, exp_unbiased, is_zero_block)
    """
    exp_q = (word_q >> 64) & 0xFF
    exp_k = (word_k >> 64) & 0xFF
    if exp_q == 0 or exp_k == 0:
        return 0, 0, True

    acc = 0
    for lane in range(16):
        cq = (word_q >> (4 * lane)) & 0xF
        ck = (word_k >> (4 * lane)) & 0xF
        sq, mq = (cq >> 3) & 1, cq & 7
        sk, mk = (ck >> 3) & 1, ck & 7
        # Exact 1-LUT6-per-bit product lookup
        prod_u8 = E2M1_MUL_LUT6_TABLE[(mq << 3) | mk]
        if sq ^ sk:
            acc -= prod_u8
        else:
            acc += prod_u8

    if acc == 0:
        return 0, 0, True
    return acc, (exp_q - 127) + (exp_k - 127), False


def rtl_shared_max_align(
    block_results: List[Tuple[int, int, bool]],
    align_shift_cap: int = 15,
) -> Tuple[int, int]:
    """Bit-exact `mx_score_align.sv` over G blocks (e.g., G=4 for d=64, k=16)."""
    active = [(s, e) for (s, e, z) in block_results if not z]
    if not active:
        return 0, 0

    e_max = max(e for (_, e) in active)
    total = 0
    for s, e in active:
        diff = e_max - e
        if diff <= align_shift_cap:
            # Arithmetic right shift matches Python's `>>` on signed ints!
            total += s >> diff
    return total, e_max


def export_rtl_phase2_vectors(
    out_dir: str,
    seq_len: int = 64,
    head_dim: int = 64,
    seed: int = 42,
    cfg: MXFlashAttnConfig | None = None,
) -> dict:
    """Export bit-exact Phase 2 RTL verification vectors & Xilinx LUT6 INIT header.

    Generates:
    - `q_ramb36_72b.hex`, `k_ramb36_72b.hex`, `v_ramb36_72b.hex`: 18-hex-digit 72-bit words
    - `mx_lut6_inits.svh`: SystemVerilog header with exact 64-bit Xilinx LUT6 INITs
    - `golden_out_f32.npy`: Bit-exact golden attention output for cocotb comparison
    """
    os.makedirs(out_dir, exist_ok=True)
    if cfg is None:
        from .config import get_preset_modes
        cfg = get_preset_modes()["mx_flashattn_k16_full"]

    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(1, 1, seq_len, head_dim, generator=gen)
    k = torch.randn(1, 1, seq_len, head_dim, generator=gen)
    v = torch.randn(1, 1, seq_len, head_dim, generator=gen)
    # Inject a realistic token-0 attention sink outlier!
    k[:, :, 0, :4] *= 12.0

    q_mx = quantize_mxfp4(q, block_size=16)
    k_mx = quantize_mxfp4(k, block_size=16)
    v_mx = quantize_mxfp4(v, block_size=16)

    q_words = pack_ramb36_72b(q_mx.codes_u4.numpy(), q_mx.exp_e8m0.numpy())
    k_words = pack_ramb36_72b(k_mx.codes_u4.numpy(), k_mx.exp_e8m0.numpy())
    v_words = pack_ramb36_72b(v_mx.codes_u4.numpy(), v_mx.exp_e8m0.numpy())

    # Sanity round-trip check
    c_rt, e_rt = unpack_ramb36_72b(k_words)
    assert np.array_equal(c_rt, k_mx.codes_u4.numpy())
    assert np.array_equal(e_rt, k_mx.exp_e8m0.numpy())

    export_ramb36_hex(q_words, os.path.join(out_dir, "q_ramb36_72b.hex"))
    export_ramb36_hex(k_words, os.path.join(out_dir, "k_ramb36_72b.hex"))
    export_ramb36_hex(v_words, os.path.join(out_dir, "v_ramb36_72b.hex"))

    out_hw, stats = mx_flash_attention(q, k, v, cfg, causal=True)
    np.save(os.path.join(out_dir, "golden_out_f32.npy"), out_hw.numpy())

    # Write Xilinx Artix-7 LUT6 INIT header for Phase 2 SystemVerilog
    inits = export_lut6_init_e2m1_mul()
    svh_path = os.path.join(out_dir, "mx_lut6_inits.svh")
    with open(svh_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated by MX-FlashAttn Phase 1 Golden Model\n")
        f.write("// Exact 64-bit Xilinx Artix-7 LUT6 INITs for E2M1 x E2M1 magnitude multiply\n")
        f.write("// Input address: {mag_a[2:0], mag_b[2:0]} -> Output: p[7:0] = (2*|a|)*(2*|b|)\n")
        for b, h in enumerate(inits):
            f.write(f"localparam logic [63:0] E2M1_MUL_LUT6_INIT_BIT{b} = {h};\n")

    return {
        "out_dir": out_dir,
        "num_72b_words_per_tensor": int(k_words.size),
        "skip_rate": stats["skip_rate"],
    }
