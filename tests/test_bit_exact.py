"""Bit-exactness & hardware consistency unit tests for MX-FlashAttn Phase 1."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from mx_flashattn import (
    MXFlashAttnConfig,
    RMSNormConfig,
    RoPEConfig,
    SoftmaxConfig,
    apply_rope_hw,
    compute_error_metrics,
    export_lut6_init_e2m1_mul,
    export_rtl_phase2_vectors,
    get_preset_modes,
    mx_flash_attention,
    mx_mxfp4_qk_dot_aligned,
    pack_ramb36_72b,
    quantize_mxfp4,
    quantize_scalar_csd,
    rms_norm_hw,
    unpack_ramb36_72b,
)
from mx_flashattn.primitives import E2M1_MUL_LUT6_TABLE, int_to_csd_digits
from mx_flashattn.rtl_reference import (
    rtl_mx_dot_k16_from_72b,
    rtl_mx_quantize_fixed_k16,
    rtl_shared_max_align,
)


def test_lut6_e2m1_init_matches_exact_table():
    """Verify the 8 exported 64-bit Xilinx LUT6 INITs reproduce all 64 E2M1xE2M1 products."""
    inits = export_lut6_init_e2m1_mul()
    assert len(inits) == 8
    init_ints = [int(s.split("'h")[1], 16) for s in inits]

    for idx in range(64):
        recon = 0
        for b in range(8):
            if (init_ints[b] >> idx) & 1:
                recon |= 1 << b
        assert recon == E2M1_MUL_LUT6_TABLE[idx]


def test_ramb36_72b_exact_pack_unpack():
    """Verify exact 72-bit RAMB36E1 SDP (DO[63:0] + DOP[7:0]) round-trip packing."""
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 16, size=(4, 8, 16), dtype=np.uint8)
    exps = rng.integers(0, 255, size=(4, 8), dtype=np.uint8)

    words = pack_ramb36_72b(codes, exps)
    # Every word must fit strictly in 72 bits
    for w in words.reshape(-1):
        assert 0 <= int(w) < (1 << 72)

    codes_rt, exps_rt = unpack_ramb36_72b(words)
    assert np.array_equal(codes_rt, codes)
    assert np.array_equal(exps_rt, exps)


def test_rtl_bitwise_or_quantizer_matches_vectorized_mxfp4():
    """Verify scalar Bitwise-OR + CLZ RTL quantizer matches vectorized PyTorch MXFP4 bit-for-bit."""
    rng = np.random.default_rng(7)
    frac_bits = 8
    for _ in range(50):
        # Mix normal values, zero blocks, and 10x outliers
        x_int = rng.integers(-1024, 1025, size=16).tolist()
        if rng.random() < 0.1:
            x_int = [0] * 16
        elif rng.random() < 0.3:
            x_int[0] *= 8

        word_rtl = rtl_mx_quantize_fixed_k16(x_int, frac_bits=frac_bits)
        codes_rtl, exp_rtl = unpack_ramb36_72b(np.array([word_rtl], dtype=object))

        x_f32 = torch.tensor([v / float(1 << frac_bits) for v in x_int], dtype=torch.float32)
        mx = quantize_mxfp4(x_f32, block_size=16)

        assert int(exp_rtl[0]) == int(mx.exp_e8m0[0].item())
        assert np.array_equal(codes_rtl[0], mx.codes_u4[0].numpy())


def test_rtl_72b_dot_and_shared_max_align_exact_match():
    """Verify scalar 72b RAMB36E1 dot + shared-max align equals vectorized GPU mx_mxfp4_qk_dot_aligned."""
    torch.manual_seed(99)
    q = torch.randn(1, 1, 8, 64)
    k = torch.randn(1, 1, 8, 64)
    # Inject zero block and outlier block
    q[0, 0, 2, 16:32] = 0.0
    k[0, 0, 0, 0:16] *= 20.0

    q_mx = quantize_mxfp4(q, block_size=16)
    k_mx = quantize_mxfp4(k, block_size=16)
    s_mant_vec, e_max_vec = mx_mxfp4_qk_dot_aligned(q_mx, k_mx)

    q_words = pack_ramb36_72b(q_mx.codes_u4.numpy(), q_mx.exp_e8m0.numpy())  # (1, 1, 8, 4)
    k_words = pack_ramb36_72b(k_mx.codes_u4.numpy(), k_mx.exp_e8m0.numpy())

    for qi in range(8):
        for kj in range(8):
            blk_res = [
                rtl_mx_dot_k16_from_72b(int(q_words[0, 0, qi, g]), int(k_words[0, 0, kj, g]))
                for g in range(4)
            ]
            s_rtl, e_rtl = rtl_shared_max_align(blk_res)
            assert s_rtl == int(s_mant_vec[0, 0, qi, kj].item())
            if s_rtl != 0:
                assert e_rtl == int(e_max_vec[0, 0, qi, kj].item())


def test_csd_canonical_and_bounded_terms():
    """Verify CSD representation has no adjacent non-zeros and respects max_terms."""
    for v in range(-128, 129):
        digits = int_to_csd_digits(v, width=9)
        assert sum(d * (1 << i) for i, d in enumerate(digits)) == v
        for i in range(len(digits) - 1):
            assert not (digits[i] != 0 and digits[i + 1] != 0)

    for f in range(64):
        exact = 2.0 ** (-f / 64.0)
        q_val, terms = quantize_scalar_csd(exact, frac_bits=6, max_terms=3)
        assert len(terms) <= 3
        assert abs(q_val - exact) < 0.025


def test_online_base2_softmax_ping_pong_fidelity():
    """Verify 2-way associative ping-pong matches single-lane streaming and exact exp()."""
    torch.manual_seed(11)
    q = torch.randn(2, 4, 32, 64)
    k = torch.randn(2, 4, 32, 64)
    v = torch.randn(2, 4, 32, 64)
    k[:, :, 0, :] *= 10.0  # Attention sink

    ref, _ = mx_flash_attention(q, k, v, get_preset_modes()["fp32"], causal=True)

    cfg_pp = MXFlashAttnConfig(
        name="pp",
        qkv_format="fp32",
        softmax=SoftmaxConfig(mode="base2_online_hw", score_frac_bits=6, csd_bits=6, ping_pong_2way=True),
    )
    cfg_seq = MXFlashAttnConfig(
        name="seq",
        qkv_format="fp32",
        softmax=SoftmaxConfig(mode="base2_online_hw", score_frac_bits=6, csd_bits=6, ping_pong_2way=False),
    )
    out_pp, _ = mx_flash_attention(q, k, v, cfg_pp, causal=True)
    out_seq, _ = mx_flash_attention(q, k, v, cfg_seq, causal=True)

    m_pp = compute_error_metrics(ref, out_pp)
    m_diff = compute_error_metrics(out_seq, out_pp)
    assert m_pp["sqnr_db"] > 28.0
    assert m_pp["cosine_sim"] > 0.999
    assert m_diff["sqnr_db"] > 35.0


def test_shift_rmsnorm_and_shift_rope_fidelity_and_edge_cases():
    """Verify shift_rmsnorm (CLZ+LUT6_2) and shift_rope (CSD + Micro-CORDIC) fidelity & zero safety."""
    torch.manual_seed(5)
    x = torch.randn(2, 32, 64)
    x[:, :, 3] *= 15.0  # Outlier channel
    x_zero = torch.zeros(1, 4, 64)

    ref_norm = rms_norm_hw(x, RMSNormConfig(mode="exact"))
    hw_norm = rms_norm_hw(x, RMSNormConfig(mode="shift_rmsnorm", squarer_mag_bits=6, inv_sqrt_mant_bits=4))
    m_norm = compute_error_metrics(ref_norm, hw_norm)
    assert m_norm["sqnr_db"] > 28.0
    assert m_norm["cosine_sim"] > 0.999

    # Zero-input safety (no NaN/Inf)
    z_out = rms_norm_hw(x_zero, RMSNormConfig(mode="shift_rmsnorm"))
    assert torch.isfinite(z_out).all()

    q = torch.randn(2, 4, 64, 64)
    k = torch.randn(2, 4, 64, 64)
    q_ref, k_ref = apply_rope_hw(q, k, RoPEConfig(mode="exact"))
    q_csd, k_csd = apply_rope_hw(q, k, RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3))
    q_cor, k_cor = apply_rope_hw(q, k, RoPEConfig(mode="shift_cordic", cordic_stages=6))

    assert compute_error_metrics(q_ref, q_csd)["sqnr_db"] > 30.0
    assert compute_error_metrics(q_ref, q_cor)["sqnr_db"] > 28.0
    assert compute_error_metrics(k_ref, k_csd)["cosine_sim"] > 0.999
    assert compute_error_metrics(k_ref, k_cor)["cosine_sim"] > 0.999


def test_export_phase2_rtl_vectors():
    """Verify Phase-2 72-bit RAMB36E1 hex and LUT6 INIT svh export cleanly."""
    with tempfile.TemporaryDirectory() as tmp:
        info = export_rtl_phase2_vectors(tmp, seq_len=16, head_dim=64)
        assert info["num_72b_words_per_tensor"] == 16 * 4
        with open(os.path.join(tmp, "k_ramb36_72b.hex"), encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        assert len(lines) == 64
        assert all(len(ln) == 18 for ln in lines)  # 18 hex digits = 72 bits exact
        assert os.path.exists(os.path.join(tmp, "mx_lut6_inits.svh"))
