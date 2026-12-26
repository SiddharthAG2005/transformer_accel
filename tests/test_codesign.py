"""Unit tests for SW-HW Co-Design extensions: FWHT-16/64, STE QAT, and Mixed-Precision."""

from __future__ import annotations

import torch

from benchmarks.outlier_stress import _generate_stress_tensors
from mx_flashattn import (
    MXFlashAttnConfig,
    MXFlashTransformerBlock,
    SoftmaxConfig,
    compute_error_metrics,
    disable_ste_qat,
    enable_ste_qat,
    fwht_last_dim,
    get_preset_modes,
    mx_flash_attention,
    rtl_fwht16_int,
    select_mixed_precision_schedule,
)


def test_fwht16_and_fwht64_orthogonality_and_self_inverse():
    """Verify FWHT-16 and FWHT-64 are exact involutions (H(H(x)) == x) and preserve dot products."""
    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 4, 16, 64)

    for blk in (16, 64):
        qh = fwht_last_dim(q, block_size=blk, normalize=True)
        kh = fwht_last_dim(k, block_size=blk, normalize=True)

        # Self-inverse check
        q_rt = fwht_last_dim(qh, block_size=blk, normalize=True)
        assert torch.allclose(q, q_rt, atol=1e-5)

        # Exact dot-product invariance: (Q H)(K H)^T == Q K^T
        dot_orig = torch.matmul(q, k.transpose(-2, -1))
        dot_rot = torch.matmul(qh, kh.transpose(-2, -1))
        assert torch.allclose(dot_orig, dot_rot, atol=1e-4)


def test_rtl_fwht16_int_matches_torch():
    """Verify pure-integer scalar `rtl_fwht16_int` matches PyTorch `fwht_last_dim`."""
    # Multiples of 4 ensure exact division by sqrt(16)=4 without truncation bias
    x_int = [4 * ((i * 7 - 5) % 13 - 6) for i in range(16)]
    out_rtl = rtl_fwht16_int(x_int)
    out_pt = fwht_last_dim(torch.tensor(x_int, dtype=torch.float32), block_size=16, normalize=True)
    assert out_rtl == [int(round(v)) for v in out_pt.tolist()]


def test_fwht_improves_mxfp4_under_severe_outliers():
    """Verify FWHT-16 / FWHT-64 boosts MXFP4-k16 SQNR on outlier-heavy attention."""
    _, q, k, v = _generate_stress_tensors("llm_attention_sink", batch=2, heads=4, seq_len=64, head_dim=64)
    modes = get_preset_modes()
    ref, _ = mx_flash_attention(q, k, v, modes["fp32"], causal=True)
    out_no_fwht, _ = mx_flash_attention(q, k, v, modes["mx_flashattn_k16_full"], causal=True)
    out_fwht64, _ = mx_flash_attention(q, k, v, modes["mx_flashattn_k16_fwht64_full"], causal=True)

    sqnr_no = compute_error_metrics(ref, out_no_fwht)["sqnr_db"]
    sqnr_64 = compute_error_metrics(ref, out_fwht64)["sqnr_db"]
    assert sqnr_64 > sqnr_no + 2.0


def test_ste_qat_backward_gradients_flow_cleanly():
    """Verify Hardware-in-the-Loop STE QAT (and native base-2) produces finite non-zero gradients."""
    torch.manual_seed(3)
    modes = get_preset_modes()
    blk = MXFlashTransformerBlock(d_model=64, n_heads=1, mlp_ratio=2.0, use_rope=True)
    for cfg_name in ("mx_flashattn_k16_fwht16_full", "mx_flashattn_k16_fwht16_native_b2"):
        blk.zero_grad()
        enable_ste_qat(blk, modes[cfg_name])
        x = torch.randn(2, 16, 64, requires_grad=True)
        y = blk(x)
        loss = y.pow(2).mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad.abs().sum().item() > 0.0
        assert blk.qkv.weight.grad is not None and torch.isfinite(blk.qkv.weight.grad).all()
        disable_ste_qat(blk, modes[cfg_name])


def test_mixed_precision_scheduler_ranks_outliers_correctly():
    """Verify adaptive scheduler promotes the highest-outlier layers to MXINT5."""
    modes = get_preset_modes()
    ratios = {0: 8.0, 1: 12.0, 2: 25.0, 3: 6.0, 4: 30.0, 5: 9.0, 6: 18.0, 7: 7.0}
    sched, promoted, avg_bits = select_mixed_precision_schedule(
        ratios, 0.25, modes["mx_flashattn_k16_full"], modes["mxint5_k16_full"]
    )
    assert promoted == [2, 4]
    assert sched[4].qkv_format == "mxint5_k16"
    assert sched[0].qkv_format == "mxfp4_k16"
    assert abs(avg_bits - 4.75) < 1e-6
