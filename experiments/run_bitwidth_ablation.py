"""Phase 1 Bit-Width Lock-Down Ablation Suite.

Quantitatively locks down every RTL parameter before Phase 2 SystemVerilog:
1. Base-2 Online Softmax grid: Q8.4 vs Q8.5 vs Q8.6 x 4b/5b/6b/7b CSD + Ping-Pong
2. shift_rmsnorm grid: squarer bits (5/6/7) x inv_sqrt LUT mantissa bits (3/4/5/6)
3. shift_rope grid: exact vs CSD (4/5/6/7b) vs Micro-CORDIC (4/6/8/10 stages)
4. Exports exact 72-bit RAMB36E1 `.hex` vectors + Xilinx LUT6 INIT `.svh` header
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running directly as `python experiments/run_bitwidth_ablation.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import torch

from benchmarks.outlier_stress import _generate_stress_tensors
from mx_flashattn import (
    MXFlashAttnConfig,
    RMSNormConfig,
    RoPEConfig,
    SoftmaxConfig,
    apply_rope_hw,
    compute_error_metrics,
    export_rtl_phase2_vectors,
    mx_flash_attention,
    rms_norm_hw,
)


def run_softmax_bitwidth_sweep(device: str = "cpu", seq_len: int = 128, head_dim: int = 64) -> pd.DataFrame:
    """Sweep Q8.F score precision x CSD rescaler bit-width x 2-way Ping-Pong."""
    rows = []
    regimes = ["gaussian_clean", "llm_attention_sink", "multi_scale_channels"]

    with torch.no_grad():
        for regime in regimes:
            _, q, k, v = _generate_stress_tensors(regime, batch=2, heads=8, seq_len=seq_len, head_dim=head_dim, device=device)

            # Reference: FP32 QKV + exact exp() Softmax
            ref_fp32, _ = mx_flash_attention(
                q, k, v,
                MXFlashAttnConfig(name="fp32", qkv_format="fp32", softmax=SoftmaxConfig(mode="exact_exp")),
                causal=True,
            )
            # MXFP4-k16 + exact exp() Softmax (isolates Softmax error from MXFP4 quant error!)
            ref_mx_exact_sm, _ = mx_flash_attention(
                q, k, v,
                MXFlashAttnConfig(name="mx_exact_sm", qkv_format="mxfp4_k16", softmax=SoftmaxConfig(mode="exact_exp")),
                causal=True,
            )

            # Ideal base-2 online reference
            out_b2, _ = mx_flash_attention(
                q, k, v,
                MXFlashAttnConfig(name="b2_exact", qkv_format="mxfp4_k16", softmax=SoftmaxConfig(mode="base2_online_exact")),
                causal=True,
            )
            m_fp32 = compute_error_metrics(ref_fp32, out_b2)
            m_iso = compute_error_metrics(ref_mx_exact_sm, out_b2)
            rows.append({
                "regime": regime,
                "score_fmt": "fp32_base2",
                "score_frac_bits": -1,
                "csd_bits": -1,
                "ping_pong": False,
                "sqnr_vs_fp32_db": m_fp32["sqnr_db"],
                "sqnr_vs_mx_exact_sm_db": m_iso["sqnr_db"],
                "cosine_vs_fp32": m_fp32["cosine_sim"],
                "skip_rate": 0.0,
            })

            for frac_bits in (4, 5, 6):
                for csd_bits in (4, 5, 6, 7):
                    max_terms = 2 if csd_bits <= 5 else 3
                    for ping_pong in (False, True):
                        cfg = MXFlashAttnConfig(
                            name=f"Q14.{frac_bits}_CSD{csd_bits}_PP{int(ping_pong)}",
                            qkv_format="mxfp4_k16",
                            softmax=SoftmaxConfig(
                                mode="base2_online_hw",
                                score_int_bits=14,
                                score_frac_bits=frac_bits,
                                lut_out_bits=csd_bits,
                                csd_bits=csd_bits,
                                csd_max_terms=max_terms,
                                ping_pong_2way=ping_pong,
                                recip_lut_bits=6,
                            ),
                        )
                        out_hw, stats = mx_flash_attention(q, k, v, cfg, causal=True)
                        m_fp32 = compute_error_metrics(ref_fp32, out_hw)
                        m_iso = compute_error_metrics(ref_mx_exact_sm, out_hw)
                        rows.append({
                            "regime": regime,
                            "score_fmt": f"Q14.{frac_bits}",
                            "score_frac_bits": frac_bits,
                            "csd_bits": csd_bits,
                            "ping_pong": ping_pong,
                            "sqnr_vs_fp32_db": m_fp32["sqnr_db"],
                            "sqnr_vs_mx_exact_sm_db": m_iso["sqnr_db"],
                            "cosine_vs_fp32": m_fp32["cosine_sim"],
                            "skip_rate": stats["skip_rate"],
                        })
    return pd.DataFrame(rows)


def run_rmsnorm_bitwidth_sweep(device: str = "cpu", seq_len: int = 128, head_dim: int = 64) -> pd.DataFrame:
    """Sweep shift_rmsnorm squarer_mag_bits x inv_sqrt_mant_bits (CLZ + LUT6_2)."""
    rows = []
    regimes = ["gaussian_clean", "llm_attention_sink", "multi_scale_channels"]

    with torch.no_grad():
        for regime in regimes:
            x_in, _, _, _ = _generate_stress_tensors(regime, batch=4, heads=1, seq_len=seq_len, head_dim=head_dim, device=device)
            ref = rms_norm_hw(x_in, RMSNormConfig(mode="exact"))
            for sq_bits in (5, 6, 7):
                for mant_bits in (3, 4, 5, 6):
                    out_bits = max(6, mant_bits + 2)
                    cfg = RMSNormConfig(
                        mode="shift_rmsnorm",
                        squarer_mag_bits=sq_bits,
                        inv_sqrt_mant_bits=mant_bits,
                        inv_sqrt_out_bits=out_bits,
                    )
                    out = rms_norm_hw(x_in, cfg)
                    m = compute_error_metrics(ref, out)
                    # LUT addr = 1 (parity) + mant_bits
                    addr_bits = 1 + mant_bits
                    lut_prim = "LUT4/LUT6_2" if addr_bits <= 5 else ("LUT6" if addr_bits == 6 else "LUT6+MUXF7")
                    rows.append({
                        "regime": regime,
                        "squarer_mag_bits": sq_bits,
                        "inv_sqrt_mant_bits": mant_bits,
                        "inv_sqrt_addr_bits": addr_bits,
                        "artix7_primitive": lut_prim,
                        "sqnr_db": m["sqnr_db"],
                        "cosine_sim": m["cosine_sim"],
                        "rel_l2_err": m["rel_l2_err"],
                        "max_abs_err": m["max_abs_err"],
                    })
    return pd.DataFrame(rows)


def run_rope_bitwidth_sweep(device: str = "cpu", seq_len: int = 128, head_dim: int = 64) -> pd.DataFrame:
    """Sweep shift_rope CSD (4-7 bits) vs Micro-CORDIC (4-10 stages)."""
    rows = []
    with torch.no_grad():
        _, q, k, _ = _generate_stress_tensors("llm_attention_sink", batch=2, heads=8, seq_len=seq_len, head_dim=head_dim, device=device)
        q_ref, k_ref = apply_rope_hw(q, k, RoPEConfig(mode="exact"))

        for csd_bits in (4, 5, 6, 7):
            max_terms = 2 if csd_bits <= 5 else 3
            q_o, k_o = apply_rope_hw(q, k, RoPEConfig(mode="shift_csd", csd_bits=csd_bits, csd_max_terms=max_terms))
            mq = compute_error_metrics(q_ref, q_o)
            mk = compute_error_metrics(k_ref, k_o)
            rows.append({
                "method": f"shift_csd_{csd_bits}b",
                "family": "CSD_ROM",
                "param": csd_bits,
                "max_terms_or_stages": max_terms,
                "q_sqnr_db": mq["sqnr_db"],
                "k_sqnr_db": mk["sqnr_db"],
                "q_cosine": mq["cosine_sim"],
                "k_cosine": mk["cosine_sim"],
            })

        for stages in (4, 6, 8, 10):
            q_o, k_o = apply_rope_hw(q, k, RoPEConfig(mode="shift_cordic", cordic_stages=stages))
            mq = compute_error_metrics(q_ref, q_o)
            mk = compute_error_metrics(k_ref, k_o)
            rows.append({
                "method": f"cordic_{stages}stg",
                "family": "MicroCORDIC",
                "param": stages,
                "max_terms_or_stages": stages,
                "q_sqnr_db": mq["sqnr_db"],
                "k_sqnr_db": mk["sqnr_db"],
                "q_cosine": mq["cosine_sim"],
                "k_cosine": mk["cosine_sim"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="MX-FlashAttn Phase 1 Bit-Width Lock-Down Ablation")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--rtl-vec-dir", default="rtl_vectors")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Bit-Width Ablation] Running on device={device}")

    df_sm = run_softmax_bitwidth_sweep(device=device)
    df_sm.to_csv(os.path.join(args.out_dir, "ablation_softmax_bitwidths.csv"), index=False)

    df_rn = run_rmsnorm_bitwidth_sweep(device=device)
    df_rn.to_csv(os.path.join(args.out_dir, "ablation_rmsnorm_bitwidths.csv"), index=False)

    df_rp = run_rope_bitwidth_sweep(device=device)
    df_rp.to_csv(os.path.join(args.out_dir, "ablation_rope_bitwidths.csv"), index=False)

    # Export Phase 2 RTL vectors (72-bit RAMB36E1 hex + LUT6 INIT header)
    vec_info = export_rtl_phase2_vectors(args.rtl_vec_dir, seq_len=64, head_dim=64)

    print("\n=== Softmax Q14.F x CSD Summary (gaussian_clean, ping_pong=True) ===")
    sub = df_sm[(df_sm["regime"] == "gaussian_clean") & (df_sm["ping_pong"] == True) & (df_sm["score_frac_bits"] > 0)]
    print(sub[["score_fmt", "csd_bits", "sqnr_vs_fp32_db", "sqnr_vs_mx_exact_sm_db", "skip_rate"]].to_string(index=False))

    print("\n=== Shift-RMSNorm Summary (llm_attention_sink, squarer=6b) ===")
    sub_rn = df_rn[(df_rn["regime"] == "llm_attention_sink") & (df_rn["squarer_mag_bits"] == 6)]
    print(sub_rn[["inv_sqrt_mant_bits", "artix7_primitive", "sqnr_db", "cosine_sim"]].to_string(index=False))

    print("\n=== Shift-RoPE Summary (CSD vs Micro-CORDIC) ===")
    print(df_rp[["method", "q_sqnr_db", "k_sqnr_db", "q_cosine"]].to_string(index=False))

    print(f"\n[RTL Vectors Exported] {vec_info}")


if __name__ == "__main__":
    main()
