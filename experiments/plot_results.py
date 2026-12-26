"""Publication-ready plots and Markdown/LaTeX summary tables from Phase 1 CSVs."""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_mx_flashattn")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_format_comparison(df_stress: pd.DataFrame, fig_dir: str) -> None:
    """Fig 1: Precision & Full-Hardware SQNR across Outlier Stress Regimes."""
    keep_modes = [
        "fp16",
        "static_int8",
        "static_int4",
        "mxfp4_k32_exact_sm",
        "mxfp4_k16_exact_sm",
        "mxint5_k16_exact_sm",
        "mx_flashattn_k16_full",
        "mx_flashattn_k16_cordic",
    ]
    df = df_stress[df_stress["mode"].isin(keep_modes)].copy()
    if df.empty:
        return

    regimes = list(df["benchmark"].unique())
    modes = [m for m in keep_modes if m in set(df["mode"])]
    x = np.arange(len(regimes))
    width = 0.82 / max(len(modes), 1)

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=180)
    for i, mode in enumerate(modes):
        vals = []
        for reg in regimes:
            row = df[(df["benchmark"] == reg) & (df["mode"] == mode)]
            vals.append(float(row["attn_sqnr_db"].iloc[0]) if not row.empty else 0.0)
        offset = (i - len(modes) / 2.0 + 0.5) * width
        ax.bar(x + offset, np.clip(vals, 0, 65), width=width, label=mode)

    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("stress:", "") for r in regimes], fontsize=10)
    ax.set_ylabel("Attention Output SQNR (dB) [Higher = Better]", fontsize=10)
    ax.set_title("MX-FlashAttn Phase 1: Outlier-Heavy Attention Fidelity (0-DSP Formats vs Baselines)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_format_comparison.png"))
    plt.close(fig)


def plot_softmax_heatmap(df_sm: pd.DataFrame, fig_dir: str) -> None:
    """Fig 2: Base-2 Online Softmax Q14.F x CSD bit-width SQNR heatmap."""
    sub = df_sm[(df_sm["regime"] == "gaussian_clean") & (df_sm["ping_pong"] == True) & (df_sm["score_frac_bits"] > 0)]
    if sub.empty:
        return

    piv = sub.pivot(index="score_fmt", columns="csd_bits", values="sqnr_vs_mx_exact_sm_db")
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=180)
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([f"{c}b CSD" for c in piv.columns])
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(list(piv.index))
    ax.set_xlabel("CSD Rescaler & LUT6 Output Precision")
    ax.set_ylabel("Base-2 Score Fixed-Point Format")
    ax.set_title("Isolated Base-2 Online Softmax SQNR vs Exact exp() [dB]\n(Smooth Attention Regime, 2-Way Ping-Pong, 6b Recip LUT6)")

    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            ax.text(c, r, f"{piv.values[r, c]:.1f} dB", ha="center", va="center", color="white", fontweight="bold")

    fig.colorbar(im, ax=ax, label="SQNR vs MXFP4 + Exact exp() (dB)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_softmax_bitwidth_heatmap.png"))
    plt.close(fig)


def plot_plumbing_ablation(df_rn: pd.DataFrame, df_rp: pd.DataFrame, fig_dir: str) -> None:
    """Fig 3: shift_rmsnorm (CLZ+LUT6) and shift_rope (CSD vs Micro-CORDIC) ablations."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    # Left: shift_rmsnorm
    sub_rn = df_rn[df_rn["regime"] == "llm_attention_sink"]
    for sq_b, grp in sub_rn.groupby("squarer_mag_bits"):
        axes[0].plot(grp["inv_sqrt_mant_bits"], grp["sqnr_db"], marker="o", label=f"Squarer {sq_b}b")
    axes[0].set_xlabel("inv_sqrt LUT Mantissa Bits (+1 parity bit)")
    axes[0].set_ylabel("RMSNorm Output SQNR (dB)")
    axes[0].set_title("shift_rmsnorm: CLZ + LUT6_2 Bit-Width Sweep")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Right: shift_rope
    axes[1].bar(df_rp["method"], df_rp["q_sqnr_db"], color=["#2b7bba" if f == "CSD_ROM" else "#d95f02" for f in df_rp["family"]])
    axes[1].set_ylabel("RoPE Output SQNR (dB)")
    axes[1].set_title("shift_rope: Quarter-Wave CSD vs Micro-CORDIC")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_plumbing_ablation.png"))
    plt.close(fig)


def plot_workload_accuracy(df_bench: pd.DataFrame, fig_dir: str) -> None:
    """Fig 4: End-to-End Task Top-1 Accuracy across Real Transformer Workloads."""
    if df_bench.empty or "top1_acc_pct" not in df_bench.columns:
        return
    keep_modes = [
        "fp32",
        "fp16",
        "static_int8",
        "static_int4",
        "mxfp4_k32_exact_sm",
        "mxfp4_k16_exact_sm",
        "mx_flashattn_k16_full",
        "mxint5_k16_full",
    ]
    df = df_bench[df_bench["mode"].isin(keep_modes)].copy()
    benchmarks = list(df["benchmark"].unique())
    modes = [m for m in keep_modes if m in set(df["mode"])]
    if not benchmarks or not modes:
        return

    x = np.arange(len(benchmarks))
    width = 0.82 / len(modes)

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=180)
    for i, mode in enumerate(modes):
        vals = []
        for b in benchmarks:
            row = df[(df["benchmark"] == b) & (df["mode"] == mode)]
            vals.append(float(row["top1_acc_pct"].iloc[0]) if not row.empty else 0.0)
        offset = (i - len(modes) / 2.0 + 0.5) * width
        ax.bar(x + offset, vals, width=width, label=mode)

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=9)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("End-to-End Transformer Task Accuracy Across All Precision & 0-DSP Hardware Modes")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_workload_accuracy.png"))
    plt.close(fig)


def write_summary_markdown(results_dir: str) -> None:
    """Generate publication-ready Markdown + LaTeX summary tables in `results/summary_tables.md`."""
    lines = ["# MX-FlashAttn Phase 1 — Bit-Exact Accuracy & Bit-Width Summary\n"]

    stress_path = os.path.join(results_dir, "benchmark_outlier_stress.csv")
    if os.path.exists(stress_path):
        df = pd.read_csv(stress_path)
        piv = df.pivot(index="mode", columns="benchmark", values="attn_sqnr_db").round(2)
        lines.append("## 1. Outlier-Heavy Attention Stress Suite (SQNR in dB)\n")
        lines.append("```text\n" + piv.to_string() + "\n```\n")

    sm_path = os.path.join(results_dir, "ablation_softmax_bitwidths.csv")
    if os.path.exists(sm_path):
        df = pd.read_csv(sm_path)
        sub = df[(df["regime"] == "gaussian_clean") & (df["ping_pong"] == True) & (df["score_frac_bits"] > 0)]
        if not sub.empty:
            piv = sub.pivot(index="score_fmt", columns="csd_bits", values="sqnr_vs_mx_exact_sm_db").round(2)
            lines.append("## 2. Base-2 Online Softmax Bit-Width Lock-Down (Isolated SQNR dB vs Exact exp())\n")
            lines.append("```text\n" + piv.to_string() + "\n```\n")

    bench_path = os.path.join(results_dir, "benchmark_end_to_end_tasks.csv")
    if os.path.exists(bench_path):
        df = pd.read_csv(bench_path)
        piv = df.pivot(index="mode", columns="benchmark", values="top1_acc_pct").round(2)
        lines.append("## 3. End-to-End Transformer Workloads (Top-1 Accuracy %)\n")
        lines.append("```text\n" + piv.to_string() + "\n```\n")

    llm_path = os.path.join(results_dir, "benchmark_llm_layers.csv")
    if os.path.exists(llm_path):
        df = pd.read_csv(llm_path)
        lines.append("## 4. Real Pretrained LLM Layers (GPT-2 / TinyLlama)\n")
        cols = [c for c in ["benchmark", "mode", "attn_sqnr_db", "attn_cosine", "norm_sqnr_db", "ppl", "skip_rate"] if c in df.columns]
        lines.append("```text\n" + df[cols].round(4).to_string(index=False) + "\n```\n")

    out_md = os.path.join(results_dir, "summary_tables.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[Summary Tables Written] {out_md}")


def generate_all_plots(results_dir: str = "results") -> None:
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    stress_path = os.path.join(results_dir, "benchmark_outlier_stress.csv")
    if os.path.exists(stress_path):
        plot_format_comparison(pd.read_csv(stress_path), fig_dir)

    sm_path = os.path.join(results_dir, "ablation_softmax_bitwidths.csv")
    if os.path.exists(sm_path):
        plot_softmax_heatmap(pd.read_csv(sm_path), fig_dir)

    rn_path = os.path.join(results_dir, "ablation_rmsnorm_bitwidths.csv")
    rp_path = os.path.join(results_dir, "ablation_rope_bitwidths.csv")
    if os.path.exists(rn_path) and os.path.exists(rp_path):
        plot_plumbing_ablation(pd.read_csv(rn_path), pd.read_csv(rp_path), fig_dir)

    bench_path = os.path.join(results_dir, "benchmark_end_to_end_tasks.csv")
    if os.path.exists(bench_path):
        plot_workload_accuracy(pd.read_csv(bench_path), fig_dir)

    write_summary_markdown(results_dir)
    print(f"[Plots Saved] {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MX-FlashAttn Phase 1 plots & tables")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    generate_all_plots(args.results_dir)


if __name__ == "__main__":
    main()
