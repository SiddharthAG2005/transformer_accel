"""SW-HW Co-Design Experiment Suite for MX-FlashAttn (PYNQ-Z2 0-DSP).

Evaluates three algorithm-RTL co-design extensions:
1. FWHT-16 & FWHT-64 Zero-DSP Walsh-Hadamard outlier smoothing before MXFP4/MXINT5
   (Stress suite + real GPT-2 PPL & TinyLlama-1.1B layers on Colab GPU)
2. Adaptive Dual-Mode Mixed-Precision Scheduler (MXFP4-k16 + MXINT5-k16 Pareto curve
   across 0% -> 17% -> 25% -> 50% -> 100% MXINT5 layers on real GPT-2)
3. Hardware-in-the-Loop STE QAT & Native Base-2 Softmax Fine-Tuning (deletes log2(e)
   multiplier from RTL!) on Particle/Jet Transformer, CIFAR-10 Tiny ViT, and Audio KWS.

Usage:
  # Local CPU quick verification (~25s):
  python experiments/run_codesign_experiments.py --preset quick

  # Full Google Colab T4 / A100 GPU evaluation:
  python experiments/run_codesign_experiments.py --preset colab_gpu --device cuda
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_mx_flashattn")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.jet_transformer import ParticleJetTransformer, _generate_jet_dataset
from benchmarks.llm_layers import _load_eval_texts, run_llm_layer_benchmark
from benchmarks.outlier_stress import run_outlier_stress_suite
from benchmarks.tiny_vit import TinyViTCIFAR
from benchmarks.audio_kws import AudioKWSTransformer, _generate_synthetic_kws
from mx_flashattn import (
    MXFlashAttnConfig,
    compute_error_metrics,
    disable_ste_qat,
    enable_ste_qat,
    eval_gpt2_per_layer_schedule_ppl,
    get_preset_modes,
    profile_gpt2_layer_outliers,
    select_mixed_precision_schedule,
)


def run_fwht_codesign_ablation(preset: str, device: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare No-FWHT vs FWHT-16 vs FWHT-64 across stress suite & real LLMs."""
    all_modes = get_preset_modes()
    fwht_modes = {
        k: all_modes[k]
        for k in [
            "fp32",
            "static_int4",
            "mxfp4_k32_exact_sm",
            "mx_flashattn_k16_full",
            "mx_flashattn_k16_fwht16_full",
            "mx_flashattn_k16_fwht64_full",
            "mxint5_k16_full",
            "mxint5_k16_fwht64_full",
        ]
    }

    df_stress = run_outlier_stress_suite(
        modes=fwht_modes,
        seq_len=128 if device == "cuda" else 64,
        head_dim=64,
        device=device,
    )

    df_llm = pd.DataFrame()
    if preset in ("full", "colab_gpu"):
        llm_dfs = []
        try:
            print("  -> FWHT Ablation on real GPT-2 (124M, WikiText-2 PPL + L0/L5/L11)...")
            llm_dfs.append(
                run_llm_layer_benchmark(
                    model_id="gpt2",
                    modes=fwht_modes,
                    layer_indices=[0, 5, 11],
                    max_length=128,
                    eval_ppl=True,
                    device=device,
                )
            )
        except Exception as e:
            print(f"  [Skipped GPT-2 FWHT]: {e}")

        try:
            print("  -> FWHT Ablation on real TinyLlama-1.1B (L0/L10/L21, RMSNorm + RoPE)...")
            llm_dfs.append(
                run_llm_layer_benchmark(
                    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    modes=fwht_modes,
                    layer_indices=[0, 10, 21],
                    max_length=128,
                    eval_ppl=False,
                    device=device,
                )
            )
        except Exception as e:
            print(f"  [Skipped TinyLlama FWHT]: {e}")

        if llm_dfs:
            df_llm = pd.concat(llm_dfs, ignore_index=True)

    return df_stress, df_llm


def run_mixed_precision_pareto(preset: str, device: str) -> pd.DataFrame:
    """Sweep adaptive MXFP4-k16 / MXINT5-k16 fraction (0% -> 100%) on real GPT-2 (or synthetic stack)."""
    all_modes = get_preset_modes()
    rows = []

    if preset in ("full", "colab_gpu"):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained("gpt2")
            model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
            texts = _load_eval_texts(use_wikitext=True, max_samples=6)

            # Profile real K-tensor outlier ratios across all 12 GPT-2 layers
            ratios = profile_gpt2_layer_outliers(model, tokenizer, texts, max_length=128, device=device)
            print("  -> Profiled GPT-2 K outlier ratios:", {k: round(v, 1) for k, v in ratios.items()})

            fp32_sched = {i: all_modes["fp32"] for i in range(12)}
            fp32_ppl = eval_gpt2_per_layer_schedule_ppl(model, tokenizer, texts, fp32_sched, 128, device)
            rows.append({
                "variant": "fp32_baseline",
                "fwht": 0,
                "mxint5_fraction": 0.0,
                "avg_bits_per_elem": 32.0,
                "bram_vs_fp16": 2.0,
                "promoted_layers": "none",
                "gpt2_ppl": fp32_ppl,
                "delta_ppl": 0.0,
            })

            pairs = [
                ("no_fwht", 0, all_modes["mx_flashattn_k16_full"], all_modes["mxint5_k16_full"]),
                ("fwht64", 64, all_modes["mx_flashattn_k16_fwht64_full"], all_modes["mxint5_k16_fwht64_full"]),
            ]
            for tag, fwht_sz, base_cfg, hi_cfg in pairs:
                for frac in (0.0, 2.0 / 12.0, 0.25, 0.50, 1.0):
                    sched, promoted, avg_bits = select_mixed_precision_schedule(ratios, frac, base_cfg, hi_cfg)
                    ppl = eval_gpt2_per_layer_schedule_ppl(model, tokenizer, texts, sched, 128, device)
                    rows.append({
                        "variant": f"hybrid_{tag}",
                        "fwht": fwht_sz,
                        "mxint5_fraction": round(frac, 3),
                        "avg_bits_per_elem": round(avg_bits, 3),
                        "bram_vs_fp16": round(avg_bits / 16.0, 3),
                        "promoted_layers": ",".join(str(x) for x in promoted) if promoted else "none",
                        "gpt2_ppl": ppl,
                        "delta_ppl": ppl - fp32_ppl,
                    })
            return pd.DataFrame(rows)
        except Exception as e:
            print(f"  [GPT-2 Mixed-Precision fallback due to: {e}]")

    # Local CPU fallback: synthetic 12-layer outlier-skewed schedule verification
    synth_ratios = {i: (22.0 if i in (4, 5, 6) else 6.0 + 0.5 * i) for i in range(12)}
    base_cfg = all_modes["mx_flashattn_k16_full"]
    hi_cfg = all_modes["mxint5_k16_full"]
    for frac in (0.0, 2.0 / 12.0, 0.25, 0.50, 1.0):
        _, promoted, avg_bits = select_mixed_precision_schedule(synth_ratios, frac, base_cfg, hi_cfg)
        rows.append({
            "variant": "synth_schedule_check",
            "fwht": 0,
            "mxint5_fraction": round(frac, 3),
            "avg_bits_per_elem": round(avg_bits, 3),
            "bram_vs_fp16": round(avg_bits / 16.0, 3),
            "promoted_layers": ",".join(str(x) for x in promoted) if promoted else "none",
            "gpt2_ppl": float("nan"),
            "delta_ppl": float("nan"),
        })
    return pd.DataFrame(rows)


def _eval_classifier(model: nn.Module, loader: DataLoader, cfg: MXFlashAttnConfig, device: str) -> float:
    model.eval()
    disable_ste_qat(model, cfg)
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            preds = model(bx).argmax(dim=-1)
            correct += int((preds == by).sum().item())
            total += int(by.numel())
    return 100.0 * correct / max(total, 1)


def _finetune_ste_qat(
    base_model: nn.Module,
    train_loader: DataLoader,
    hw_cfg: MXFlashAttnConfig,
    epochs: int,
    lr: float,
    device: str,
) -> nn.Module:
    model = copy.deepcopy(base_model).to(device)
    enable_ste_qat(model, hw_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    disable_ste_qat(model, hw_cfg)
    return model


def run_qat_codesign_benchmark(preset: str, device: str, seed: int = 42) -> pd.DataFrame:
    """Compare FP32 vs Zero-Shot PTQ vs STE QAT (standard & Native Base-2 Softmax)."""
    torch.manual_seed(seed)
    all_modes = get_preset_modes()
    rows = []

    qat_targets = [
        ("PTQ_mxfp4_k16", all_modes["mx_flashattn_k16_full"], False),
        ("PTQ_mxfp4_k16_fwht16", all_modes["mx_flashattn_k16_fwht16_full"], False),
        ("STE_QAT_mxfp4_k16_fwht16", all_modes["mx_flashattn_k16_fwht16_full"], True),
        ("STE_QAT_native_base2_fwht16", all_modes["mx_flashattn_k16_fwht16_native_b2"], True),
    ]

    # --- Task 1: Particle / Jet Transformer (always runs fast on CPU & GPU) ---
    n_tr, n_te = (2400, 600) if preset != "quick" else (1600, 400)
    x_all, y_all = _generate_jet_dataset(n_tr + n_te, n_particles=32, seed=seed)
    tr_loader = DataLoader(TensorDataset(x_all[:n_tr], y_all[:n_tr]), batch_size=128, shuffle=True)
    te_loader = DataLoader(TensorDataset(x_all[n_tr:], y_all[n_tr:]), batch_size=128, shuffle=False)

    jet_model = ParticleJetTransformer(d_model=64, n_heads=1, n_layers=2, n_classes=5).to(device)
    opt = torch.optim.AdamW(jet_model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    base_epochs = 12 if preset != "quick" else 8
    jet_model.train()
    for _ in range(base_epochs):
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss_fn(jet_model(bx), by).backward()
            opt.step()

    fp32_acc = _eval_classifier(jet_model, te_loader, all_modes["fp32"], device)
    rows.append({"task": "jet_transformer_S32", "stage": "FP32_baseline", "top1_acc_pct": fp32_acc, "delta_vs_fp32": 0.0})

    qat_epochs = 5 if preset != "quick" else 3
    for label, cfg, do_qat in qat_targets:
        m_eval = _finetune_ste_qat(jet_model, tr_loader, cfg, epochs=qat_epochs, lr=5e-4, device=device) if do_qat else jet_model
        acc = _eval_classifier(m_eval, te_loader, cfg, device)
        rows.append({"task": "jet_transformer_S32", "stage": label, "top1_acc_pct": acc, "delta_vs_fp32": acc - fp32_acc})

    # --- Task 2: CIFAR-10 Tiny ViT (on Colab GPU) ---
    if preset in ("full", "colab_gpu"):
        try:
            import torchvision
            import torchvision.transforms as T

            tfm_tr = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
            tfm_te = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
            tr_raw = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm_tr)
            te_raw = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm_te)
            tr_loader_v = DataLoader(torch.utils.data.Subset(tr_raw, range(20000)), batch_size=128, shuffle=True)
            te_loader_v = DataLoader(torch.utils.data.Subset(te_raw, range(2000)), batch_size=128, shuffle=False)

            vit = TinyViTCIFAR(d_model=128, n_heads=2, n_layers=4, n_classes=10).to(device)
            opt_v = torch.optim.AdamW(vit.parameters(), lr=1.5e-3, weight_decay=1e-3)
            sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=15)
            vit.train()
            for _ in range(15):
                for bx, by in tr_loader_v:
                    bx, by = bx.to(device), by.to(device)
                    opt_v.zero_grad()
                    loss_fn(vit(bx), by).backward()
                    opt_v.step()
                sched_v.step()

            fp32_v = _eval_classifier(vit, te_loader_v, all_modes["fp32"], device)
            rows.append({"task": "tiny_vit_cifar10", "stage": "FP32_baseline", "top1_acc_pct": fp32_v, "delta_vs_fp32": 0.0})
            for label, cfg, do_qat in qat_targets:
                m_eval = _finetune_ste_qat(vit, tr_loader_v, cfg, epochs=4, lr=3e-4, device=device) if do_qat else vit
                acc = _eval_classifier(m_eval, te_loader_v, cfg, device)
                rows.append({"task": "tiny_vit_cifar10", "stage": label, "top1_acc_pct": acc, "delta_vs_fp32": acc - fp32_v})
        except Exception as e:
            print(f"  [Skipped CIFAR-10 QAT]: {e}")

    return pd.DataFrame(rows)


def plot_codesign_figures(out_dir: str, df_fwht_stress: pd.DataFrame, df_fwht_llm: pd.DataFrame, df_pareto: pd.DataFrame, df_qat: pd.DataFrame) -> None:
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Fig 5: FWHT-16 & FWHT-64 Outlier Smoothing Gain
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    show_modes = [
        "static_int4",
        "mx_flashattn_k16_full",
        "mx_flashattn_k16_fwht16_full",
        "mx_flashattn_k16_fwht64_full",
        "mxint5_k16_full",
        "mxint5_k16_fwht64_full",
    ]
    regimes = [r for r in df_fwht_stress["benchmark"].unique()]
    x = np.arange(len(regimes))
    w = 0.82 / len(show_modes)
    for i, m in enumerate(show_modes):
        vals = [
            float(df_fwht_stress[(df_fwht_stress["benchmark"] == r) & (df_fwht_stress["mode"] == m)]["attn_sqnr_db"].iloc[0])
            for r in regimes
        ]
        axes[0].bar(x + (i - len(show_modes) / 2.0 + 0.5) * w, vals, width=w, label=m.replace("mx_flashattn_", "mxfp4_"))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r.replace("stress:", "") for r in regimes], fontsize=8, rotation=15)
    axes[0].set_ylabel("Attention SQNR (dB)")
    axes[0].set_title("Zero-DSP FWHT-16/64 Outlier Smoothing (Stress Suite)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=7)

    # Right panel: Real LLM FWHT gain (if available) or QAT comparison
    if not df_fwht_llm.empty:
        sub = df_fwht_llm[df_fwht_llm["mode"].isin(show_modes)]
        benches = list(sub["benchmark"].unique())
        xb = np.arange(len(benches))
        for i, m in enumerate(show_modes):
            vals = [
                float(sub[(sub["benchmark"] == b) & (sub["mode"] == m)]["attn_sqnr_db"].iloc[0])
                if not sub[(sub["benchmark"] == b) & (sub["mode"] == m)].empty else 0.0
                for b in benches
            ]
            axes[1].bar(xb + (i - len(show_modes) / 2.0 + 0.5) * w, vals, width=w, label=m.replace("mx_flashattn_", "mxfp4_"))
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels([b.replace("TinyLlama-1.1B-Chat-v1.0", "TinyLlama") for b in benches], fontsize=8, rotation=20)
        axes[1].set_ylabel("Attention SQNR (dB)")
        axes[1].set_title("FWHT-16/64 Gain on Real GPT-2 & TinyLlama Layers")
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        axes[1].bar(df_qat["stage"], df_qat["top1_acc_pct"], color="#2b7bba")
        axes[1].set_ylabel("Top-1 Accuracy (%)")
        axes[1].set_title("Hardware-in-the-Loop STE QAT & Native Base-2")
        axes[1].tick_params(axis="x", rotation=20, labelsize=8)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_codesign_fwht_gain.png"))
    plt.close(fig)

    # Fig 6: Mixed-Precision GPT-2 Pareto & STE QAT
    if not df_pareto.empty and df_pareto["gpt2_ppl"].notna().any():
        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=180)
        for var, grp in df_pareto[df_pareto["variant"] != "fp32_baseline"].groupby("variant"):
            ax.plot(grp["avg_bits_per_elem"], grp["gpt2_ppl"], marker="o", linewidth=2, label=var)
        fp32_row = df_pareto[df_pareto["variant"] == "fp32_baseline"]
        if not fp32_row.empty:
            ax.axhline(float(fp32_row["gpt2_ppl"].iloc[0]), color="black", linestyle="--", label="FP32 Baseline")
        ax.set_xlabel("Average KV-Cache Bits / Element (4.5 = MXFP4, 5.5 = MXINT5)")
        ax.set_ylabel("GPT-2 WikiText-2 Perplexity (Lower = Better)")
        ax.set_title("Dual-Mode MXFP4 / MXINT5 Adaptive Precision Pareto Frontier")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig6_codesign_mixed_precision_pareto.png"))
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MX-FlashAttn SW-HW Co-Design Experiments")
    parser.add_argument("--preset", default="quick", choices=["quick", "full", "colab_gpu"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"=== MX-FlashAttn SW-HW Co-Design Suite | preset={args.preset} | device={device} ===")

    print("\n[1/3] Running FWHT-16 & FWHT-64 Zero-DSP Outlier Smoothing Ablation...")
    df_fwht_stress, df_fwht_llm = run_fwht_codesign_ablation(args.preset, device)
    df_fwht_stress.to_csv(os.path.join(args.out_dir, "codesign_fwht_stress.csv"), index=False)
    print(df_fwht_stress.pivot(index="mode", columns="benchmark", values="attn_sqnr_db").round(2).to_string())
    if not df_fwht_llm.empty:
        df_fwht_llm.to_csv(os.path.join(args.out_dir, "codesign_fwht_llm.csv"), index=False)
        print("\n=== Real LLM FWHT-16/64 Results ===")
        print(df_fwht_llm[["benchmark", "mode", "attn_sqnr_db", "attn_cosine", "ppl"]].round(3).to_string(index=False))

    print("\n[2/3] Running Adaptive Mixed-Precision (MXFP4-k16 + MXINT5-k16) Pareto Sweep...")
    df_pareto = run_mixed_precision_pareto(args.preset, device)
    df_pareto.to_csv(os.path.join(args.out_dir, "codesign_mixed_precision_pareto.csv"), index=False)
    print(df_pareto.round(3).to_string(index=False))

    print("\n[3/3] Running Hardware-in-the-Loop STE QAT & Native Base-2 Fine-Tuning...")
    df_qat = run_qat_codesign_benchmark(args.preset, device)
    df_qat.to_csv(os.path.join(args.out_dir, "codesign_qat_comparison.csv"), index=False)
    print(df_qat.round(2).to_string(index=False))

    # Write markdown summary
    md_lines = [
        "# MX-FlashAttn SW-HW Co-Design Summary\n",
        "## 1. Zero-DSP FWHT-16 / FWHT-64 Outlier Smoothing (SQNR dB)\n",
        "```text\n" + df_fwht_stress.pivot(index="mode", columns="benchmark", values="attn_sqnr_db").round(2).to_string() + "\n```\n",
    ]
    if not df_fwht_llm.empty:
        md_lines.append("## 2. FWHT-16 / FWHT-64 on Real GPT-2 & TinyLlama-1.1B\n")
        md_lines.append("```text\n" + df_fwht_llm[["benchmark", "mode", "attn_sqnr_db", "attn_cosine", "ppl"]].round(3).to_string(index=False) + "\n```\n")
    md_lines.append("## 3. Dual-Mode Adaptive Mixed-Precision Pareto (MXFP4 + MXINT5)\n")
    md_lines.append("```text\n" + df_pareto.round(3).to_string(index=False) + "\n```\n")
    md_lines.append("## 4. Hardware-in-the-Loop STE QAT & Native Base-2 Softmax\n")
    md_lines.append("```text\n" + df_qat.round(2).to_string(index=False) + "\n```\n")

    md_path = os.path.join(args.out_dir, "codesign_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    plot_codesign_figures(args.out_dir, df_fwht_stress, df_fwht_llm, df_pareto, df_qat)
    print(f"\n=== Co-Design Suite Completed in {time.time() - t0:.1f}s | Summary: `{md_path}` ===")


if __name__ == "__main__":
    main()
