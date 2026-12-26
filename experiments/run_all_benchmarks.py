"""Master CLI runner for all Phase 1 MX-FlashAttn benchmarks & ablations.

Usage:
  # Fast local CPU validation (~20s):
  python experiments/run_all_benchmarks.py --preset quick

  # Full Google Colab T4 / A100 GPU paper suite (GPT-2 + TinyLlama + CIFAR-10 ViT + timm ViT-Tiny + SpeechCommands + Jet):
  python experiments/run_all_benchmarks.py --preset colab_gpu --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import torch

from benchmarks import (
    run_audio_kws_benchmark,
    run_jet_transformer_benchmark,
    run_llm_layer_benchmark,
    run_outlier_stress_suite,
    run_tiny_vit_benchmark,
)
from experiments.plot_results import generate_all_plots
from experiments.run_bitwidth_ablation import (
    run_rmsnorm_bitwidth_sweep,
    run_rope_bitwidth_sweep,
    run_softmax_bitwidth_sweep,
)
from mx_flashattn import export_rtl_phase2_vectors, get_preset_modes


def main() -> None:
    parser = argparse.ArgumentParser(description="MX-FlashAttn Phase 1 Master Benchmark Suite")
    parser.add_argument("--preset", default="quick", choices=["quick", "full", "colab_gpu"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--skip-tinyllama", action="store_true", help="Skip 1.1B TinyLlama download on smaller GPUs")
    parser.add_argument("--skip-speechcommands", action="store_true", help="Skip ~2GB SpeechCommands download")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    )
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"=== MX-FlashAttn Phase 1 Suite | preset={args.preset} | device={device} ===")

    modes = get_preset_modes()

    # 1. Bit-Width Ablation Sweeps (Q8.4 vs Q8.6, 5b vs 6b CSD, RMSNorm, RoPE)
    print("\n[1/5] Running Bit-Width Lock-Down Ablations...")
    df_sm = run_softmax_bitwidth_sweep(device=device, seq_len=128 if device == "cuda" else 64)
    df_sm.to_csv(os.path.join(args.out_dir, "ablation_softmax_bitwidths.csv"), index=False)

    df_rn = run_rmsnorm_bitwidth_sweep(device=device)
    df_rn.to_csv(os.path.join(args.out_dir, "ablation_rmsnorm_bitwidths.csv"), index=False)

    df_rp = run_rope_bitwidth_sweep(device=device)
    df_rp.to_csv(os.path.join(args.out_dir, "ablation_rope_bitwidths.csv"), index=False)

    # 2. Outlier-Heavy Attention Stress Suite (all 15 preset modes!)
    print("\n[2/5] Running Outlier-Heavy Attention Stress Suite (all modes)...")
    df_stress = run_outlier_stress_suite(
        modes=modes,
        seq_len=128 if device == "cuda" else 64,
        head_dim=64,
        device=device,
    )
    df_stress.to_csv(os.path.join(args.out_dir, "benchmark_outlier_stress.csv"), index=False)
    print(df_stress.pivot(index="mode", columns="benchmark", values="attn_sqnr_db").round(2).to_string())

    # 3. End-to-End Edge / Scientific Transformer Workloads
    print("\n[3/5] Running End-to-End Transformer Workloads (Jet, Tiny-ViT, Audio KWS)...")
    task_dfs = []

    print("  -> Particle / Jet Transformer (heavy-tail pT)...")
    df_jet = run_jet_transformer_benchmark(
        modes=modes,
        n_train=2400 if args.preset != "quick" else 1600,
        n_test=600 if args.preset != "quick" else 400,
        epochs=15 if args.preset != "quick" else 8,
        device=device,
    )
    task_dfs.append(df_jet)

    print("  -> Tiny ViT (CIFAR-10 / 32x32 patch=4 -> S=65)...")
    df_vit = run_tiny_vit_benchmark(
        modes=modes,
        use_pretrained_timm=False,
        epochs=15 if args.preset == "colab_gpu" else 6,
        max_train_samples=20000 if args.preset == "colab_gpu" else 1200,
        max_test_samples=2000 if args.preset == "colab_gpu" else 300,
        device=device,
    )
    task_dfs.append(df_vit)

    if args.preset == "colab_gpu":
        try:
            print("  -> Pretrained timm vit_tiny_patch16_224 (real ImageNet weights, S=197)...")
            df_timm = run_tiny_vit_benchmark(modes=modes, use_pretrained_timm=True, device=device)
            task_dfs.append(df_timm)
        except Exception as e:
            print(f"  [Skipped timm ViT-Tiny]: {e}")

    print("  -> Keyword Spotting / Audio Transformer (RoPE=True, S=64)...")
    df_kws = run_audio_kws_benchmark(
        modes=modes,
        use_real_speechcommands=(args.preset == "colab_gpu" and not args.skip_speechcommands),
        epochs=12 if args.preset == "colab_gpu" else 6,
        device=device,
    )
    task_dfs.append(df_kws)

    df_tasks = pd.concat(task_dfs, ignore_index=True)
    df_tasks.to_csv(os.path.join(args.out_dir, "benchmark_end_to_end_tasks.csv"), index=False)
    print("\n=== End-to-End Task Top-1 Accuracy (%) ===")
    print(df_tasks.pivot(index="mode", columns="benchmark", values="top1_acc_pct").round(2).to_string())

    # 4. Real Pretrained LLM Layers (GPT-2 & TinyLlama — Colab GPU / Full preset)
    if args.preset in ("full", "colab_gpu"):
        print("\n[4/5] Running Real Pretrained LLM Benchmarks (GPT-2 & TinyLlama)...")
        llm_dfs = []
        try:
            print("  -> GPT-2 (124M, head_dim=64, real attention sinks + WikiText-2 PPL)...")
            df_gpt2 = run_llm_layer_benchmark(
                model_id="gpt2",
                modes=modes,
                layer_indices=[0, 5, 11],
                max_length=128,
                eval_ppl=True,
                device=device,
            )
            llm_dfs.append(df_gpt2)
        except Exception as e:
            print(f"  [Skipped GPT-2]: {e}")

        if not args.skip_tinyllama:
            try:
                print("  -> TinyLlama-1.1B (head_dim=64, real RMSNorm + RoPE + GQA)...")
                df_llama = run_llm_layer_benchmark(
                    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    modes=modes,
                    layer_indices=[0, 10, 21],
                    max_length=128,
                    eval_ppl=False,
                    device=device,
                )
                llm_dfs.append(df_llama)
            except Exception as e:
                print(f"  [Skipped TinyLlama]: {e}")

        if llm_dfs:
            df_llm = pd.concat(llm_dfs, ignore_index=True)
            df_llm.to_csv(os.path.join(args.out_dir, "benchmark_llm_layers.csv"), index=False)
            print(df_llm.groupby("mode")[["attn_sqnr_db", "attn_cosine", "ppl"]].mean().round(3).to_string())
    else:
        print("\n[4/5] Skipping HuggingFace GPT-2/TinyLlama in `--preset quick` (use `--preset colab_gpu` on Colab).")

    # 5. Export Phase-2 RTL Vectors & Generate Publication Plots/Tables
    print("\n[5/5] Exporting 72-bit RAMB36E1 RTL vectors & generating figures/tables...")
    export_rtl_phase2_vectors("rtl_vectors", seq_len=64, head_dim=64)
    generate_all_plots(args.out_dir)

    print(f"\n=== Completed in {time.time() - t0:.1f}s | Results in `{args.out_dir}/` ===")


if __name__ == "__main__":
    main()
