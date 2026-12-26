# MX-FlashAttn + Shift-Plumbing (Pure-RTL PYNQ-Z2 Accelerator)

> **Zero-DSP, On-Chip Microscaling (MXFP4/MXINT5) Streaming FlashAttention + Shift-RMSNorm + Shift-RoPE** targeting **Xilinx PYNQ-Z2 (`XC7Z020-1CLG400C`)**.

This repository contains **Phase 1: Bit-Exact Python Golden Model, Hardware Bit-Width Lock-Down Ablation Suite, Real Outlier-Heavy Benchmarks (Colab T4/A100 GPU & CPU), and Phase-2 RTL Test-Vector Exporter**.

---

## Hardware Architecture Highlights (PYNQ-Z2 / Artix-7 Pure RTL)

1. **Exact 72-bit `RAMB36E1` Parity-Lane Reclamation (4.0× BRAM Win):**
   - OCP MXFP4 ($k=16$): $16 \times 4\text{b (E2M1)} + 8\text{b (E8M0)} = \mathbf{72\text{ bits exact}}$.
   - Maps directly to Xilinx `RAMB36E1` Simple Dual-Port (`512 × 72`): `DO[63:0]` = 16 E2M1 nibbles, `DOP[7:0]` = E8M0 shared scale. Zero bit-unpacking overhead and **4.0× BRAM reduction** vs FP16.
2. **1-LUT6-per-Bit Exact E2M1×E2M1 Dot Product (`0 DSP`):**
   - 3-bit `|a|` + 3-bit `|b|` = 6 inputs $\to$ exact 8-bit unsigned product in **8 `LUT6` primitives/lane** (`rtl_vectors/mx_lut6_inits.svh`) + `CARRY4` adder tree + shared-max barrel-shift alignment.
3. **1-Pass Streaming Base-2 Online Softmax + Shared `3*p` Value Scaling (`0 DSP`):**
   - Folds $\log_2(e) \approx 1 + 2^{-1} - 2^{-4} + 2^{-8}$ (0.089% error) and $1/\sqrt{64} = 2^{-3}$.
   - Uses **one** $2^{-\Delta}$ `LUT6` + barrel shifter per key step, **2-way associative ping-pong** (even/odd keys) to break the 1-cycle RMW critical path, and E2M1's $\{0, 1, 3\} \cdot 2^s$ identity (one shared `3*p` adder across all 64 V-lanes!).
4. **Multiplier-Free Plumbing (`0 DSP`):**
   - `shift_rmsnorm`: LUT6 squarer $\to$ CLZ priority encoder $\to$ 5-bit `{parity, mant}` `LUT6_2` `inv_sqrt` $\to$ exponent shift fused into E8M0.
   - `shift_rope`: Quarter-wave 6-bit CSD 2×2 shift-add rotator (2 cycles) or unrolled 6-stage radix-2 Micro-CORDIC (0 ROM).

---

## Repository Layout

```text
transformer_accel/
├── mx_flashattn/
│   ├── config.py          # All 15 preset comparison modes & bit-width dataclasses
│   ├── primitives.py      # E2M1 LUT6 INITs, 72b RAMB36E1 pack/unpack, CSD, CLZ LUTs
│   ├── quantize.py        # FP32, FP16, static INT4/8, MXFP4 (k=16/32), MXINT5 + Shared-Max dot
│   ├── softmax.py         # Exact exp() vs 1-pass Base-2 Online Softmax (LUT6 + CSD + Ping-Pong)
│   ├── plumbing.py        # Exact vs shift_rmsnorm (CLZ+LUT6_2) & shift_rope (CSD / Micro-CORDIC)
│   ├── attention.py       # Unified MX-FlashAttn engine & drop-in MXFlashTransformerBlock
│   ├── rtl_reference.py   # Pure-integer scalar RTL verifier & 72-bit .hex / .svh exporter
│   └── metrics.py         # SQNR (dB), Cosine Sim, Rel-L2, Max Abs Error, KL Divergence
├── benchmarks/
│   ├── outlier_stress.py  # Clean, LLM Attention-Sink, Heavy-Tail Student-t, Multi-Scale regimes
│   ├── llm_layers.py      # Real GPT-2 (layers + WikiText-2 PPL) & TinyLlama-1.1B (RMSNorm+RoPE)
│   ├── tiny_vit.py        # CIFAR-10 Tiny ViT (S=65) + pretrained timm vit_tiny_patch16_224 (S=197)
│   ├── audio_kws.py       # SpeechCommands / Audio KWS Transformer (S=64, RoPE=True)
│   └── jet_transformer.py # Particle/Jet Transformer (CERN heavy-tail pT trigger workload)
├── experiments/
│   ├── run_bitwidth_ablation.py  # Q8.4 vs Q8.6, 5b vs 6b CSD, RMSNorm, RoPE sweeps
│   ├── run_all_benchmarks.py     # Master CLI (--preset quick | full | colab_gpu)
│   └── plot_results.py           # Generates paper figures (PNG) & summary Markdown tables
├── tests/
│   └── test_bit_exact.py  # Pytest suite verifying bit-exact GPU <-> RTL equivalence
└── notebooks/
    └── MX_FlashAttn_Phase1_Colab.ipynb  # 1-click Google Colab A100 / T4 GPU notebook
```

---

## Quick Start

### 1. Local CPU Verification (~20 seconds)
```bash
pip install -r requirements.txt
pytest -v tests/test_bit_exact.py
python experiments/run_all_benchmarks.py --preset quick
```

### 2. Google Colab (T4 / A100 GPU — Full Real Pretrained Suite)
Open [`notebooks/MX_FlashAttn_Phase1_Colab.ipynb`](notebooks/MX_FlashAttn_Phase1_Colab.ipynb) in Google Colab with a **T4 or A100 GPU**, or run directly in a GPU terminal:
```bash
python experiments/run_all_benchmarks.py --preset colab_gpu --device cuda
```

### 3. Outputs Generated
- `results/*.csv` — All raw accuracy, SQNR, PPL, and bit-width ablation tables
- `results/figures/*.png` — Publication-ready comparison charts & heatmaps
- `results/summary_tables.md` — Formatted comparison tables
- `rtl_vectors/{q,k,v}_ramb36_72b.hex` — Exact 18-hex-digit (72-bit) `RAMB36E1` `$readmemh` vectors
- `rtl_vectors/mx_lut6_inits.svh` — Exact 64-bit Xilinx Artix-7 `LUT6` INIT parameters for Phase-2 SystemVerilog
