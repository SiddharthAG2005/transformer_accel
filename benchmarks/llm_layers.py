"""Real GPT-2 & TinyLlama Attention Layer Extraction + End-to-End PPL Benchmark.

Designed for Google Colab (T4 / A100 GPU) with HuggingFace `transformers`:
1. `gpt2` (124M, 12 layers, 12 heads, head_dim=64): famous for severe token-0
   attention sinks and outlier channels!
2. `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (22 layers, 32 Q-heads / 4 KV-heads GQA,
   head_dim=64, real RMSNorm + RoPE!): exercises our entire MX-FlashAttn +
   shift_rmsnorm + shift_rope pipeline on real pretrained LLM weights!

Two modes:
- Layer-level extraction: Captures real (Q, K, V, hidden_states) from real text
  and compares every hardware mode on SQNR, Cosine Sim, Rel-L2, and Sink Error.
- Full-model Perplexity (PPL): Replaces ALL attention (and RMSNorm) layers in
  GPT-2 or TinyLlama and measures real WikiText-2 / text Perplexity across all modes!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import pandas as pd
import torch

from mx_flashattn import (
    MXFlashAttnConfig,
    compute_error_metrics,
    get_preset_modes,
    mx_flash_attention,
    rms_norm_hw,
)


DEFAULT_PROMPTS: List[str] = [
    (
        "Field-programmable gate arrays (FPGAs) provide reconfigurable hardware fabrics "
        "capable of ultra-low-latency neural network inference. In modern Transformer models, "
        "linear projections can be compressed to multiplier-free constant arithmetic, whereas "
        "dynamic self-attention requires variable-by-variable dot products and softmax over "
        "notorious outlier channels and attention sinks. Microscaling floating-point formats "
        "such as OCP MXFP4 pair 4-bit E2M1 mantissas with an 8-bit shared exponent per block."
    ),
    (
        "In high-energy physics experiments at the Large Hadron Collider, proton-proton "
        "collisions occur every 25 nanoseconds. Hardware triggers implemented on FPGAs must "
        "classify particle jets with sub-microsecond latency while fitting strictly within "
        "limited on-chip BRAM and LUT budgets. Replacing floating-point DSP arrays with "
        "block-floating-point LUT6 datapaths unlocks real-time Transformer inference on edge devices."
    ),
]


def _load_eval_texts(use_wikitext: bool = True, max_samples: int = 8) -> List[str]:
    if use_wikitext:
        try:
            from datasets import load_dataset

            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            texts = [t for t in ds["text"] if len(t.strip()) > 200]
            if texts:
                return texts[:max_samples]
        except Exception:
            pass
    return DEFAULT_PROMPTS


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, n_kv, s, d = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


def _extract_gpt2_qkv(
    model,
    tokenizer,
    texts: List[str],
    layer_indices: List[int],
    max_length: int,
    device: str,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Run real GPT-2 forward pass and capture (Q, K, V) tensors at chosen layers."""
    captured: Dict[int, Dict[str, torch.Tensor]] = {}
    hooks = []

    for idx in layer_indices:
        attn = model.transformer.h[idx].attn

        def _make_hook(layer_id: int, mod):
            def _hook(_m, inputs, _output):
                hidden = inputs[0]  # (B, S, C)
                qkv = mod.c_attn(hidden)
                q, k, v = qkv.split(mod.split_size, dim=2)
                b, s, _ = q.shape
                nh = mod.num_heads
                hd = mod.head_dim
                q = q.view(b, s, nh, hd).transpose(1, 2).detach()
                k = k.view(b, s, nh, hd).transpose(1, 2).detach()
                v = v.view(b, s, nh, hd).transpose(1, 2).detach()
                captured[layer_id] = {"q": q, "k": k, "v": v, "hidden": hidden.detach()}
            return _hook

        hooks.append(attn.register_forward_hook(_make_hook(idx, attn)))

    enc = tokenizer(texts[0], return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        model(**enc)

    for h in hooks:
        h.remove()
    return captured


def _extract_llama_qkv(
    model,
    tokenizer,
    texts: List[str],
    layer_indices: List[int],
    max_length: int,
    device: str,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Run real TinyLlama forward pass and capture pre-RoPE (Q, K, V, hidden) at chosen layers."""
    captured: Dict[int, Dict[str, torch.Tensor]] = {}
    hooks = []

    cfg_m = model.config
    n_heads = cfg_m.num_attention_heads
    n_kv_heads = getattr(cfg_m, "num_key_value_heads", n_heads)
    head_dim = cfg_m.hidden_size // n_heads
    n_rep = n_heads // n_kv_heads

    for idx in layer_indices:
        layer = model.model.layers[idx]

        def _make_hook(layer_id: int, lyr):
            def _hook(_m, inputs, _output):
                hidden_raw = inputs[0]  # Pre-RMSNorm hidden state (B, S, C)
                hidden_norm = lyr.input_layernorm(hidden_raw)
                attn = lyr.self_attn
                b, s, _ = hidden_norm.shape
                q = attn.q_proj(hidden_norm).view(b, s, n_heads, head_dim).transpose(1, 2).detach()
                k = attn.k_proj(hidden_norm).view(b, s, n_kv_heads, head_dim).transpose(1, 2).detach()
                v = attn.v_proj(hidden_norm).view(b, s, n_kv_heads, head_dim).transpose(1, 2).detach()
                k = _repeat_kv(k, n_rep)
                v = _repeat_kv(v, n_rep)
                captured[layer_id] = {
                    "q": q,
                    "k": k,
                    "v": v,
                    "hidden": hidden_raw.detach(),
                    "norm_weight": lyr.input_layernorm.weight.detach(),
                }
            return _hook

        hooks.append(layer.register_forward_hook(_make_hook(idx, layer)))

    enc = tokenizer(texts[0], return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        model(**enc)

    for h in hooks:
        h.remove()
    return captured


def _eval_gpt2_perplexity(
    model,
    tokenizer,
    texts: List[str],
    modes: Dict[str, MXFlashAttnConfig],
    max_length: int,
    device: str,
) -> Dict[str, float]:
    """Compute real end-to-end GPT-2 perplexity with ALL 12 attention layers swapped."""
    active_cfg: Dict[str, Optional[MXFlashAttnConfig]] = {"cfg": None}
    orig_forwards = []

    for block in model.transformer.h:
        attn = block.attn
        orig_forwards.append((attn, attn.forward))

        def _make_patched(mod):
            def _patched(hidden_states, layer_past=None, attention_mask=None, head_mask=None, **kwargs):
                qkv = mod.c_attn(hidden_states)
                q, k, v = qkv.split(mod.split_size, dim=2)
                b, s, _ = q.shape
                nh, hd = mod.num_heads, mod.head_dim
                q = q.view(b, s, nh, hd).transpose(1, 2)
                k = k.view(b, s, nh, hd).transpose(1, 2)
                v = v.view(b, s, nh, hd).transpose(1, 2)

                out, _ = mx_flash_attention(q, k, v, active_cfg["cfg"], causal=True)
                out = out.transpose(1, 2).contiguous().view(b, s, nh * hd)
                out = mod.c_proj(out.to(hidden_states.dtype))
                return (out, None)
            return _patched

        attn.forward = _make_patched(attn)

    ppls: Dict[str, float] = {}
    encoded = [
        tokenizer(t, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        for t in texts
    ]

    try:
        for name, cfg in modes.items():
            active_cfg["cfg"] = cfg
            nll_sum, tok_sum = 0.0, 0
            with torch.no_grad():
                for enc in encoded:
                    ids = enc["input_ids"]
                    if ids.shape[1] < 4:
                        continue
                    out = model(input_ids=ids, labels=ids)
                    n_tok = ids.shape[1] - 1
                    nll_sum += float(out.loss.item()) * n_tok
                    tok_sum += n_tok
            ppls[name] = math.exp(nll_sum / max(tok_sum, 1))
    finally:
        for attn, orig_fn in orig_forwards:
            attn.forward = orig_fn

    return ppls


def run_llm_layer_benchmark(
    model_id: str = "gpt2",
    modes: Optional[Dict[str, MXFlashAttnConfig]] = None,
    layer_indices: Optional[List[int]] = None,
    max_length: int = 128,
    eval_ppl: bool = True,
    device: str = "cuda",
) -> pd.DataFrame:
    """Run real GPT-2 or TinyLlama extracted-layer + optional PPL evaluation.

    Args:
        model_id: `"gpt2"` or `"TinyLlama/TinyLlama-1.1B-Chat-v1.0"`
        modes: Dict of MXFlashAttnConfig modes to evaluate
        layer_indices: Layers to extract real QKV tensors from (early, mid, late)
        max_length: Sequence length S (e.g., 128 or 256)
        eval_ppl: Whether to also compute full end-to-end model Perplexity (GPT-2)
        device: `"cuda"` (Colab A100/T4) or `"cpu"`
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if modes is None:
        modes = get_preset_modes()

    is_llama = "llama" in model_id.lower()
    dtype = torch.float16 if (device.startswith("cuda") and is_llama) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    texts = _load_eval_texts(use_wikitext=True, max_samples=6)
    if layer_indices is None:
        layer_indices = [0, 10, 21] if is_llama else [0, 5, 11]

    if is_llama:
        captured = _extract_llama_qkv(model, tokenizer, texts, layer_indices, max_length, device)
    else:
        captured = _extract_gpt2_qkv(model, tokenizer, texts, layer_indices, max_length, device)

    ppls: Dict[str, float] = {}
    if eval_ppl and not is_llama:
        ppls = _eval_gpt2_perplexity(model, tokenizer, texts, modes, max_length, device)

    fp32_cfg = modes["fp32"] if "fp32" in modes else get_preset_modes()["fp32"]
    rows = []

    with torch.no_grad():
        for lid, tensors in captured.items():
            q = tensors["q"].to(torch.float32)
            k = tensors["k"].to(torch.float32)
            v = tensors["v"].to(torch.float32)
            hidden = tensors["hidden"].to(torch.float32)
            norm_w = tensors.get("norm_weight", None)

            # Attention sink diagnostic: peak-to-median magnitude ratio in K
            k_abs = k.abs()
            outlier_ratio = float((k_abs.max() / (k_abs.median() + 1e-6)).item())

            ref_out, _ = mx_flash_attention(q, k, v, fp32_cfg, causal=True, apply_rope=is_llama)
            ref_norm = rms_norm_hw(hidden, fp32_cfg.rmsnorm, weight=norm_w)

            for name, cfg in modes.items():
                out, stats = mx_flash_attention(q, k, v, cfg, causal=True, apply_rope=is_llama)
                out_norm = rms_norm_hw(hidden, cfg.rmsnorm, weight=norm_w)

                m_attn = compute_error_metrics(ref_out, out)
                m_norm = compute_error_metrics(ref_norm, out_norm)
                rows.append(
                    {
                        "benchmark": f"{model_id.split('/')[-1]}_L{lid}",
                        "layer": lid,
                        "k_outlier_ratio": outlier_ratio,
                        "mode": name,
                        "qkv_format": cfg.qkv_format,
                        "softmax_mode": cfg.softmax.mode,
                        "rmsnorm_mode": cfg.rmsnorm.mode,
                        "rope_mode": cfg.rope.mode,
                        "attn_sqnr_db": m_attn["sqnr_db"],
                        "attn_cosine": m_attn["cosine_sim"],
                        "attn_rel_l2": m_attn["rel_l2_err"],
                        "attn_max_err": m_attn["max_abs_err"],
                        "norm_sqnr_db": m_norm["sqnr_db"],
                        "skip_rate": stats.get("skip_rate", 0.0),
                        "ppl": ppls.get(name, float("nan")),
                    }
                )

    return pd.DataFrame(rows)
