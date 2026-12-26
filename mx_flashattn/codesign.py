"""Adaptive Mixed-Precision SW-HW Co-Design Scheduler (MXFP4-k16 + MXINT5-k16).

Models a dual-mode PYNQ-Z2 RTL core with a 1-bit AXI-Lite control flag:
  - CFG_PREC_MODE = 0 -> MXFP4 (k=16, 4.5 b/elem, exact 72b RAMB36E1)
  - CFG_PREC_MODE = 1 -> MXINT5 (k=16, 5.5 b/elem, lossless on outlier layers!)

The SW profiler measures per-layer K-tensor outlier ratios (or sensitivity),
keeps the majority of layers (e.g., 75%) in MXFP4-k16, and promotes only the
top `mxint5_fraction` hottest outlier layers to MXINT5-k16.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from .attention import mx_flash_attention
from .config import MXFlashAttnConfig


def select_mixed_precision_schedule(
    layer_outlier_ratios: Dict[int, float],
    mxint5_fraction: float,
    base_cfg: MXFlashAttnConfig,
    high_prec_cfg: MXFlashAttnConfig,
) -> Tuple[Dict[int, MXFlashAttnConfig], List[int], float]:
    """Assign top `mxint5_fraction` outlier layers to `high_prec_cfg` (MXINT5) and rest to `base_cfg` (MXFP4).

    Returns:
        (layer_cfg_map, promoted_layer_ids, avg_bits_per_elem)
    """
    n_layers = len(layer_outlier_ratios)
    n_high = int(round(n_layers * mxint5_fraction))
    ranked = sorted(layer_outlier_ratios.items(), key=lambda kv: kv[1], reverse=True)
    promoted = sorted([lid for lid, _ in ranked[:n_high]])
    promoted_set = set(promoted)

    schedule = {
        lid: (high_prec_cfg if lid in promoted_set else base_cfg)
        for lid in sorted(layer_outlier_ratios.keys())
    }
    # MXFP4 k=16 = (16*4 + 8)/16 = 4.5 bits/elem; MXINT5 k=16 = (16*5 + 8)/16 = 5.5 bits/elem
    avg_bits = (n_high * 5.5 + (n_layers - n_high) * 4.5) / max(n_layers, 1)
    return schedule, promoted, avg_bits


def profile_gpt2_layer_outliers(
    model,
    tokenizer,
    texts: List[str],
    max_length: int = 128,
    device: str = "cuda",
) -> Dict[int, float]:
    """Measure real K-tensor peak-to-median outlier ratio for every GPT-2 layer."""
    ratios: Dict[int, float] = {}
    hooks = []

    for idx, block in enumerate(model.transformer.h):
        attn = block.attn

        def _make_hook(layer_id: int, mod):
            def _hook(_m, inputs, _out):
                hidden = inputs[0]
                qkv = mod.c_attn(hidden)
                _, k, _ = qkv.split(mod.split_size, dim=2)
                k_abs = k.detach().to(torch.float32).abs()
                ratios[layer_id] = float((k_abs.max() / (k_abs.median() + 1e-6)).item())
            return _hook

        hooks.append(attn.register_forward_hook(_make_hook(idx, attn)))

    enc = tokenizer(texts[0], return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.no_grad():
        model(**enc)
    for h in hooks:
        h.remove()
    return ratios


def eval_gpt2_per_layer_schedule_ppl(
    model,
    tokenizer,
    texts: List[str],
    layer_schedule: Dict[int, MXFlashAttnConfig],
    max_length: int = 128,
    device: str = "cuda",
) -> float:
    """Evaluate end-to-end GPT-2 perplexity with a per-layer `MXFlashAttnConfig` schedule."""
    orig_forwards = []
    for idx, block in enumerate(model.transformer.h):
        attn = block.attn
        orig_forwards.append((attn, attn.forward))
        cfg = layer_schedule[idx]

        def _make_patched(mod, layer_cfg: MXFlashAttnConfig):
            def _patched(hidden_states, layer_past=None, attention_mask=None, head_mask=None, **kwargs):
                qkv = mod.c_attn(hidden_states)
                q, k, v = qkv.split(mod.split_size, dim=2)
                b, s, _ = q.shape
                nh, hd = mod.num_heads, mod.head_dim
                q = q.view(b, s, nh, hd).transpose(1, 2)
                k = k.view(b, s, nh, hd).transpose(1, 2)
                v = v.view(b, s, nh, hd).transpose(1, 2)
                out, _ = mx_flash_attention(q, k, v, layer_cfg, causal=True)
                out = out.transpose(1, 2).contiguous().view(b, s, nh * hd)
                out = mod.c_proj(out.to(hidden_states.dtype))
                return (out, None)
            return _patched

        attn.forward = _make_patched(attn, cfg)

    encoded = [
        tokenizer(t, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        for t in texts
    ]
    nll_sum, tok_sum = 0.0, 0
    try:
        with torch.no_grad():
            for enc in encoded:
                ids = enc["input_ids"]
                if ids.shape[1] < 4:
                    continue
                out = model(input_ids=ids, labels=ids)
                n_tok = ids.shape[1] - 1
                nll_sum += float(out.loss.item()) * n_tok
                tok_sum += n_tok
    finally:
        for attn, orig_fn in orig_forwards:
            attn.forward = orig_fn

    return math.exp(nll_sum / max(tok_sum, 1))
