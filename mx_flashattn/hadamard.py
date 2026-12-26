"""Zero-DSP Fast Walsh-Hadamard Transform (FWHT-16 & FWHT-64) for MXFP4 outlier smoothing.

Pure butterfly shift-add hardware primitive (0 multipliers, 0 DSPs):
- FWHT-16: 4 stages of (a + b, a - b) butterflies, scale = 1/sqrt(16) = 2^-2 (exact >> 2).
  Matches our exact k=16 RAMB36E1 block (~250 LUTs, 2 cycles in SystemVerilog!).
- FWHT-64: 6 stages of (a + b, a - b) butterflies, scale = 1/sqrt(64) = 2^-3 (exact >> 3).
  Smears a single outlier channel evenly across the entire d=64 attention head!

Mathematical invariance for self-attention:
  - Q, K: (Q H)(K H)^T = Q (H H^T) K^T = Q K^T   (exact!)
  - V, O: Softmax(QK^T) (V H) = (Softmax(QK^T) V) H -> apply H^-1 = H to O (or fold into W_O offline!)
"""

from __future__ import annotations

import math
from typing import List

import torch


def fwht_last_dim(x: torch.Tensor, block_size: int = 16, normalize: bool = True) -> torch.Tensor:
    """Apply block-wise orthogonal Fast Walsh-Hadamard Transform along the last dimension.

    Executes the exact butterfly network matching `fwht16.sv` / `fwht64.sv`
    (pure additions/subtractions + power-of-2 bit shift; 0 multipliers!).

    Args:
        x: Input tensor of shape (..., D), where D is divisible by `block_size`.
        block_size: Power of 2 (`16` -> 4 stages, `>> 2`; `64` -> 6 stages, `>> 3`).
        normalize: Divide by sqrt(block_size) (exact power-of-2 shift for 16 and 64!).
    """
    if block_size <= 1:
        return x
    if (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")

    orig_dim = x.shape[-1]
    if orig_dim % block_size != 0:
        raise ValueError(f"Last dim {orig_dim} must be divisible by block_size {block_size}")

    stages = int(round(math.log2(block_size)))
    g = orig_dim // block_size
    h = x.to(torch.float32).reshape(*x.shape[:-1], g, block_size)

    # Exact radix-2 butterfly stages: (a, b) -> (a + b, a - b)
    stride = 1
    for _ in range(stages):
        h = h.reshape(*x.shape[:-1], g, block_size // (2 * stride), 2, stride)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape[:-1], g, block_size)
        stride *= 2

    if normalize:
        # For block_size=16 -> 1/4 = 2^-2 (exact right shift by 2!)
        # For block_size=64 -> 1/8 = 2^-3 (exact right shift by 3!)
        if stages % 2 == 0:
            h = torch.ldexp(h, torch.tensor(-(stages // 2), dtype=torch.int32, device=h.device))
        else:
            h = h * (1.0 / math.sqrt(float(block_size)))

    return h.reshape(*x.shape[:-1], orig_dim)


def rtl_fwht16_int(x_int: List[int]) -> List[int]:
    """Pure-integer scalar reference for `fwht16.sv` (4 butterfly stages, exact >> 2).

    Used to verify bit-exact equivalence between PyTorch FWHT-16 and SystemVerilog RTL.
    """
    assert len(x_int) == 16
    buf = [int(v) for v in x_int]
    stride = 1
    for _ in range(4):
        nxt = [0] * 16
        for base in range(0, 16, 2 * stride):
            for j in range(stride):
                a = buf[base + j]
                b = buf[base + stride + j]
                nxt[base + j] = a + b
                nxt[base + stride + j] = a - b
        buf = nxt
        stride *= 2
    # Exact arithmetic right shift by 2 (divide by sqrt(16) = 4)
    return [v >> 2 for v in buf]
