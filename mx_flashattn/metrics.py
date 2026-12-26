"""Numerical error and attention fidelity metrics for Phase 1 evaluation."""

from __future__ import annotations

from typing import Dict

import torch


def compute_error_metrics(
    ref: torch.Tensor,
    approx: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute standard FPGA quantization & attention accuracy metrics vs FP32 reference."""
    r = ref.detach().to(torch.float32)
    a = approx.detach().to(torch.float32)
    diff = a - r

    mse = float(diff.pow(2).mean().item())
    rmse = mse ** 0.5
    max_abs = float(diff.abs().max().item())

    sig_power = float(r.pow(2).mean().item())
    sqnr_db = 10.0 * float(torch.log10(torch.tensor((sig_power + eps) / (mse + eps))).item())

    rel_l2 = float(torch.linalg.vector_norm(diff).item() / (torch.linalg.vector_norm(r).item() + eps))

    r_flat = r.reshape(-1)
    a_flat = a.reshape(-1)
    cos_sim = float(
        torch.dot(r_flat, a_flat).item()
        / (torch.linalg.vector_norm(r_flat).item() * torch.linalg.vector_norm(a_flat).item() + eps)
    )

    return {
        "sqnr_db": sqnr_db,
        "cosine_sim": cos_sim,
        "rel_l2_err": rel_l2,
        "rmse": rmse,
        "max_abs_err": max_abs,
    }


def compute_attention_kl(
    probs_ref: torch.Tensor,
    probs_approx: torch.Tensor,
    eps: float = 1e-9,
) -> float:
    """Mean KL divergence D_KL(P_ref || P_approx) across all attention rows."""
    p = torch.clamp(probs_ref.detach().to(torch.float32), min=eps)
    q = torch.clamp(probs_approx.detach().to(torch.float32), min=eps)
    kl = (p * (torch.log(p) - torch.log(q))).sum(dim=-1).mean()
    return float(kl.item())
