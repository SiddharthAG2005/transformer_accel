"""Particle / Jet Transformer benchmark (CERN LHC Trigger Workload).

Simulates realistic 5-class jet tagging (QCD, W, Z, Top, H-like kinematic clusters)
with heavy-tail power-law particle pT distributions spanning 100x dynamic range,
matching real JetClass / HLS4ML Particle Transformer FPGA trigger workloads.

Runs fast on both CPU (~10s) and Colab T4/A100 GPU (~2s).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mx_flashattn import (
    MXFlashAttnConfig,
    MXFlashTransformerBlock,
    compute_error_metrics,
    get_preset_modes,
)


def _generate_jet_dataset(
    n_samples: int = 3000,
    n_particles: int = 32,
    n_classes: int = 5,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate physics-inspired jet constituent clouds with realistic heavy-tail pT.

    Features per particle (8 dims):
      [pT_raw, log_pT, d_eta, d_phi, dR, E_rel, pz_rel, charge_like]
    Class signatures:
      0 (QCD):   1 narrow core + soft power-law spray
      1 (W-jet): 2 balanced subjets separated by dR ~ 0.35
      2 (Z-jet): 2 subjets separated by dR ~ 0.45 with harder leading pT
      3 (Top):   3-prong asymmetric subjets + extreme high-pT outlier particle
      4 (H->bb): 2 wide subjets (dR ~ 0.6) + secondary vertex/soft radiation
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((n_samples, n_particles, 8), dtype=np.float32)
    y = rng.integers(0, n_classes, size=n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = int(y[i])
        # Heavy-tail Pareto pT distribution (creates real 50x-100x dynamic range!)
        pt = (rng.pareto(a=1.6, size=n_particles) + 0.2) * 10.0

        if cls == 0:  # 1-prong QCD
            centers = [(0.0, 0.0)]
            spread = 0.22
        elif cls == 1:  # 2-prong W
            ang = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(0.15, 0.22)
            centers = [(r * np.cos(ang), r * np.sin(ang)), (-r * np.cos(ang), -r * np.sin(ang))]
            spread = 0.11
        elif cls == 2:  # 2-prong Z (harder leading)
            ang = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(0.22, 0.30)
            centers = [(r * np.cos(ang), r * np.sin(ang)), (-r * np.cos(ang), -r * np.sin(ang))]
            pt[:4] *= 2.5
            spread = 0.10
        elif cls == 3:  # 3-prong Top + extreme outlier leading particle
            base_ang = rng.uniform(0, 2 * np.pi)
            centers = [
                (0.28 * np.cos(base_ang + k * 2 * np.pi / 3), 0.28 * np.sin(base_ang + k * 2 * np.pi / 3))
                for k in range(3)
            ]
            pt[0] *= 8.0  # Trigger outlier particle
            spread = 0.12
        else:  # 2-prong wide H->bb
            ang = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(0.30, 0.42)
            centers = [(r * np.cos(ang), r * np.sin(ang)), (-r * np.cos(ang), -r * np.sin(ang))]
            spread = 0.16

        assign = rng.integers(0, len(centers), size=n_particles)
        d_eta = np.array([centers[a][0] for a in assign]) + rng.normal(0, spread, size=n_particles)
        d_phi = np.array([centers[a][1] for a in assign]) + rng.normal(0, spread, size=n_particles)
        dr = np.sqrt(d_eta**2 + d_phi**2)

        # Sort particles by descending pT (standard Jet Transformer ordering -> token 0 is leading pT!)
        order = np.argsort(-pt)
        pt, d_eta, d_phi, dr = pt[order], d_eta[order], d_phi[order], dr[order]

        pt_sum = float(pt.sum()) + 1e-6
        e_rel = pt * np.cosh(d_eta) / pt_sum
        pz_rel = pt * np.sinh(d_eta) / pt_sum
        q_like = rng.choice([-1.0, 0.0, 1.0], size=n_particles)

        x[i, :, 0] = np.clip(pt / 25.0, 0.0, 40.0)
        x[i, :, 1] = np.log(pt + 1e-3)
        x[i, :, 2] = d_eta
        x[i, :, 3] = d_phi
        x[i, :, 4] = dr
        x[i, :, 5] = e_rel
        x[i, :, 6] = pz_rel
        x[i, :, 7] = q_like

    return torch.from_numpy(x), torch.from_numpy(y)


class ParticleJetTransformer(nn.Module):
    """2-layer Particle/Jet Transformer (d_model=64, head_dim=64, PYNQ-Z2 native!)."""

    def __init__(self, in_dim: int = 8, d_model: int = 64, n_heads: int = 1, n_layers: int = 2, n_classes: int = 5):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [MXFlashTransformerBlock(d_model=d_model, n_heads=n_heads, mlp_ratio=2.0, use_rope=False) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, n_classes)

    def set_hw_config(self, cfg: Optional[MXFlashAttnConfig]) -> None:
        for blk in self.blocks:
            blk.set_hw_config(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.embed(x)
        cls = self.cls_token.expand(b, -1, -1)
        h = torch.cat([cls, h], dim=1)  # S = n_particles + 1
        for blk in self.blocks:
            h = blk(h)
        return self.head(h[:, 0])


def run_jet_transformer_benchmark(
    modes: Optional[Dict[str, MXFlashAttnConfig]] = None,
    n_train: int = 2400,
    n_test: int = 600,
    n_particles: int = 32,
    epochs: int = 12,
    device: str = "cpu",
    seed: int = 42,
) -> pd.DataFrame:
    """Train FP32 Particle/Jet Transformer and evaluate all MX-FlashAttn hardware modes."""
    if modes is None:
        modes = get_preset_modes()

    torch.manual_seed(seed)
    x_all, y_all = _generate_jet_dataset(n_train + n_test, n_particles=n_particles, seed=seed)
    train_ds = TensorDataset(x_all[:n_train], y_all[:n_train])
    test_x = x_all[n_train:].to(device)
    test_y = y_all[n_train:].to(device)

    model = ParticleJetTransformer(d_model=64, n_heads=1, n_layers=2, n_classes=5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    fp32_cfg = modes["fp32"] if "fp32" in modes else get_preset_modes()["fp32"]
    with torch.no_grad():
        model.set_hw_config(fp32_cfg)
        ref_logits = model(test_x)

    rows = []
    with torch.no_grad():
        for name, cfg in modes.items():
            model.set_hw_config(cfg)
            logits = model(test_x)
            acc = float((logits.argmax(dim=-1) == test_y).float().mean().item()) * 100.0
            m = compute_error_metrics(ref_logits, logits)
            rows.append(
                {
                    "benchmark": f"jet_transformer_S{n_particles}",
                    "mode": name,
                    "qkv_format": cfg.qkv_format,
                    "softmax_mode": cfg.softmax.mode,
                    "rmsnorm_mode": cfg.rmsnorm.mode,
                    "rope_mode": cfg.rope.mode,
                    "top1_acc_pct": acc,
                    "logit_sqnr_db": m["sqnr_db"],
                    "logit_cosine": m["cosine_sim"],
                    "logit_rel_l2": m["rel_l2_err"],
                }
            )
    return pd.DataFrame(rows)
