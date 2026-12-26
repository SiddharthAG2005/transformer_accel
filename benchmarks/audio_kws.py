"""Keyword Spotting (KWS) / Audio Transformer benchmark (with RoPE + RMSNorm).

Architecture: 2-layer Audio Transformer with d_model=128, n_heads=2, head_dim=64,
S=64 spectrogram frames, and Rotary Position Embeddings (RoPE) — exercising
EVERY module in our PYNQ-Z2 RTL pipeline (`shift_rmsnorm` + `shift_rope` +
`mx_quantize` + `mx_dot` + `mx_online_softmax` + `mx_pv_accum`).

Uses real SpeechCommands (`torchaudio`) on Colab GPU when available, with a
deterministic multi-class formant-spectrogram fallback when offline.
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


class AudioKWSTransformer(nn.Module):
    """PYNQ-Z2-native Keyword Spotting Transformer (S=64 frames, head_dim=64, RoPE=True)."""

    def __init__(
        self,
        n_mels: int = 40,
        d_model: int = 128,
        n_heads: int = 2,
        n_layers: int = 2,
        n_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_mels, d_model)
        self.blocks = nn.ModuleList(
            [
                MXFlashTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=2.0,
                    use_rope=True,
                    causal=False,
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(d_model, n_classes)

    def set_hw_config(self, cfg: Optional[MXFlashAttnConfig]) -> None:
        for blk in self.blocks:
            blk.set_hw_config(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S=64, n_mels=40)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.mean(dim=1))


def _load_speechcommands_subset(
    max_train: int = 4000,
    max_test: int = 800,
    n_mels: int = 40,
    n_frames: int = 64,
) -> Tuple[TensorDataset, TensorDataset, int]:
    """Load 10-class Google SpeechCommands v2 mel-spectrograms via torchaudio."""
    import torchaudio

    target_labels = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
    label_to_idx = {lbl: i for i, lbl in enumerate(target_labels)}
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=512, hop_length=256, n_mels=n_mels
    )

    def _extract(subset: str, limit: int):
        ds = torchaudio.datasets.SPEECHCOMMANDS("./data", download=True, subset=subset)
        xs, ys = [], []
        for wav, sr, label, *_ in ds:
            if label not in label_to_idx:
                continue
            if wav.shape[-1] < 16000:
                wav = torch.nn.functional.pad(wav, (0, 16000 - wav.shape[-1]))
            else:
                wav = wav[:, :16000]
            mel = torch.log(mel_tf(wav).squeeze(0).transpose(0, 1) + 1e-6)  # (T, n_mels)
            if mel.shape[0] < n_frames:
                mel = torch.nn.functional.pad(mel, (0, 0, 0, n_frames - mel.shape[0]))
            else:
                mel = mel[:n_frames]
            mel = (mel - mel.mean()) / (mel.std() + 1e-5)
            xs.append(mel)
            ys.append(label_to_idx[label])
            if len(xs) >= limit:
                break
        return TensorDataset(torch.stack(xs), torch.tensor(ys, dtype=torch.long))

    return _extract("training", max_train), _extract("testing", max_test), len(target_labels)


def _generate_synthetic_kws(
    n_train: int = 1600,
    n_test: int = 400,
    n_frames: int = 64,
    n_mels: int = 40,
    n_classes: int = 10,
    seed: int = 42,
) -> Tuple[TensorDataset, TensorDataset, int]:
    """Synthetic multi-formant log-Mel spectrograms with realistic plosive energy spikes."""
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    x = rng.normal(0.0, 0.6, size=(n_tot, n_frames, n_mels)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n_tot, dtype=np.int64)

    t = np.linspace(0.0, 1.0, n_frames)
    f = np.arange(n_mels)
    for i in range(n_tot):
        c = int(y[i])
        # Distinct dual-formant trajectories per keyword class
        f1 = 5 + (c * 3) % 24 + 4.0 * np.sin(2 * np.pi * (t + 0.1 * c))
        f2 = 18 + (c * 5) % 18 - 3.0 * t
        t_start = rng.integers(6, 20)
        t_end = min(n_frames, t_start + rng.integers(24, 38))
        for ti in range(t_start, t_end):
            x[i, ti] += 2.5 * np.exp(-0.5 * ((f - f1[ti]) / 2.2) ** 2)
            x[i, ti] += 2.0 * np.exp(-0.5 * ((f - f2[ti]) / 2.5) ** 2)
        # Plosive onset burst (creates genuine temporal outlier spikes!)
        x[i, t_start, 2:10] += rng.uniform(8.0, 14.0)

    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    return TensorDataset(xt[:n_train], yt[:n_train]), TensorDataset(xt[n_train:], yt[n_train:]), n_classes


def run_audio_kws_benchmark(
    modes: Optional[Dict[str, MXFlashAttnConfig]] = None,
    use_real_speechcommands: bool = False,
    epochs: int = 10,
    device: str = "cpu",
    seed: int = 42,
) -> pd.DataFrame:
    """Train FP32 RoPE Audio KWS Transformer and evaluate all MX-FlashAttn modes."""
    if modes is None:
        modes = get_preset_modes()

    torch.manual_seed(seed)
    bench_name = "audio_kws_speechcommands"
    if use_real_speechcommands:
        try:
            train_ds, test_ds, n_classes = _load_speechcommands_subset()
        except Exception:
            bench_name = "audio_kws_synthetic_rope"
            train_ds, test_ds, n_classes = _generate_synthetic_kws(seed=seed)
    else:
        bench_name = "audio_kws_synthetic_rope"
        train_ds, test_ds, n_classes = _generate_synthetic_kws(seed=seed)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = AudioKWSTransformer(n_mels=40, d_model=128, n_heads=2, n_layers=2, n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    fp32_cfg = modes["fp32"] if "fp32" in modes else get_preset_modes()["fp32"]

    def _eval(cfg: MXFlashAttnConfig):
        model.set_hw_config(cfg)
        all_logits, all_y = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                all_logits.append(model(bx.to(device)).cpu())
                all_y.append(by)
        return torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0)

    ref_logits, test_y = _eval(fp32_cfg)
    rows = []
    for name, cfg in modes.items():
        logits, _ = _eval(cfg)
        acc = float((logits.argmax(dim=-1) == test_y).float().mean().item()) * 100.0
        m = compute_error_metrics(ref_logits, logits)
        rows.append(
            {
                "benchmark": bench_name,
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
