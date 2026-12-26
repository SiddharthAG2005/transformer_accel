"""Configuration dataclasses for all MX-FlashAttn Phase 1 comparison modes."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Literal


QuantFormat = Literal[
    "fp32",
    "fp16",
    "static_int8",
    "static_int4",
    "mxfp4_k32",
    "mxfp4_k16",
    "mxint5_k16",
]

SoftmaxMode = Literal[
    "exact_exp",
    "base2_online_exact",
    "base2_online_hw",
]

RMSNormMode = Literal[
    "exact",
    "shift_rmsnorm",
]

RoPEMode = Literal[
    "exact",
    "shift_csd",
    "shift_cordic",
]


@dataclass(frozen=True)
class SoftmaxConfig:
    """Bit-width configuration for Softmax / Online Base-2 Softmax."""

    mode: SoftmaxMode = "base2_online_hw"
    # Base-2 score fixed-point format Q(score_int_bits).(score_frac_bits)
    # Phase-1 ablation locked score_int_bits=14 (Q14.6, signed [-8192, +8191])
    # to prevent saturation on extreme LLM attention sinks (+6 FFs vs Q8.6!).
    score_int_bits: int = 14
    score_frac_bits: int = 6
    # Number of fractional bits for LUT6 2^(-frac) output & CSD rescaler
    lut_out_bits: int = 6
    csd_bits: int = 6
    csd_max_terms: int = 3
    # Cutoff delta_int >= cutoff_shift -> weight = 0 (free sparsity / CE-gating)
    cutoff_shift: int = 16
    # Use log2(e) 3-term CSD approximation (1 + 2^-1 - 2^-4 + 2^-8 = 1.44140625)
    approx_log2e: bool = True
    # SW-HW Co-Design: train/run with native base-2 softmax 2^(QK^T/sqrt(d)),
    # eliminating the log2(e) CSD multiplier completely in RTL!
    native_base2: bool = False
    # Use 2-way associative ping-pong (even/odd keys) matching 200MHz RTL pipeline
    ping_pong_2way: bool = True
    # Final 1/L reciprocal LUT bits (6-bit address = native 1 Artix-7 LUT6/bit!)
    recip_lut_bits: int = 6
    recip_out_bits: int = 8
    # Accumulator fractional bits for L and O
    accum_frac_bits: int = 12


@dataclass(frozen=True)
class RMSNormConfig:
    """Bit-width configuration for exact vs. shift_rmsnorm (CLZ + LUT6)."""

    mode: RMSNormMode = "shift_rmsnorm"
    # Input magnitude bits used by LUT6 squarer (6 -> 12 LUT6/lane)
    squarer_mag_bits: int = 6
    # Mantissa fractional bits addressing inv_sqrt LUT ({parity_r, mant_bits})
    # 4 -> 5-bit address (LUT6_2); 6 -> 7-bit address (LUT6+MUXF7)
    inv_sqrt_mant_bits: int = 4
    inv_sqrt_out_bits: int = 6
    eps: float = 1e-6


@dataclass(frozen=True)
class RoPEConfig:
    """Bit-width configuration for exact vs. shift_rope (CSD or Micro-CORDIC)."""

    mode: RoPEMode = "shift_csd"
    # For mode="shift_csd": fractional bits & max CSD non-zero terms
    csd_bits: int = 6
    csd_max_terms: int = 3
    # For mode="shift_cordic": number of shift-add radix-2 stages
    cordic_stages: int = 6
    # Base theta for RoPE frequencies
    rope_base: float = 10000.0


@dataclass(frozen=True)
class MXFlashAttnConfig:
    """Complete end-to-end hardware comparison mode configuration."""

    name: str = "mx_flashattn_k16_q86_csd6"
    qkv_format: QuantFormat = "mxfp4_k16"
    softmax: SoftmaxConfig = SoftmaxConfig()
    rmsnorm: RMSNormConfig = RMSNormConfig()
    rope: RoPEConfig = RoPEConfig()
    # Static INT4/INT8 calibration percentile (100.0 = pure absmax)
    static_clip_percentile: float = 100.0
    # Use shared-max multi-block integer alignment in QK^T (exact RTL behavior)
    shared_max_align: bool = True
    # Quantize output O back to MXFP4 at end of attention head
    quantize_output: bool = False
    # SW-HW Co-Design: Online Zero-DSP Walsh-Hadamard outlier smoothing (0 = off, 16 = FWHT-16, 64 = FWHT-64)
    hadamard_size: int = 0
    # Also apply FWHT to V before quantization (inverted on O, or folded offline into W_O)
    hadamard_v: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


def get_preset_modes() -> Dict[str, MXFlashAttnConfig]:
    """Return the full standard set of comparison modes for paper evaluation."""
    exact_sm = SoftmaxConfig(mode="exact_exp")
    exact_norm = RMSNormConfig(mode="exact")
    exact_rope = RoPEConfig(mode="exact")

    return {
        # --- Precision / Quantization Baselines (with exact Softmax/Norm/RoPE) ---
        "fp32": MXFlashAttnConfig(
            name="fp32",
            qkv_format="fp32",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "fp16": MXFlashAttnConfig(
            name="fp16",
            qkv_format="fp16",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "static_int8": MXFlashAttnConfig(
            name="static_int8",
            qkv_format="static_int8",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "static_int4": MXFlashAttnConfig(
            name="static_int4",
            qkv_format="static_int4",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxfp4_k32_exact_sm": MXFlashAttnConfig(
            name="mxfp4_k32_exact_sm",
            qkv_format="mxfp4_k32",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxfp4_k16_exact_sm": MXFlashAttnConfig(
            name="mxfp4_k16_exact_sm",
            qkv_format="mxfp4_k16",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxint5_k16_exact_sm": MXFlashAttnConfig(
            name="mxint5_k16_exact_sm",
            qkv_format="mxint5_k16",
            softmax=exact_sm,
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        # --- Softmax Bit-Width Ablation (on MXFP4 k=16) ---
        "mxfp4_k16_q84_csd5": MXFlashAttnConfig(
            name="mxfp4_k16_q84_csd5",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=4,
                lut_out_bits=5,
                csd_bits=5,
                csd_max_terms=2,
            ),
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxfp4_k16_q84_csd6": MXFlashAttnConfig(
            name="mxfp4_k16_q84_csd6",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=4,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxfp4_k16_q86_csd5": MXFlashAttnConfig(
            name="mxfp4_k16_q86_csd5",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=5,
                csd_bits=5,
                csd_max_terms=2,
            ),
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        "mxfp4_k16_q86_csd6": MXFlashAttnConfig(
            name="mxfp4_k16_q86_csd6",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=exact_norm,
            rope=exact_rope,
        ),
        # --- Full End-to-End 0-DSP Hardware Configurations ---
        "mx_flashattn_k32_full": MXFlashAttnConfig(
            name="mx_flashattn_k32_full",
            qkv_format="mxfp4_k32",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
        ),
        "mx_flashattn_k16_full": MXFlashAttnConfig(
            name="mx_flashattn_k16_full",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
        ),
        "mx_flashattn_k16_cordic": MXFlashAttnConfig(
            name="mx_flashattn_k16_cordic",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_cordic", cordic_stages=6),
        ),
        "mxint5_k16_full": MXFlashAttnConfig(
            name="mxint5_k16_full",
            qkv_format="mxint5_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
        ),
        # --- SW-HW Co-Design Modes (Zero-DSP FWHT-16/64 Outlier Smoothing) ---
        "mx_flashattn_k16_fwht16_full": MXFlashAttnConfig(
            name="mx_flashattn_k16_fwht16_full",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
            hadamard_size=16,
            hadamard_v=True,
        ),
        "mx_flashattn_k16_fwht64_full": MXFlashAttnConfig(
            name="mx_flashattn_k16_fwht64_full",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
            hadamard_size=64,
            hadamard_v=True,
        ),
        "mxint5_k16_fwht64_full": MXFlashAttnConfig(
            name="mxint5_k16_fwht64_full",
            qkv_format="mxint5_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
            hadamard_size=64,
            hadamard_v=True,
        ),
        "mx_flashattn_k16_fwht16_native_b2": MXFlashAttnConfig(
            name="mx_flashattn_k16_fwht16_native_b2",
            qkv_format="mxfp4_k16",
            softmax=SoftmaxConfig(
                mode="base2_online_hw",
                score_frac_bits=6,
                lut_out_bits=6,
                csd_bits=6,
                csd_max_terms=3,
                native_base2=True,
            ),
            rmsnorm=RMSNormConfig(mode="shift_rmsnorm", inv_sqrt_mant_bits=4),
            rope=RoPEConfig(mode="shift_csd", csd_bits=6, csd_max_terms=3),
            hadamard_size=16,
            hadamard_v=True,
        ),
    }
