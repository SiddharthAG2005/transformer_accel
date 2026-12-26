"""Real and synthetic outlier-heavy Transformer benchmarks for MX-FlashAttn."""

from .outlier_stress import run_outlier_stress_suite
from .jet_transformer import run_jet_transformer_benchmark
from .tiny_vit import run_tiny_vit_benchmark
from .audio_kws import run_audio_kws_benchmark
from .llm_layers import run_llm_layer_benchmark

__all__ = [
    "run_outlier_stress_suite",
    "run_jet_transformer_benchmark",
    "run_tiny_vit_benchmark",
    "run_audio_kws_benchmark",
    "run_llm_layer_benchmark",
]
