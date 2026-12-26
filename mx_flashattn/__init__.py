"""MX-FlashAttn Phase 1: Bit-Exact Golden Model & Hardware Ablation Suite."""

from .config import (
    MXFlashAttnConfig,
    RMSNormConfig,
    RoPEConfig,
    SoftmaxConfig,
    get_preset_modes,
)
from .attention import MXFlashTransformerBlock, mx_flash_attention
from .metrics import compute_attention_kl, compute_error_metrics
from .plumbing import apply_rope_hw, rms_norm_hw
from .primitives import (
    export_lut6_init_e2m1_mul,
    pack_ramb36_72b,
    quantize_scalar_csd,
    unpack_ramb36_72b,
)
from .quantize import (
    MXFP4Tensor,
    MXINT5Tensor,
    mx_mxfp4_qk_dot_aligned,
    quantize_mxfp4,
    quantize_mxint5,
    quantize_tensor,
)
from .rtl_reference import export_rtl_phase2_vectors
from .softmax import attention_softmax_pv

__all__ = [
    "MXFlashAttnConfig",
    "SoftmaxConfig",
    "RMSNormConfig",
    "RoPEConfig",
    "get_preset_modes",
    "MXFlashTransformerBlock",
    "mx_flash_attention",
    "compute_error_metrics",
    "compute_attention_kl",
    "apply_rope_hw",
    "rms_norm_hw",
    "export_lut6_init_e2m1_mul",
    "pack_ramb36_72b",
    "unpack_ramb36_72b",
    "quantize_scalar_csd",
    "MXFP4Tensor",
    "MXINT5Tensor",
    "mx_mxfp4_qk_dot_aligned",
    "quantize_mxfp4",
    "quantize_mxint5",
    "quantize_tensor",
    "export_rtl_phase2_vectors",
    "attention_softmax_pv",
]
