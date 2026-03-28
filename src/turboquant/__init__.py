"""TurboQuant reference package."""

from .seed import set_global_seed
from .rotation import random_orthogonal_matrix, apply_rotation
from .codebook import build_gaussian_lloyd_max_codebook
from .polar_quant import PolarQuantizer, QuantizedBlock
from .qjl import QJLResidualQuantizer, QJLResidualBlock
from .turboquant import TurboQuant, TurboQuantBlock
from .api import quantize, dequantize, dot_estimate
from .io import save_block, load_block
from .kv_adapter import MockKVCacheAdapter, AttentionValidationResult
from .profiling import ProfileStats, SegmentTimer
from .extensions import resolve_backend, NumPyExtensionBackend, BackendSelection
from .hf_integration import KVQuantStats, quantize_past_key_values, summarize_kv_stats

__all__ = [
    "set_global_seed",
    "random_orthogonal_matrix",
    "apply_rotation",
    "build_gaussian_lloyd_max_codebook",
    "PolarQuantizer",
    "QuantizedBlock",
    "QJLResidualQuantizer",
    "QJLResidualBlock",
    "TurboQuant",
    "TurboQuantBlock",
    "quantize",
    "dequantize",
    "dot_estimate",
    "save_block",
    "load_block",
    "MockKVCacheAdapter",
    "AttentionValidationResult",
    "ProfileStats",
    "SegmentTimer",
    "resolve_backend",
    "NumPyExtensionBackend",
    "BackendSelection",
    "KVQuantStats",
    "quantize_past_key_values",
    "summarize_kv_stats",
]
