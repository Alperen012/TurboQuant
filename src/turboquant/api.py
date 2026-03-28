"""Public API wrappers for TurboQuant reference usage."""

from __future__ import annotations

from typing import Any

import numpy as np

from .turboquant import TurboQuant, TurboQuantBlock
from .extensions import resolve_backend


def quantize(
    keys: np.ndarray,
    *,
    bits: int,
    backend: str = "auto",
    use_qjl: bool = True,
    qjl_sketch_dim: int = 128,
    rotation_seed: int = 0,
    codebook_seed: int = 0,
    qjl_seed: int = 0,
) -> tuple[Any, Any]:
    keys_arr = np.asarray(keys, dtype=np.float32)
    if keys_arr.ndim != 2:
        raise ValueError("keys must be 2D")

    selected = resolve_backend(backend)
    engine, block = selected.backend.quantize(
        keys_arr,
        bits=bits,
        use_qjl=use_qjl,
        qjl_sketch_dim=qjl_sketch_dim,
        rotation_seed=rotation_seed,
        codebook_seed=codebook_seed,
        qjl_seed=qjl_seed,
    )

    # Attach backend metadata for follow-up API calls.
    setattr(engine, "_tq_backend", selected.backend)
    setattr(engine, "_tq_backend_name", selected.name)
    setattr(engine, "_tq_backend_fallback", selected.is_fallback)
    setattr(engine, "_tq_backend_reason", selected.reason)

    return engine, block


def dequantize(engine: Any, block: Any) -> np.ndarray:
    backend = getattr(engine, "_tq_backend", None)
    if backend is not None:
        return backend.dequantize(engine, block)

    if isinstance(engine, TurboQuant) and isinstance(block, TurboQuantBlock):
        return engine.dequantize_mse(block)

    raise TypeError("engine/block are incompatible with dequantize()")


def dot_estimate(engine: Any, queries: np.ndarray, block: Any) -> np.ndarray:
    backend = getattr(engine, "_tq_backend", None)
    if backend is not None:
        return backend.dot_estimate(engine, np.asarray(queries, dtype=np.float32), block)

    if isinstance(engine, TurboQuant) and isinstance(block, TurboQuantBlock):
        return engine.estimate_inner_products(np.asarray(queries, dtype=np.float32), block)

    raise TypeError("engine/block are incompatible with dot_estimate()")
