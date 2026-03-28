"""NumPy reference backend implementation for extension layer."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..turboquant import TurboQuant, TurboQuantBlock


class NumPyExtensionBackend:
    """Reference backend that delegates to in-repo NumPy implementation."""

    name = "numpy"

    def quantize(
        self,
        keys: np.ndarray,
        **kwargs: Any,
    ) -> tuple[TurboQuant, TurboQuantBlock]:
        keys_arr = np.asarray(keys, dtype=np.float32)
        if keys_arr.ndim != 2:
            raise ValueError("keys must be 2D")

        engine = TurboQuant(
            dim=keys_arr.shape[1],
            bits=int(kwargs.get("bits", 3)),
            use_qjl=bool(kwargs.get("use_qjl", True)),
            qjl_sketch_dim=int(kwargs.get("qjl_sketch_dim", 128)),
            rotation_seed=int(kwargs.get("rotation_seed", 0)),
            codebook_seed=int(kwargs.get("codebook_seed", 0)),
            qjl_seed=int(kwargs.get("qjl_seed", 0)),
        )
        block = engine.quantize(keys_arr)
        return engine, block

    def dequantize(self, engine: TurboQuant, block: TurboQuantBlock) -> np.ndarray:
        return engine.dequantize_mse(block)

    def dot_estimate(
        self,
        engine: TurboQuant,
        queries: np.ndarray,
        block: TurboQuantBlock,
    ) -> np.ndarray:
        return engine.estimate_inner_products(np.asarray(queries, dtype=np.float32), block)
