"""Native backend stub template for CUDA/C implementers.

Copy this file into your native extension module and replace placeholder logic.
The loader accepts any of these integration contracts:

1) get_backend() -> backend instance
2) ExtensionBackend class
3) top-level functions: quantize/dequantize/dot_estimate

This stub demonstrates (1) and (2).
"""

from __future__ import annotations

from typing import Any

import numpy as np


class ExtensionBackend:
    """Template backend interface expected by turboquant.extensions.loader."""

    def quantize(self, keys: np.ndarray, **kwargs: Any):
        """Return (engine, block).

        Engine and block can be native-backed objects of your choice.
        They will be passed back into dequantize/dot_estimate unchanged.
        """
        raise NotImplementedError("Implement native quantize()")

    def dequantize(self, engine: Any, block: Any) -> np.ndarray:
        """Return dequantized vectors with shape (n_vectors, dim)."""
        raise NotImplementedError("Implement native dequantize()")

    def dot_estimate(self, engine: Any, queries: np.ndarray, block: Any) -> np.ndarray:
        """Return estimated score matrix with shape (n_queries, n_keys)."""
        raise NotImplementedError("Implement native dot_estimate()")


class PlaceholderNativeBackend(ExtensionBackend):
    """Example skeleton for implementers.

    Replace this class with your CUDA/C implementation and exported symbols.
    """

    def quantize(self, keys: np.ndarray, **kwargs: Any):
        raise RuntimeError(
            "PlaceholderNativeBackend is a template only. "
            "Replace with a real native implementation."
        )

    def dequantize(self, engine: Any, block: Any) -> np.ndarray:
        raise RuntimeError("PlaceholderNativeBackend is a template only.")

    def dot_estimate(self, engine: Any, queries: np.ndarray, block: Any) -> np.ndarray:
        raise RuntimeError("PlaceholderNativeBackend is a template only.")


def get_backend() -> ExtensionBackend:
    """Factory entrypoint recognized by loader.py."""
    return PlaceholderNativeBackend()
