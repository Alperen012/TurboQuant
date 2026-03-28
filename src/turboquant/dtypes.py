"""Dtype policy and precision guards."""

from __future__ import annotations

import numpy as np

FLOAT_DTYPE = np.float32
INDEX_DTYPE = np.uint8


def ensure_float_array(x: np.ndarray) -> np.ndarray:
    """Return a contiguous float array in project float dtype."""
    arr = np.asarray(x, dtype=FLOAT_DTYPE)
    return np.ascontiguousarray(arr)


def ensure_2d(x: np.ndarray) -> np.ndarray:
    """Ensure 2D shape (n, d)."""
    arr = np.asarray(x)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D array, got {arr.ndim}D")
    return arr
