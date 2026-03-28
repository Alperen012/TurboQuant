"""Rotation/preconditioning utilities."""

from __future__ import annotations

import numpy as np

from .dtypes import ensure_float_array


def random_orthogonal_matrix(dim: int, seed: int | None = None) -> np.ndarray:
    """Generate a deterministic random orthogonal matrix via QR decomposition."""
    if dim <= 0:
        raise ValueError("dim must be > 0")

    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(g)

    # Make QR decomposition sign-deterministic.
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    return q.astype(np.float32)


def apply_rotation(x: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply rotation for batched row vectors (n, d): y = x @ rotation.T."""
    x_arr = ensure_float_array(x)
    r_arr = ensure_float_array(rotation)

    if x_arr.ndim != 2:
        raise ValueError("x must be 2D")
    if r_arr.ndim != 2:
        raise ValueError("rotation must be 2D")
    if r_arr.shape[0] != r_arr.shape[1]:
        raise ValueError("rotation must be square")
    if x_arr.shape[1] != r_arr.shape[1]:
        raise ValueError("x last dimension must match rotation dimension")

    return x_arr @ r_arr.T
