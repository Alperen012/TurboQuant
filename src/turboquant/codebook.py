"""Lloyd-Max style codebook builders."""

from __future__ import annotations

import numpy as np


def _initialize_centroids(samples: np.ndarray, k: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, k + 2)[1:-1]
    centroids = np.quantile(samples, qs).astype(np.float64)
    return centroids


def build_gaussian_lloyd_max_codebook(
    bits: int,
    *,
    n_samples: int = 200_000,
    max_iter: int = 100,
    tol: float = 1e-8,
    seed: int = 0,
) -> np.ndarray:
    """Build scalar quantization centroids for N(0,1) using Lloyd iterations."""
    if bits < 1 or bits > 8:
        raise ValueError("bits must be in [1, 8]")
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")

    k = 2**bits
    rng = np.random.default_rng(seed)
    samples = np.sort(rng.standard_normal(n_samples)).astype(np.float64)

    centroids = _initialize_centroids(samples, k)

    for _ in range(max_iter):
        boundaries = (centroids[:-1] + centroids[1:]) * 0.5
        assignments = np.searchsorted(boundaries, samples)

        new_centroids = centroids.copy()
        for i in range(k):
            mask = assignments == i
            if np.any(mask):
                new_centroids[i] = samples[mask].mean()

        shift = np.max(np.abs(new_centroids - centroids))
        centroids = new_centroids
        if shift < tol:
            break

    return centroids.astype(np.float32)
