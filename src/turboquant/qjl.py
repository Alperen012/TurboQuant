"""QJL residual sketching and correction utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dtypes import ensure_2d, ensure_float_array


@dataclass
class QJLResidualBlock:
    """Compressed residual sketch for a batch of vectors."""

    signs: np.ndarray  # shape: (n_vectors, sketch_dim), values in {-1, +1}
    residual_norms: np.ndarray  # shape: (n_vectors,)
    n_vectors: int
    dim: int
    sketch_dim: int


class QJLResidualQuantizer:
    """One-bit residual quantizer with asymmetric correction estimator."""

    def __init__(self, dim: int, sketch_dim: int = 128, *, seed: int = 0) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        if sketch_dim <= 0:
            raise ValueError("sketch_dim must be > 0")

        self.dim = dim
        self.sketch_dim = sketch_dim
        rng = np.random.default_rng(seed)
        self.projection = rng.standard_normal((sketch_dim, dim), dtype=np.float64).astype(
            np.float32
        )

    def quantize(self, residuals: np.ndarray) -> QJLResidualBlock:
        arr = ensure_float_array(ensure_2d(residuals))
        if arr.shape[1] != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {arr.shape[1]}")

        residual_norms = np.linalg.norm(arr, axis=1).astype(np.float32)
        proj = arr @ self.projection.T  # (n, m)
        signs = np.where(proj >= 0.0, 1, -1).astype(np.int8)

        return QJLResidualBlock(
            signs=signs,
            residual_norms=residual_norms,
            n_vectors=arr.shape[0],
            dim=self.dim,
            sketch_dim=self.sketch_dim,
        )

    def correction(self, queries: np.ndarray, block: QJLResidualBlock) -> np.ndarray:
        """Return correction matrix shape (n_queries, n_vectors)."""
        if block.dim != self.dim:
            raise ValueError("block dim mismatch")
        if block.sketch_dim != self.sketch_dim:
            raise ValueError("block sketch_dim mismatch")

        q = ensure_float_array(ensure_2d(queries))
        if q.shape[1] != self.dim:
            raise ValueError(f"expected query dim={self.dim}, got {q.shape[1]}")

        sq = q @ self.projection.T  # (nq, m)
        dots = sq @ block.signs.T.astype(np.float32)  # (nq, nv)
        scale = block.residual_norms * np.sqrt(np.pi / 2.0) / float(self.sketch_dim)
        return dots * scale[None, :]
