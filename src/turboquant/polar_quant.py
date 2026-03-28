"""PolarQuant-like Stage-1 reference implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .codebook import build_gaussian_lloyd_max_codebook
from .dtypes import ensure_2d, ensure_float_array
from .packing import pack_indices, unpack_indices
from .profiling import ProfileStats, SegmentTimer
from .rotation import apply_rotation, random_orthogonal_matrix


@dataclass
class QuantizedBlock:
    packed_indices: np.ndarray
    norms: np.ndarray
    n_vectors: int
    dim: int
    bits: int


class PolarQuantizer:
    """Stage-1 quantizer: normalize -> rotate -> scalar quantization -> pack."""

    def __init__(
        self,
        dim: int,
        bits: int,
        *,
        rotation_seed: int = 0,
        codebook_seed: int = 0,
        centroids: np.ndarray | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        if bits < 1 or bits > 8:
            raise ValueError("bits must be in [1, 8]")

        self.dim = dim
        self.bits = bits
        self.rotation = random_orthogonal_matrix(dim, seed=rotation_seed)
        self.centroids = (
            ensure_float_array(centroids)
            if centroids is not None
            else build_gaussian_lloyd_max_codebook(bits, seed=codebook_seed)
        )

    def quantize(self, x: np.ndarray) -> QuantizedBlock:
        arr = ensure_float_array(ensure_2d(x))
        if arr.shape[1] != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {arr.shape[1]}")

        norms = np.linalg.norm(arr, axis=1).astype(np.float32)
        safe_norms = np.where(norms > 0, norms, 1.0).astype(np.float32)
        x_unit = arr / safe_norms[:, None]

        y = apply_rotation(x_unit, self.rotation)

        # Find nearest centroid for each coordinate.
        distances = np.abs(y[..., None] - self.centroids[None, None, :])
        indices = np.argmin(distances, axis=-1).astype(np.uint16)
        packed = pack_indices(indices, self.bits)

        return QuantizedBlock(
            packed_indices=packed,
            norms=norms,
            n_vectors=arr.shape[0],
            dim=self.dim,
            bits=self.bits,
        )

    def quantize_profiled(self, x: np.ndarray) -> tuple[QuantizedBlock, dict[str, float]]:
        stats = ProfileStats()

        with SegmentTimer(stats, "total_ms"):
            with SegmentTimer(stats, "prepare_ms"):
                arr = ensure_float_array(ensure_2d(x))
                if arr.shape[1] != self.dim:
                    raise ValueError(f"expected dim={self.dim}, got {arr.shape[1]}")

            with SegmentTimer(stats, "normalize_ms"):
                norms = np.linalg.norm(arr, axis=1).astype(np.float32)
                safe_norms = np.where(norms > 0, norms, 1.0).astype(np.float32)
                x_unit = arr / safe_norms[:, None]

            with SegmentTimer(stats, "rotate_ms"):
                y = apply_rotation(x_unit, self.rotation)

            with SegmentTimer(stats, "quantize_ms"):
                distances = np.abs(y[..., None] - self.centroids[None, None, :])
                indices = np.argmin(distances, axis=-1).astype(np.uint16)

            with SegmentTimer(stats, "pack_ms"):
                packed = pack_indices(indices, self.bits)

            block = QuantizedBlock(
                packed_indices=packed,
                norms=norms,
                n_vectors=arr.shape[0],
                dim=self.dim,
                bits=self.bits,
            )

        return block, stats.timings_ms

    def dequantize(self, block: QuantizedBlock) -> np.ndarray:
        if block.dim != self.dim:
            raise ValueError("block dimension mismatch")
        if block.bits != self.bits:
            raise ValueError("block bits mismatch")

        count = block.n_vectors * block.dim
        flat_idx = unpack_indices(block.packed_indices, self.bits, count).astype(np.int64)
        y_hat = self.centroids[flat_idx].reshape(block.n_vectors, block.dim)

        x_hat_unit = apply_rotation(y_hat, self.rotation.T)
        x_hat = x_hat_unit * block.norms[:, None]
        return x_hat.astype(np.float32)

    def dequantize_profiled(self, block: QuantizedBlock) -> tuple[np.ndarray, dict[str, float]]:
        stats = ProfileStats()

        with SegmentTimer(stats, "total_ms"):
            if block.dim != self.dim:
                raise ValueError("block dimension mismatch")
            if block.bits != self.bits:
                raise ValueError("block bits mismatch")

            with SegmentTimer(stats, "unpack_ms"):
                count = block.n_vectors * block.dim
                flat_idx = unpack_indices(block.packed_indices, self.bits, count).astype(np.int64)

            with SegmentTimer(stats, "lookup_ms"):
                y_hat = self.centroids[flat_idx].reshape(block.n_vectors, block.dim)

            with SegmentTimer(stats, "inverse_rotate_ms"):
                x_hat_unit = apply_rotation(y_hat, self.rotation.T)

            with SegmentTimer(stats, "rescale_ms"):
                x_hat = x_hat_unit * block.norms[:, None]

        return x_hat.astype(np.float32), stats.timings_ms
