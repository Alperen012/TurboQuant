"""Two-stage TurboQuant reference: PolarQuant + optional QJL residual correction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dtypes import ensure_2d, ensure_float_array
from .polar_quant import PolarQuantizer, QuantizedBlock
from .profiling import ProfileStats, SegmentTimer
from .qjl import QJLResidualBlock, QJLResidualQuantizer


@dataclass
class TurboQuantBlock:
    polar_block: QuantizedBlock
    qjl_block: QJLResidualBlock | None


class TurboQuant:
    """Reference two-stage quantizer for key vectors and inner-product estimation."""

    def __init__(
        self,
        dim: int,
        bits: int,
        *,
        use_qjl: bool = True,
        qjl_sketch_dim: int = 128,
        rotation_seed: int = 0,
        codebook_seed: int = 0,
        qjl_seed: int = 0,
    ) -> None:
        self.dim = dim
        self.bits = bits
        self.use_qjl = use_qjl

        self.polar = PolarQuantizer(
            dim=dim,
            bits=bits,
            rotation_seed=rotation_seed,
            codebook_seed=codebook_seed,
        )
        self.qjl = (
            QJLResidualQuantizer(dim=dim, sketch_dim=qjl_sketch_dim, seed=qjl_seed)
            if use_qjl
            else None
        )

    def quantize(self, keys: np.ndarray) -> TurboQuantBlock:
        arr = ensure_float_array(ensure_2d(keys))
        if arr.shape[1] != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {arr.shape[1]}")

        polar_block = self.polar.quantize(arr)

        qjl_block = None
        if self.use_qjl and self.qjl is not None:
            k_mse = self.polar.dequantize(polar_block)
            residual = arr - k_mse
            qjl_block = self.qjl.quantize(residual)

        return TurboQuantBlock(polar_block=polar_block, qjl_block=qjl_block)

    def quantize_profiled(self, keys: np.ndarray) -> tuple[TurboQuantBlock, dict[str, float]]:
        stats = ProfileStats()
        with SegmentTimer(stats, "total_ms"):
            with SegmentTimer(stats, "prepare_ms"):
                arr = ensure_float_array(ensure_2d(keys))
                if arr.shape[1] != self.dim:
                    raise ValueError(f"expected dim={self.dim}, got {arr.shape[1]}")

            with SegmentTimer(stats, "stage1_quantize_ms"):
                polar_block = self.polar.quantize(arr)

            qjl_block = None
            if self.use_qjl and self.qjl is not None:
                with SegmentTimer(stats, "stage1_reconstruct_ms"):
                    k_mse = self.polar.dequantize(polar_block)
                with SegmentTimer(stats, "stage2_residual_quantize_ms"):
                    residual = arr - k_mse
                    qjl_block = self.qjl.quantize(residual)

            block = TurboQuantBlock(polar_block=polar_block, qjl_block=qjl_block)

        return block, stats.timings_ms

    def dequantize_mse(self, block: TurboQuantBlock) -> np.ndarray:
        return self.polar.dequantize(block.polar_block)

    def estimate_inner_products(self, queries: np.ndarray, block: TurboQuantBlock) -> np.ndarray:
        """Estimate <q, k> for all query/key pairs.

        Returns shape: (n_queries, n_keys)
        """
        q = ensure_float_array(ensure_2d(queries))
        if q.shape[1] != self.dim:
            raise ValueError(f"expected query dim={self.dim}, got {q.shape[1]}")

        k_mse = self.dequantize_mse(block)  # (nk, d)
        base = q @ k_mse.T

        if self.use_qjl and self.qjl is not None and block.qjl_block is not None:
            corr = self.qjl.correction(q, block.qjl_block)
            return base + corr

        return base

    def estimate_inner_products_profiled(
        self, queries: np.ndarray, block: TurboQuantBlock
    ) -> tuple[np.ndarray, dict[str, float]]:
        stats = ProfileStats()
        with SegmentTimer(stats, "total_ms"):
            with SegmentTimer(stats, "prepare_queries_ms"):
                q = ensure_float_array(ensure_2d(queries))
                if q.shape[1] != self.dim:
                    raise ValueError(f"expected query dim={self.dim}, got {q.shape[1]}")

            with SegmentTimer(stats, "stage1_reconstruct_ms"):
                k_mse = self.dequantize_mse(block)

            with SegmentTimer(stats, "base_dot_ms"):
                base = q @ k_mse.T

            if self.use_qjl and self.qjl is not None and block.qjl_block is not None:
                with SegmentTimer(stats, "stage2_correction_ms"):
                    corr = self.qjl.correction(q, block.qjl_block)
                out = base + corr
            else:
                out = base

        return out, stats.timings_ms
