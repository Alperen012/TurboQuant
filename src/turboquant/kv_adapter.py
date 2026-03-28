"""Model-side KV cache adapter (mock/reference) for long-context evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import cosine_similarity
from .turboquant import TurboQuant, TurboQuantBlock


@dataclass
class AttentionValidationResult:
    seq_len: int
    cosine_mean: float
    top1_match: float
    top5_match: float
    compression_ratio: float


class MockKVCacheAdapter:
    """Synthetic KV adapter for evaluating compressed attention fidelity.

    This adapter emulates per-layer key-cache usage with synthetic tensors so that
    algorithmic fidelity can be validated without a full model dependency.
    """

    def __init__(
        self,
        *,
        dim: int = 128,
        n_layers: int = 8,
        n_heads: int = 2,
        bits: int = 3,
        use_qjl: bool = True,
        qjl_sketch_dim: int = 128,
        seed: int = 0,
    ) -> None:
        if dim <= 0 or n_layers <= 0 or n_heads <= 0:
            raise ValueError("dim, n_layers, n_heads must be positive")

        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.bits = bits
        self.use_qjl = use_qjl
        self.qjl_sketch_dim = qjl_sketch_dim
        self.seed = seed

    def _build_engine(self, layer_idx: int, head_idx: int) -> TurboQuant:
        base_seed = self.seed + layer_idx * 100 + head_idx
        return TurboQuant(
            dim=self.dim,
            bits=self.bits,
            use_qjl=self.use_qjl,
            qjl_sketch_dim=self.qjl_sketch_dim,
            rotation_seed=base_seed,
            codebook_seed=base_seed,
            qjl_seed=base_seed,
        )

    def _compression_ratio(self, keys: np.ndarray, block: TurboQuantBlock) -> float:
        baseline_bytes = keys.nbytes  # float32 synthetic baseline for adapter
        compressed_bytes = (
            block.polar_block.packed_indices.nbytes + block.polar_block.norms.nbytes
        )
        if block.qjl_block is not None:
            compressed_bytes += block.qjl_block.signs.nbytes + block.qjl_block.residual_norms.nbytes
        return float(baseline_bytes / max(compressed_bytes, 1))

    def validate_sequence(self, seq_len: int, *, n_queries: int = 8) -> AttentionValidationResult:
        if seq_len <= 0 or n_queries <= 0:
            raise ValueError("seq_len and n_queries must be positive")

        rng = np.random.default_rng(self.seed + seq_len)

        cos_vals: list[float] = []
        top1_vals: list[float] = []
        top5_vals: list[float] = []
        ratios: list[float] = []

        for layer in range(self.n_layers):
            for head in range(self.n_heads):
                keys = rng.standard_normal((seq_len, self.dim), dtype=np.float32)
                queries = rng.standard_normal((n_queries, self.dim), dtype=np.float32)

                engine = self._build_engine(layer, head)
                block = engine.quantize(keys)

                true_scores = queries @ keys.T
                est_scores = engine.estimate_inner_products(queries, block)

                for qi in range(n_queries):
                    t = true_scores[qi]
                    e = est_scores[qi]
                    cos_vals.append(cosine_similarity(t, e))

                    t_argmax = int(np.argmax(t))
                    e_argmax = int(np.argmax(e))
                    top1_vals.append(1.0 if t_argmax == e_argmax else 0.0)

                    e_top5 = set(np.argpartition(e, -5)[-5:].tolist())
                    top5_vals.append(1.0 if t_argmax in e_top5 else 0.0)

                ratios.append(self._compression_ratio(keys, block))

        return AttentionValidationResult(
            seq_len=seq_len,
            cosine_mean=float(np.mean(cos_vals)),
            top1_match=float(np.mean(top1_vals)),
            top5_match=float(np.mean(top5_vals)),
            compression_ratio=float(np.mean(ratios)),
        )

    def validate_long_context(self, seq_lens: list[int], *, n_queries: int = 8) -> list[AttentionValidationResult]:
        return [self.validate_sequence(s, n_queries=n_queries) for s in seq_lens]
