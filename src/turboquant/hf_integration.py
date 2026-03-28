"""Hugging Face integration helpers for TurboQuant KV-cache emulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .metrics import mse
from .turboquant import TurboQuant


@dataclass
class KVQuantStats:
    layer: int
    key_mse: float
    value_mse: float
    key_compression: float
    value_compression: float


def _to_numpy(x: Any) -> np.ndarray:
    return x.detach().float().cpu().numpy()  # torch tensor expected at runtime


def _from_numpy_like(x_np: np.ndarray, ref: Any):
    import torch

    return torch.from_numpy(x_np).to(device=ref.device, dtype=ref.dtype)


def _flatten_last_dim(t: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    if t.ndim < 2:
        raise ValueError("tensor must be at least 2D")
    shape = t.shape
    flat = t.reshape(-1, shape[-1])
    return flat, shape


def _restore_last_dim(flat: np.ndarray, original_shape: tuple[int, ...]) -> np.ndarray:
    return flat.reshape(original_shape)


def _block_compressed_bytes(block) -> int:
    total = block.polar_block.packed_indices.nbytes + block.polar_block.norms.nbytes
    if block.qjl_block is not None:
        total += block.qjl_block.signs.nbytes + block.qjl_block.residual_norms.nbytes
    return int(total)


def _extract_kv_pairs(past_key_values):
    """Return (kind, kv_pairs, metadata) for supported cache structures."""
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache))
        return "cache_object", pairs, None

    if isinstance(past_key_values, (tuple, list)):
        pairs = []
        for layer in past_key_values:
            if isinstance(layer, (tuple, list)) and len(layer) >= 2:
                pairs.append((layer[0], layer[1]))
            else:
                raise ValueError("unsupported layer cache format in sequence")
        return "sequence", pairs, past_key_values

    # Newer transformers cache objects (e.g., DynamicCache) are iterable but not subscriptable.
    if hasattr(past_key_values, "__iter__"):
        layers = list(iter(past_key_values))
        pairs = []
        for layer in layers:
            if isinstance(layer, (tuple, list)) and len(layer) >= 2:
                pairs.append((layer[0], layer[1]))
            else:
                raise ValueError("unsupported layer cache format in iterable cache object")
        return "iterable_object", pairs, layers

    raise ValueError("unsupported past_key_values format")


def _rebuild_cache_structure(original, kind: str, q_pairs: list[tuple[Any, Any]], metadata):
    if kind == "cache_object":
        # Preserve object identity/type; replace per-layer tensors.
        original.key_cache = [k for k, _ in q_pairs]
        original.value_cache = [v for _, v in q_pairs]
        return original

    if kind == "iterable_object":
        rebuilt_layers = []
        for orig_layer, (k, v) in zip(metadata, q_pairs):
            if isinstance(orig_layer, tuple):
                rebuilt_layers.append((k, v, *orig_layer[2:]))
            elif isinstance(orig_layer, list):
                rebuilt_layers.append([k, v, *orig_layer[2:]])
            else:
                rebuilt_layers.append((k, v))

        # Prefer reconstructing original cache type (e.g., DynamicCache).
        try:
            return type(original)(ddp_cache_data=rebuilt_layers)
        except Exception:
            return tuple(rebuilt_layers)

    if isinstance(original, tuple):
        return tuple(q_pairs)
    if isinstance(original, list):
        return list(q_pairs)
    return tuple(q_pairs)


def quantize_past_key_values(
    past_key_values,
    *,
    bits: int = 3,
    use_qjl: bool = True,
    qjl_sketch_dim: int = 128,
    seed: int = 0,
):
    """Quantize/dequantize HF past_key_values and return reconstructed cache plus stats."""
    kind, kv_pairs, metadata = _extract_kv_pairs(past_key_values)

    q_past = []
    stats: list[KVQuantStats] = []

    for li, (key_t, value_t) in enumerate(kv_pairs):

        key_np = _to_numpy(key_t)
        val_np = _to_numpy(value_t)

        k_flat, k_shape = _flatten_last_dim(key_np)
        v_flat, v_shape = _flatten_last_dim(val_np)

        tq_k = TurboQuant(
            dim=k_flat.shape[1],
            bits=bits,
            use_qjl=use_qjl,
            qjl_sketch_dim=qjl_sketch_dim,
            rotation_seed=seed + li * 11,
            codebook_seed=seed + li * 11,
            qjl_seed=seed + li * 11,
        )
        tq_v = TurboQuant(
            dim=v_flat.shape[1],
            bits=bits,
            use_qjl=use_qjl,
            qjl_sketch_dim=qjl_sketch_dim,
            rotation_seed=seed + li * 13,
            codebook_seed=seed + li * 13,
            qjl_seed=seed + li * 13,
        )

        bk = tq_k.quantize(k_flat.astype(np.float32))
        bv = tq_v.quantize(v_flat.astype(np.float32))

        k_hat = tq_k.dequantize_mse(bk)
        v_hat = tq_v.dequantize_mse(bv)

        k_hat_np = _restore_last_dim(k_hat, k_shape)
        v_hat_np = _restore_last_dim(v_hat, v_shape)

        q_past.append((_from_numpy_like(k_hat_np, key_t), _from_numpy_like(v_hat_np, value_t)))

        stats.append(
            KVQuantStats(
                layer=li,
                key_mse=mse(key_np, k_hat_np),
                value_mse=mse(val_np, v_hat_np),
                key_compression=float(key_np.nbytes / max(_block_compressed_bytes(bk), 1)),
                value_compression=float(val_np.nbytes / max(_block_compressed_bytes(bv), 1)),
            )
        )

    rebuilt = _rebuild_cache_structure(past_key_values, kind, q_past, metadata)
    return rebuilt, stats


def summarize_kv_stats(stats: list[KVQuantStats]) -> dict[str, float]:
    if not stats:
        return {
            "layers": 0.0,
            "mean_key_mse": 0.0,
            "mean_value_mse": 0.0,
            "mean_key_compression": 0.0,
            "mean_value_compression": 0.0,
        }

    return {
        "layers": float(len(stats)),
        "mean_key_mse": float(np.mean([s.key_mse for s in stats])),
        "mean_value_mse": float(np.mean([s.value_mse for s in stats])),
        "mean_key_compression": float(np.mean([s.key_compression for s in stats])),
        "mean_value_compression": float(np.mean([s.value_compression for s in stats])),
    }
