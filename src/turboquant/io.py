"""Serialization helpers for TurboQuant blocks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .polar_quant import QuantizedBlock
from .qjl import QJLResidualBlock
from .turboquant import TurboQuantBlock


def save_block(path: str | Path, block: TurboQuantBlock) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "polar_packed_indices": block.polar_block.packed_indices,
        "polar_norms": block.polar_block.norms,
        "polar_n_vectors": np.array([block.polar_block.n_vectors], dtype=np.int32),
        "polar_dim": np.array([block.polar_block.dim], dtype=np.int32),
        "polar_bits": np.array([block.polar_block.bits], dtype=np.int32),
        "has_qjl": np.array([1 if block.qjl_block is not None else 0], dtype=np.int8),
    }

    if block.qjl_block is not None:
        payload.update(
            {
                "qjl_signs": block.qjl_block.signs,
                "qjl_residual_norms": block.qjl_block.residual_norms,
                "qjl_n_vectors": np.array([block.qjl_block.n_vectors], dtype=np.int32),
                "qjl_dim": np.array([block.qjl_block.dim], dtype=np.int32),
                "qjl_sketch_dim": np.array([block.qjl_block.sketch_dim], dtype=np.int32),
            }
        )

    np.savez_compressed(p, **payload)


def load_block(path: str | Path) -> TurboQuantBlock:
    data = np.load(Path(path), allow_pickle=False)

    polar = QuantizedBlock(
        packed_indices=data["polar_packed_indices"],
        norms=data["polar_norms"],
        n_vectors=int(data["polar_n_vectors"][0]),
        dim=int(data["polar_dim"][0]),
        bits=int(data["polar_bits"][0]),
    )

    qjl = None
    if int(data["has_qjl"][0]) == 1:
        qjl = QJLResidualBlock(
            signs=data["qjl_signs"],
            residual_norms=data["qjl_residual_norms"],
            n_vectors=int(data["qjl_n_vectors"][0]),
            dim=int(data["qjl_dim"][0]),
            sketch_dim=int(data["qjl_sketch_dim"][0]),
        )

    return TurboQuantBlock(polar_block=polar, qjl_block=qjl)
