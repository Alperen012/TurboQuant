"""Evaluation metrics for quantization quality."""

from __future__ import annotations

import numpy as np


def mse(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have identical shapes")
    return float(np.mean((x_arr - y_arr) ** 2))


def relative_l2_error(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    num = np.linalg.norm(x_arr - y_arr)
    den = np.linalg.norm(x_arr) + eps
    return float(num / den)


def cosine_similarity(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    denom = (np.linalg.norm(x_arr) * np.linalg.norm(y_arr)) + eps
    return float(np.dot(x_arr, y_arr) / denom)
