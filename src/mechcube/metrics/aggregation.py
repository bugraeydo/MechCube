from __future__ import annotations

import numpy as np


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    error = p - y
    total_variation = np.sum((y - y.mean()) ** 2)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "r2": float(1.0 - np.sum(error**2) / total_variation) if total_variation else float("nan"),
    }


def family_macro_mae(actual: np.ndarray, predicted: np.ndarray, families: np.ndarray) -> float:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    groups = np.asarray(families, dtype=str)
    if y.shape != p.shape or y.shape != groups.shape:
        raise ValueError("actual, predicted, and families must have identical shape")
    return float(np.mean([np.mean(np.abs(p[groups == g] - y[groups == g])) for g in np.unique(groups)]))
