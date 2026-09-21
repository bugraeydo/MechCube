"""Applied-load normalization and training-only standardization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _positive_loads(loads: np.ndarray) -> np.ndarray:
    values = np.asarray(loads, dtype=np.float64)
    if values.ndim != 1 or np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("loads must be a finite, positive one-dimensional array")
    return values


def load_normalize(fields: np.ndarray, targets: np.ndarray, loads: np.ndarray):
    """Return G/sigma and K_I/sigma before representation fitting."""
    sigma = _positive_loads(loads)
    x = np.asarray(fields, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.shape[0] != sigma.size or y.shape != sigma.shape:
        raise ValueError("fields, targets, and loads must share the sample axis")
    field_scale = sigma.reshape((sigma.size,) + (1,) * (x.ndim - 1))
    return x / field_scale, y / sigma


def inverse_load_normalize(predicted_ratio: np.ndarray, loads: np.ndarray) -> np.ndarray:
    sigma = _positive_loads(loads)
    predicted = np.asarray(predicted_ratio, dtype=np.float64)
    if predicted.shape != sigma.shape:
        raise ValueError("predicted ratios and loads must have identical shape")
    return sigma * predicted


@dataclass
class TrainOnlyStandardizer:
    """Small explicit scaler whose fit provenance is exposed for testing."""

    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    fitted_sample_count_: int = 0

    def fit(self, training: np.ndarray) -> TrainOnlyStandardizer:
        values = np.asarray(training, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("training must be a non-empty two-dimensional array")
        self.mean_ = values.mean(axis=0)
        self.scale_ = np.sqrt(np.maximum(values.var(axis=0), 1e-20))
        self.fitted_sample_count_ = values.shape[0]
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("fit must be called before transform")
        return (np.asarray(values, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, training: np.ndarray) -> np.ndarray:
        return self.fit(training).transform(training)

