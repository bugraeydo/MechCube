"""Training-only PCA negative control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingPCA:
    components: int = 240
    mean_: np.ndarray | None = None
    basis_: np.ndarray | None = None

    def fit(self, training: np.ndarray) -> TrainingPCA:
        x = np.asarray(training, dtype=np.float64)
        if x.ndim != 2 or self.components > min(x.shape):
            raise ValueError("invalid training matrix or component count")
        self.mean_ = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mean_, full_matrices=False)
        self.basis_ = vt[: self.components].T
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.basis_ is None:
            raise RuntimeError("fit must be called before transform")
        return (np.asarray(values, dtype=np.float64) - self.mean_) @ self.basis_

