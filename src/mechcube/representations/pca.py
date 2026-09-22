"""Training-only PCA negative control implemented with scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class TrainingPCA:
    components: int = 240
    model_: PCA | None = None

    @property
    def mean_(self) -> np.ndarray | None:
        return None if self.model_ is None else self.model_.mean_

    @property
    def basis_(self) -> np.ndarray | None:
        return None if self.model_ is None else self.model_.components_.T

    def fit(self, training: np.ndarray) -> TrainingPCA:
        x = np.asarray(training, dtype=np.float64)
        if x.ndim != 2 or self.components > min(x.shape):
            raise ValueError("invalid training matrix or component count")
        self.model_ = PCA(n_components=self.components, svd_solver="full")
        self.model_.fit(x)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("fit must be called before transform")
        return self.model_.transform(np.asarray(values, dtype=np.float64))
