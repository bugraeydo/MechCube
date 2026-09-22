"""Training-only HOSVD coordinates used for Tucker-120 and Tucker-240."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tensorly.tenalg import multi_mode_dot


@dataclass
class TrainingTucker:
    ranks: tuple[int, int, int]
    bases_: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def fit(self, training: np.ndarray) -> TrainingTucker:
        x = np.asarray(training, dtype=np.float64)
        if x.ndim != 4 or x.shape[1:] != (11, 10, 6):
            raise ValueError("expected training tensors shaped (samples, 11, 10, 6)")
        if any(rank < 1 or rank > size for rank, size in zip(self.ranks, x.shape[1:])):
            raise ValueError("invalid Tucker ranks")
        covariances = (
            np.einsum("bijk,bljk->il", x, x, optimize=True),
            np.einsum("bijk,bilk->jl", x, x, optimize=True),
            np.einsum("bijk,bijl->kl", x, x, optimize=True),
        )
        bases = []
        for covariance, rank in zip(covariances, self.ranks):
            values, vectors = np.linalg.eigh(covariance)
            bases.append(vectors[:, np.argsort(values)[::-1][:rank]])
        self.bases_ = tuple(bases)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.bases_ is None:
            raise RuntimeError("fit must be called before transform")
        x = np.asarray(values, dtype=np.float64)
        u0, u1, u2 = self.bases_
        # TensorLy performs the three mode projections. The bases are shared
        # training-only HOSVD bases, not decompositions fitted per sample.
        core = multi_mode_dot(x, (u0.T, u1.T, u2.T), modes=(1, 2, 3))
        return core.reshape(x.shape[0], -1)

    def fit_transform(self, training: np.ndarray) -> np.ndarray:
        return self.fit(training).transform(training)
