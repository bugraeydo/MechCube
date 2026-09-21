"""Controlled uniform-average, ones-support, order-2 HDMR representation."""

from __future__ import annotations

import numpy as np


def hdmr_components(tensor: np.ndarray) -> dict[str, np.ndarray]:
    x = np.asarray(tensor, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (11, 10, 6):
        raise ValueError("expected tensors shaped (samples, 11, 10, 6)")
    g0 = x.mean(axis=(1, 2, 3), dtype=np.float64)
    g1 = x.mean(axis=(2, 3), dtype=np.float64) - g0[:, None]
    g2 = x.mean(axis=(1, 3), dtype=np.float64) - g0[:, None]
    g3 = x.mean(axis=(1, 2), dtype=np.float64) - g0[:, None]
    g12 = x.mean(axis=3) - g0[:, None, None] - g1[:, :, None] - g2[:, None, :]
    g13 = x.mean(axis=2) - g0[:, None, None] - g1[:, :, None] - g3[:, None, :]
    g23 = x.mean(axis=1) - g0[:, None, None] - g2[:, :, None] - g3[:, None, :]
    return {
        "main": np.concatenate((g0[:, None], g1, g2, g3), axis=1),
        "g12": g12.reshape(len(x), -1),
        "g13": g13.reshape(len(x), -1),
        "g23": g23.reshape(len(x), -1),
    }


class HDMRPairProjector:
    """Fit branchwise training PCA and retain 28 + 212 coordinates."""

    def __init__(self, pair_coordinates: int = 212):
        self.pair_coordinates = pair_coordinates
        self.means_: dict[str, np.ndarray] = {}
        self.scales_: dict[str, np.ndarray] = {}
        self.bases_: dict[str, np.ndarray] = {}
        self.order_: list[tuple[str, int]] = []

    def fit(self, training: np.ndarray) -> HDMRPairProjector:
        parts = hdmr_components(training)
        eigenvalues = {}
        for name, values in parts.items():
            self.means_[name] = values.mean(axis=0)
            self.scales_[name] = np.sqrt(np.maximum(values.var(axis=0), 1e-20))
            if name != "main":
                z = (values - self.means_[name]) / self.scales_[name]
                vals, vecs = np.linalg.eigh(z.T @ z)
                order = np.argsort(vals)[::-1]
                eigenvalues[name] = vals[order]
                self.bases_[name] = vecs[:, order]
        candidates = [
            (float(value), name, index)
            for name, values in eigenvalues.items()
            for index, value in enumerate(values)
        ]
        candidates.sort(reverse=True)
        self.order_ = [(name, index) for _, name, index in candidates[: self.pair_coordinates]]
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self.order_:
            raise RuntimeError("fit must be called before transform")
        parts = hdmr_components(values)
        main = (parts["main"] - self.means_["main"]) / self.scales_["main"]
        projections = {
            name: ((parts[name] - self.means_[name]) / self.scales_[name]) @ self.bases_[name]
            for name in self.bases_
        }
        pair = np.column_stack([projections[name][:, index] for name, index in self.order_])
        return np.column_stack((main, pair))

