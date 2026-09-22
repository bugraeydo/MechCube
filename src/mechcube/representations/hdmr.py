"""HDMRLib reference components and the audited batched equivalent."""

from __future__ import annotations

from typing import Literal

import numpy as np
from hdmrlib import HDMR, set_backend

ComponentBackend = Literal["hdmrlib", "vectorized"]
_COMPONENT_KEYS = ("g_0", "g_1", "g_2", "g_3", "g_1,2", "g_1,3", "g_2,3")


def _as_tensor_batch(tensor: np.ndarray) -> np.ndarray:
    x = np.asarray(tensor, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (11, 10, 6):
        raise ValueError("expected tensors shaped (samples, 11, 10, 6)")
    return x


def _pack_component_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    main = np.stack(
        [
            np.concatenate(
                (
                    np.atleast_1d(row["g_0"]),
                    np.ravel(row["g_1"]),
                    np.ravel(row["g_2"]),
                    np.ravel(row["g_3"]),
                )
            )
            for row in rows
        ]
    )
    return {
        "main": main,
        "g12": np.stack([np.ravel(row["g_1,2"]) for row in rows]),
        "g13": np.stack([np.ravel(row["g_1,3"]) for row in rows]),
        "g23": np.stack([np.ravel(row["g_2,3"]) for row in rows]),
    }


def hdmr_components_hdmrlib(tensor: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate the paper's order-2 HDMR definition through HDMRLib 1.0.0."""
    x = _as_tensor_batch(tensor)
    set_backend("numpy")
    rows = []
    for sample in x:
        components = HDMR(
            sample,
            order=2,
            weight="average",
            supports="ones",
        ).components(_COMPONENT_KEYS)
        rows.append({key: np.asarray(value) for key, value in components.items()})
    return _pack_component_rows(rows)


def hdmr_components_vectorized(tensor: np.ndarray) -> dict[str, np.ndarray]:
    """Batched NumPy equivalent of the HDMRLib call used for paper-scale runs.

    The exact formula was validated against ``HDMR(..., weight='average',
    supports='ones')`` on the audit samples recorded under
    ``revision_experiments``. It is retained because constructing one HDMRLib
    object per sample is unnecessarily slow for 122,339 tensors.
    """
    x = _as_tensor_batch(tensor)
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


def hdmr_components(
    tensor: np.ndarray,
    *,
    backend: ComponentBackend = "hdmrlib",
) -> dict[str, np.ndarray]:
    """Return HDMR components using the direct or audited vectorized backend."""
    if backend == "hdmrlib":
        return hdmr_components_hdmrlib(tensor)
    if backend == "vectorized":
        return hdmr_components_vectorized(tensor)
    raise ValueError("backend must be 'hdmrlib' or 'vectorized'")


class HDMRPairProjector:
    """Fit branchwise training PCA and retain 28 + 212 coordinates."""

    def __init__(
        self,
        pair_coordinates: int = 212,
        component_backend: ComponentBackend = "vectorized",
    ):
        self.pair_coordinates = pair_coordinates
        self.component_backend = component_backend
        self.means_: dict[str, np.ndarray] = {}
        self.scales_: dict[str, np.ndarray] = {}
        self.bases_: dict[str, np.ndarray] = {}
        self.order_: list[tuple[str, int]] = []

    def _components(self, values: np.ndarray) -> dict[str, np.ndarray]:
        return hdmr_components(values, backend=self.component_backend)

    def _fit_parts(self, parts: dict[str, np.ndarray]) -> None:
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

    def fit(self, training: np.ndarray) -> HDMRPairProjector:
        self._fit_parts(self._components(training))
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self.order_:
            raise RuntimeError("fit must be called before transform")
        parts = self._components(values)
        main = (parts["main"] - self.means_["main"]) / self.scales_["main"]
        projections = {
            name: ((parts[name] - self.means_[name]) / self.scales_[name]) @ self.bases_[name]
            for name in self.bases_
        }
        pair = np.column_stack([projections[name][:, index] for name, index in self.order_])
        return np.column_stack((main, pair))
