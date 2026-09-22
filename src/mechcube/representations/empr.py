"""HDMRLib EMPR-DAS reference components and the audited batched equivalent."""

from __future__ import annotations

import numpy as np
from hdmrlib import EMPR, set_backend

from .hdmr import (
    ComponentBackend,
    HDMRPairProjector,
    _as_tensor_batch,
    _pack_component_rows,
)

_COMPONENT_KEYS = ("g_0", "g_1", "g_2", "g_3", "g_1,2", "g_1,3", "g_2,3")


def empr_components_hdmrlib(tensor: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate order-2 EMPR with HDMRLib's sample-adaptive DAS supports."""
    x = _as_tensor_batch(tensor)
    set_backend("numpy")
    rows = []
    for sample in x:
        components = EMPR(sample, order=2, supports="das").components(_COMPONENT_KEYS)
        rows.append({key: np.asarray(value) for key, value in components.items()})
    return _pack_component_rows(rows)


def empr_components_vectorized(tensor: np.ndarray) -> dict[str, np.ndarray]:
    """Batched NumPy equivalent of HDMRLib EMPR-DAS for paper-scale runs."""
    x = _as_tensor_batch(tensor)
    n1, n2, n3 = x.shape[1:]
    s1 = x.mean(axis=(2, 3), dtype=np.float64)
    s2 = x.mean(axis=(1, 3), dtype=np.float64)
    s3 = x.mean(axis=(1, 2), dtype=np.float64)
    g0 = np.einsum("nijk,ni,nj,nk->n", x, s1, s2, s3, optimize=True) / (n1 * n2 * n3)
    g1 = np.einsum("nijk,nj,nk->ni", x, s2, s3, optimize=True) / (n2 * n3) - g0[:, None] * s1
    g2 = np.einsum("nijk,ni,nk->nj", x, s1, s3, optimize=True) / (n1 * n3) - g0[:, None] * s2
    g3 = np.einsum("nijk,ni,nj->nk", x, s1, s2, optimize=True) / (n1 * n2) - g0[:, None] * s3
    g12 = (
        np.einsum("nijk,nk->nij", x, s3, optimize=True) / n3
        - g0[:, None, None] * s1[:, :, None] * s2[:, None, :]
        - g1[:, :, None] * s2[:, None, :]
        - g2[:, None, :] * s1[:, :, None]
    )
    g13 = (
        np.einsum("nijk,nj->nik", x, s2, optimize=True) / n2
        - g0[:, None, None] * s1[:, :, None] * s3[:, None, :]
        - g1[:, :, None] * s3[:, None, :]
        - g3[:, None, :] * s1[:, :, None]
    )
    g23 = (
        np.einsum("nijk,ni->njk", x, s1, optimize=True) / n1
        - g0[:, None, None] * s2[:, :, None] * s3[:, None, :]
        - g2[:, :, None] * s3[:, None, :]
        - g3[:, None, :] * s2[:, :, None]
    )
    return {
        "main": np.concatenate((g0[:, None], g1, g2, g3), axis=1),
        "g12": g12.reshape(len(x), -1),
        "g13": g13.reshape(len(x), -1),
        "g23": g23.reshape(len(x), -1),
    }


def empr_components(
    tensor: np.ndarray,
    *,
    backend: ComponentBackend = "hdmrlib",
) -> dict[str, np.ndarray]:
    """Return EMPR-DAS components using the direct or vectorized backend."""
    if backend == "hdmrlib":
        return empr_components_hdmrlib(tensor)
    if backend == "vectorized":
        return empr_components_vectorized(tensor)
    raise ValueError("backend must be 'hdmrlib' or 'vectorized'")


class EMPRPairProjector(HDMRPairProjector):
    """The same 28+212 policy as HDMR, using per-sample DAS components."""

    def _components(self, values: np.ndarray) -> dict[str, np.ndarray]:
        return empr_components(values, backend=self.component_backend)
