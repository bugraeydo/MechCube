"""Controlled sample-adaptive DAS EMPR representation."""

from __future__ import annotations

import numpy as np

from .hdmr import HDMRPairProjector


def empr_components(tensor: np.ndarray) -> dict[str, np.ndarray]:
    x = np.asarray(tensor, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:] != (11, 10, 6):
        raise ValueError("expected tensors shaped (samples, 11, 10, 6)")
    n1, n2, n3 = x.shape[1:]
    s1 = x.mean(axis=(2, 3), dtype=np.float64)
    s2 = x.mean(axis=(1, 3), dtype=np.float64)
    s3 = x.mean(axis=(1, 2), dtype=np.float64)
    g0 = np.einsum("nijk,ni,nj,nk->n", x, s1, s2, s3, optimize=True) / (n1*n2*n3)
    g1 = np.einsum("nijk,nj,nk->ni", x, s2, s3, optimize=True)/(n2*n3) - g0[:,None]*s1
    g2 = np.einsum("nijk,ni,nk->nj", x, s1, s3, optimize=True)/(n1*n3) - g0[:,None]*s2
    g3 = np.einsum("nijk,ni,nj->nk", x, s1, s2, optimize=True)/(n1*n2) - g0[:,None]*s3
    g12 = (np.einsum("nijk,nk->nij", x, s3, optimize=True)/n3
           - g0[:,None,None]*s1[:,:,None]*s2[:,None,:]
           - g1[:,:,None]*s2[:,None,:] - g2[:,None,:]*s1[:,:,None])
    g13 = (np.einsum("nijk,nj->nik", x, s2, optimize=True)/n2
           - g0[:,None,None]*s1[:,:,None]*s3[:,None,:]
           - g1[:,:,None]*s3[:,None,:] - g3[:,None,:]*s1[:,:,None])
    g23 = (np.einsum("nijk,ni->njk", x, s1, optimize=True)/n1
           - g0[:,None,None]*s2[:,:,None]*s3[:,None,:]
           - g2[:,:,None]*s3[:,None,:] - g3[:,None,:]*s2[:,:,None])
    return {
        "main": np.concatenate((g0[:,None], g1, g2, g3), axis=1),
        "g12": g12.reshape(len(x), -1), "g13": g13.reshape(len(x), -1),
        "g23": g23.reshape(len(x), -1),
    }


class EMPRPairProjector(HDMRPairProjector):
    """The same 28+212 policy as HDMR, using per-sample DAS components."""

    def fit(self, training: np.ndarray) -> EMPRPairProjector:
        self._fit_parts(empr_components(training))
        return self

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
        candidates = [(float(v), n, i) for n, a in eigenvalues.items() for i, v in enumerate(a)]
        candidates.sort(reverse=True)
        self.order_ = [(name, index) for _, name, index in candidates[:self.pair_coordinates]]

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not self.order_:
            raise RuntimeError("fit must be called before transform")
        parts = empr_components(values)
        main = (parts["main"] - self.means_["main"]) / self.scales_["main"]
        projections = {
            name: ((parts[name] - self.means_[name]) / self.scales_[name]) @ self.bases_[name]
            for name in self.bases_
        }
        pair = np.column_stack([projections[name][:, index] for name, index in self.order_])
        return np.column_stack((main, pair))

