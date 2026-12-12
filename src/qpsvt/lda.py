"""Linear discriminant analysis as a pair problem (scikit-learn style estimator).

The LDA directions are the top generalized right singular directions of the pair
(H_b, H_w): between-class and within-class factors, with H_b^T H_b = S_b and H_w^T H_w = S_w.
No inverse of S_w is formed, so S_w may be singular (more features than samples).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .pair import Pair
from .poly import step

__all__ = ["lda_factors", "PairLDA"]


def lda_factors(X, y):
    """(H_b, H_w): rows sqrt(n_k) (m_k - m) for each class, and the centred samples X_i - m_{y_i}."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    mu = X.mean(0)
    Hb, Hw = [], []
    for c in np.unique(y):
        Xc = X[y == c]
        mc = Xc.mean(0)
        Hb.append(np.sqrt(len(Xc)) * (mc - mu))
        Hw.append(Xc - mc)
    return np.array(Hb), np.vstack(Hw)


class PairLDA:
    """LDA through the pair (H_b, H_w).

    Parameters
    ----------
    n_components : number of discriminant directions (default: classes - 1).
    method : "exact" (classical GSVD) or "qsvt" (odd step filter through a backend, then the top
        right singular vectors of the output; the quantum algorithm simulated).
    degree : polynomial degree for method="qsvt".
    """

    def __init__(self, n_components: Optional[int] = None, method: str = "exact", degree: int = 101,
                 backend: Optional[str] = None):
        self.n_components = n_components
        self.method = method
        self.degree = degree
        self.backend = backend

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        r = self.n_components or len(self.classes_) - 1
        A, B = lda_factors(X, y)
        pr = Pair(A, B)
        g = pr.gsvd()
        if self.method == "exact":
            V = pr.feature_directions(r)
        elif self.method == "qsvt":
            c_r = g.c[r - 1]
            c_next = g.c[r] if len(g.c) > r else 0.0
            gap = max(c_r - c_next, 1e-12)
            d = self.degree if self.degree % 2 else self.degree + 1
            f = step(0.5 * (c_r + c_next), max(gap / 6, 2.0 / d), d)
            F = pr.transform(f, backend=self.backend)
            V = np.linalg.qr(g.Rpinv @ np.linalg.svd(F)[2][:r].T)[0]
        else:
            raise ValueError("method must be 'exact' or 'qsvt'")
        self.directions_ = V
        Bw = B / np.sqrt(len(y))
        G = V.T @ (Bw.T @ Bw) @ V
        w, E = np.linalg.eigh(G)
        keep = w > w.max() * 1e-10
        self._T = V @ E[:, keep] / np.sqrt(w[keep])
        Y = X @ self._T
        self._means = np.array([Y[y == c].mean(0) for c in self.classes_])
        self._logprior = np.log(np.array([(y == c).mean() for c in self.classes_]))
        return self

    def transform(self, X):
        """Project onto the (whitened) discriminant subspace."""
        return np.asarray(X, dtype=float) @ self._T

    def decision_function(self, X):
        Y = self.transform(X)
        return Y @ self._means.T - 0.5 * (self._means ** 2).sum(1) + self._logprior

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
