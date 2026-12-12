"""The :class:`Pair` object: a matrix pair (A, B) with the same number of columns.

A ``Pair`` is to qpsvt what a tensor is to PyTorch: the thing every operation takes. It caches
the classical GSVD, exposes the generalized singular values and the conditioning parameter
kappa_M, and runs pair transformations on any backend::

    import qpsvt
    pair = qpsvt.Pair(A, B)
    pair.kappa                     # effective condition number of [A; B]
    pair.mu                        # generalized singular values (inf where B does not see a direction)
    out = pair.transform(qpsvt.poly.erf(3.0, 21))          # U f(C) W*
"""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from . import backends as _backends
from .linalg import GSVD, feature_directions, gsvd, kappa_M, projectors, stack
from .poly import Polynomial, from_function

__all__ = ["Pair", "pair", "as_polynomial", "psd_power"]


def psd_power(X, p: float, tol: float = 1e-12) -> np.ndarray:
    """X^p for a Hermitian PSD matrix, with eigenvalues below tol * max set to 0 (pseudo-power for p < 0)."""
    X = np.asarray(X)
    w, V = np.linalg.eigh((X + X.conj().T) / 2)
    w = np.where(w > tol * max(w.max(), 0.0), w, 0.0)
    with np.errstate(divide="ignore"):
        wp = np.where(w > 0, np.abs(w) ** p, 0.0)
    return (V * wp) @ V.conj().T


def as_polynomial(f: Union[Polynomial, Callable], degree: Optional[int] = None) -> Polynomial:
    """Accept a Polynomial, or a callable plus a degree."""
    if isinstance(f, Polynomial):
        return f
    if callable(f):
        if degree is None:
            raise ValueError("a plain function needs a degree: pass degree=...")
        return from_function(f, degree)
    raise TypeError("expected a qpsvt.poly.Polynomial or a callable")


class Pair:
    """A matrix pair (A, B): A is m x n, B is p x n. B (and A) may be singular.

    Parameters
    ----------
    A, B : array_like
        The two matrices (NumPy arrays, or anything ``np.asarray`` accepts, such as torch tensors).
    normalise : bool
        Scale M = [A; B] to spectral norm 1, as a block encoding would (default True).
        The generalized singular values do not change.
    rtol : float
        Relative cut-off for the rank of [A; B].
    inf_tol : float
        Directions with s_i below this are reported with mu_i = inf (seen by A, not by B). In double
        precision s_i of such directions comes out near 1e-8 rather than 0.
    """

    def __init__(self, A, B, normalise: bool = True, rtol: float = 1e-10, inf_tol: float = 1e-7):
        A = np.asarray(A)
        B = np.asarray(B)
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("A and B must be 2-D")
        if A.shape[1] != B.shape[1]:
            raise ValueError(f"A and B must have the same number of columns, got {A.shape} and {B.shape}")
        self.A = A
        self.B = B
        self.normalise = bool(normalise)
        self.rtol = rtol
        self.inf_tol = inf_tol
        self._gsvd: Optional[GSVD] = None

    # -------------------------------------------------------------------------- constructors
    @classmethod
    def from_states(cls, rho, sigma, **kw) -> "Pair":
        """Pair (rho^{1/2}, sigma^{1/2}) of two density matrices; mu_i^2 are the eigenvalues of
        sigma^{-1/2} rho sigma^{-1/2} on the common support, and mu = inf outside supp(sigma)."""
        return cls(psd_power(rho, 0.5), psd_power(sigma, 0.5), **kw)

    @classmethod
    def random(cls, m: int = 12, p: int = 10, n: int = 8, seed: Optional[int] = 0) -> "Pair":
        from .examples import random_pair
        return cls(*random_pair(m, p, n, seed))

    # -------------------------------------------------------------------------- shapes
    @property
    def m(self) -> int:
        return self.A.shape[0]

    @property
    def p(self) -> int:
        return self.B.shape[0]

    @property
    def n(self) -> int:
        return self.A.shape[1]

    @property
    def shape(self):
        """(m, p, n)."""
        return (self.m, self.p, self.n)

    @property
    def dtype(self):
        return np.result_type(self.A, self.B)

    # -------------------------------------------------------------------------- linear algebra
    @property
    def M(self) -> np.ndarray:
        """Stacked M = [A; B] (normalised if ``normalise``)."""
        return stack(self.A, self.B, self.normalise)[0]

    @property
    def scale(self) -> float:
        """The factor M was divided by."""
        return float(stack(self.A, self.B, self.normalise)[1])

    @property
    def kappa(self) -> float:
        """kappa_M: largest over smallest nonzero singular value of [A; B] (the only conditioning
        parameter of QPSVT; finite for singular B)."""
        return float(kappa_M(self.A, self.B, self.rtol))

    def gsvd(self) -> GSVD:
        """Classical GSVD through the CS decomposition (cached)."""
        if self._gsvd is None:
            self._gsvd = gsvd(self.A, self.B, self.normalise, self.rtol)
        return self._gsvd

    @property
    def rank(self) -> int:
        return int(self.gsvd().rank)

    @property
    def c(self) -> np.ndarray:
        """Cosines c_i of the principal angles between range(M) and the A-rows, descending."""
        return self.gsvd().c[: self._k]

    @property
    def s(self) -> np.ndarray:
        return self.gsvd().s[: self._k]

    @property
    def mu(self) -> np.ndarray:
        """Generalized singular values mu_i = c_i / s_i, descending (inf where s_i = 0)."""
        c, s = self.c, self.s
        with np.errstate(divide="ignore"):
            return np.where(s > self.inf_tol, c / np.where(s > self.inf_tol, s, 1.0), np.inf)

    @property
    def _k(self) -> int:
        g = self.gsvd()
        return min(g.m, g.rank, len(g.c))

    def generalized_singular_values(self) -> np.ndarray:
        return self.mu

    def principal_angles(self) -> np.ndarray:
        """theta_i = arccos(c_i), ascending."""
        return np.arccos(np.clip(self.c, -1.0, 1.0))

    def projectors(self):
        """(P, Pi_top): projectors onto range(M) and onto the first m coordinates of C^(m+p)."""
        P, Pi, _ = projectors(self.A, self.B, self.normalise)
        return P, Pi

    def feature_directions(self, k: int) -> np.ndarray:
        """Orthonormal basis (n x k) of the top-k generalized right singular directions in feature space."""
        return feature_directions(self.gsvd(), k)

    # -------------------------------------------------------------------------- the algorithm
    def transform(self, f: Union[Polynomial, Callable], degree: Optional[int] = None,
                  backend: Optional[str] = None) -> np.ndarray:
        """Pair transformation with polynomial f.

        odd f  -> m x n matrix  U f(C) W*
        even f -> n x n matrix  W f(C) W* on the row space of M
        """
        return _backends.run(self, as_polynomial(f, degree), backend)

    def walk(self):
        """Walk operator (2P - I)(2 Pi_top - I) in the invariant subspace; eigenphases +-2 theta_i."""
        from .spectrum import walk_operator
        return walk_operator(self.A, self.B, self.normalise)[0]

    # -------------------------------------------------------------------------- dunder
    def __repr__(self):
        try:
            k = f"{self.kappa:.4g}"
        except Exception:                                    # pragma: no cover
            k = "?"
        return f"Pair(m={self.m}, p={self.p}, n={self.n}, rank={self.rank}, kappa_M={k}, dtype={self.dtype})"

    def __iter__(self):
        """Unpack as ``A, B = pair``."""
        yield self.A
        yield self.B


def pair(A, B, **kw) -> Pair:
    """Shorthand for :class:`Pair` (like ``torch.tensor``)."""
    return Pair(A, B, **kw)
