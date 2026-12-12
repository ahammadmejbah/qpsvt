"""Divergences between two quantum states through the pair (rho^{1/2}, sigma^{1/2}).

With A = rho^{1/2}, B = sigma^{1/2} and the CS decomposition of M = [A; B]:

* mu_i^2 = c_i^2 / s_i^2 are the eigenvalues of sigma^{-1/2} rho sigma^{-1/2} on the common
  support, and mu_i = inf for directions of supp(rho) outside supp(sigma).
* D_max(rho || sigma) = 2 log max mu_i  (inf when supp(rho) is not inside supp(sigma)).
* Maximal f-divergence  Tr[sigma^{1/2} g(sigma^{-1/2} rho sigma^{-1/2}) sigma^{1/2}]
  = Tr[(rho + sigma) W h(C) W*],  h(c) = (1 - c^2) g(c^2 / (1 - c^2)).
  No inverse of rho or sigma is formed, so sigma may be singular.

Every function takes ``method="exact"`` (classical GSVD, the reference) or ``method="qsvt"``
(the even pair transformation h(C), simulated with QSP phases on a backend; ``degree`` sets the
polynomial degree, which governs the accuracy).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .pair import Pair, psd_power
from .poly import from_function

__all__ = ["dmax", "hilbert_metric", "max_f_divergence", "geometric_renyi", "geometric_renyi_quasi",
           "perspective"]


def _pair_parts(rho, sigma):
    pr = Pair.from_states(rho, sigma)
    g = pr.gsvd()
    n = pr.n
    _, c, Wh = np.linalg.svd(g.Q[: g.m], full_matrices=True)
    c_full = np.zeros(n)
    c_full[: len(c)] = np.clip(c, 0.0, 1.0)
    W = Wh.conj().T
    Prow = g.Q.conj().T @ g.Q
    weights = np.real(np.einsum("ij,jk,ki->i", W.conj().T, np.asarray(rho) + np.asarray(sigma), W))
    return pr, c_full, W, Prow, weights


def dmax(rho, sigma, tol: float = 1e-10) -> float:
    """Max-relative entropy D_max(rho || sigma) = log min{lambda : rho <= lambda sigma} (natural log).

    Returns inf when supp(rho) is not contained in supp(sigma). ``tol`` is the cut-off on 1 - c.
    """
    _, c, _, _, w = _pair_parts(rho, sigma)
    live = w > tol
    if np.any(c[live] >= 1 - tol):
        return float("inf")
    cl = c[live]
    s = np.sqrt(1 - cl ** 2)
    mu = cl / s
    return float(2 * np.log(mu.max())) if mu.max() > 0 else float("-inf")


def hilbert_metric(rho, sigma, tol: float = 1e-10) -> float:
    """Hilbert projective metric D_max(rho || sigma) + D_max(sigma || rho)."""
    return dmax(rho, sigma, tol) + dmax(sigma, rho, tol)


def _h_from_g(g: Callable, g_inf: Optional[float]):
    def h(c):
        c = np.abs(np.asarray(c, dtype=float))
        s2 = np.clip(1 - c ** 2, 0.0, None)
        out = np.empty_like(c)
        ok = s2 > 1e-14
        out[ok] = s2[ok] * g(c[ok] ** 2 / s2[ok])
        out[~ok] = np.nan if g_inf is None else g_inf
        return out
    return h


def max_f_divergence(rho, sigma, g: Callable, g_inf: Optional[float] = None, method: str = "exact",
                     degree: int = 60, backend: Optional[str] = None, tol: float = 1e-10) -> float:
    """Maximal f-divergence Tr[sigma^{1/2} g(sigma^{-1/2} rho sigma^{-1/2}) sigma^{1/2}].

    g : the function g(t) on t >= 0 (vectorised).
    g_inf : lim_{t -> inf} g(t) / t (the recession constant). Needed only when supp(rho) is not
        inside supp(sigma); if it is None there, the result is inf.
    method : "exact" or "qsvt" (even polynomial of ``degree`` in the cosines, through a backend).
    """
    pr, c, W, Prow, w = _pair_parts(rho, sigma)
    h = _h_from_g(g, g_inf)
    live = w > tol
    if g_inf is None and np.any(c[live] >= 1 - tol):
        return float("inf")
    if method == "exact":
        hc = h(np.where(c >= 1 - tol, 1.0, c))
        return float(np.sum(w * hc))
    if method == "qsvt":
        hfun = lambda x: np.nan_to_num(h(np.clip(np.abs(x), 0, 1)), nan=0.0)
        poly = from_function(hfun, degree if degree % 2 == 0 else degree + 1, parity=0, name="h")
        sup = poly.sup_norm()
        scale = 1.0 if sup < 0.999 else 0.99 / sup
        if scale != 1.0:
            poly = poly * scale
        X = pr.transform(poly, backend=backend)                         # W h(C) W* on the row space
        return float(np.real(np.trace((np.asarray(rho) + np.asarray(sigma)) @ X)) / scale)
    raise ValueError("method must be 'exact' or 'qsvt'")


def geometric_renyi_quasi(rho, sigma, alpha: float, **kw) -> float:
    """Geometric Renyi quasi-entropy  Q^_alpha = Tr[sigma (sigma^{-1/2} rho sigma^{-1/2})^alpha], 0 < alpha < 1."""
    if not 0 < alpha < 1:
        raise ValueError("this estimator covers 0 < alpha < 1")
    return max_f_divergence(rho, sigma, lambda t: np.clip(t, 0, None) ** alpha, g_inf=0.0, **kw)


def geometric_renyi(rho, sigma, alpha: float, **kw) -> float:
    """Geometric Renyi divergence D^_alpha = log(Q^_alpha) / (alpha - 1), 0 < alpha < 1 (natural log)."""
    return float(np.log(geometric_renyi_quasi(rho, sigma, alpha, **kw)) / (alpha - 1))


def perspective(rho, sigma, g: Callable) -> float:
    """Direct formula Tr[sigma^{1/2} g(sigma^{-1/2} rho sigma^{-1/2}) sigma^{1/2}] (needs full-rank sigma).

    Classical cross-check for :func:`max_f_divergence`; it inverts sigma.
    """
    sh, si = psd_power(sigma, 0.5), psd_power(sigma, -0.5)
    w, V = np.linalg.eigh(si @ rho @ si)
    return float(np.trace(sh @ (V * g(w)) @ V.conj().T @ sh).real)
