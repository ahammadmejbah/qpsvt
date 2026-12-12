"""Robustness theorem: inexact block encodings with ||M~ - M|| = eta <= 1/(4 kappa_M)."""
import numpy as np
from numpy.polynomial import chebyshev as C


def _parts(M, r):
    U, s, Vh = np.linalg.svd(M)
    Ur, Vr = U[:, :r], Vh[:r].conj().T
    return Ur @ Ur.conj().T, Ur @ Vr.conj().T


def _seq(P, m, d):
    N = P.shape[0]
    Pi = np.zeros((N, N)); Pi[:m, :m] = np.eye(m)
    U, s, Vh = np.linalg.svd(Pi @ P)
    f = C.chebval(s, [0] * d + [1])
    if d % 2:
        return (U * f) @ Vh
    V = Vh.conj().T
    return P @ (V * f) @ V.conj().T @ P


def test_robustness_bounds():
    rng = np.random.default_rng(7)
    for trial in range(120):
        n = rng.integers(3, 7); m = rng.integers(1, 5); p = rng.integers(1, 5)
        A = rng.standard_normal((m, n)); B = rng.standard_normal((p, n))
        if trial % 3 == 0:
            A[:, 0] = 0; B[:, 0] = 0          # common kernel
        if trial % 3 == 1:
            B[:, :2] = 0                      # singular B
        M = np.vstack([A, B]) / np.sqrt(2)
        M /= np.linalg.norm(M, 2)
        s = np.linalg.svd(M, compute_uv=False)
        r = int((s > 1e-10).sum()); kap = 1 / s[r - 1]
        E = rng.standard_normal(M.shape)
        E *= rng.uniform(0.01, 1.0) / (4 * kap) / np.linalg.norm(E, 2)
        Mt = M + E
        eta = np.linalg.norm(E, 2)
        P, Q = _parts(M, r); Pt, Qt = _parts(Mt, r)
        assert np.linalg.norm(Pt - P, 2) <= 4 / 3 * kap * eta + 1e-12
        assert np.linalg.norm(Qt - Q, 2) <= 8 / 3 * kap * eta + 1e-12
        for d in [1, 2, 3, 6, 15]:
            F, Ft = _seq(P, m, d), _seq(Pt, m, d)
            out = (Ft @ Qt)[:m] if d % 2 else Qt.conj().T @ Ft @ Qt
            ref = (F @ Q)[:m] if d % 2 else Q.conj().T @ F @ Q
            assert np.linalg.norm(out - ref, 2) <= 4 / 3 * (d + 4) * kap * eta + 1e-12


def test_robustness_tight_on_hard_instance():
    for kap in [3, 10, 30]:
        b = (kap ** 2 - 1) ** -0.5
        nu = np.sqrt(1 + b * b)
        for d in [5, 21]:
            eta = 1 / (kap * d)               # d kappa eta = 1
            c = lambda sig: sig / np.sqrt(sig ** 2 + b ** 2)
            gap = abs(C.chebval(c(eta * nu), [0] * d + [1]) - C.chebval(c(0.0), [0] * d + [1]))
            assert gap >= np.sqrt(2) / np.pi * d * kap * eta - 1e-12
