"""Estimating the generalized spectrum by quantum phase estimation (QPE) on the walk operator.

The walk W = (2P - I)(2 Pi_top - I) has eigenvalues exp(+-2i theta_i) on the invariant planes, with
cos(theta_i) = c_i and mu_i = cot(theta_i) (supplement, Lemma 3.1). QPE with t ancilla qubits on an
input state |psi> in range(M) returns theta_i with probability |<v_i|psi>|^2, to resolution ~ pi/2^t,
using 2^t - 1 controlled walk steps, each one reflection about range(M).

Everything is exact linear algebra in the invariant subspace span(range(Pi_top) + range(M)).
"""
import numpy as np
from scipy.linalg import schur

from .linalg import gsvd
from .transform import _orth


def walk_operator(A, B, normalise=True):
    """Return (W, Qt, basis_dim): the walk in coordinates of the invariant subspace, and the
    coordinates Qt of range(M)'s basis Q (so an input state Q x has coordinates Qt x)."""
    g = gsvd(A, B, normalise)
    m = g.m
    N = g.Q.shape[0]
    E = np.zeros((N, m))
    E[:m, :m] = np.eye(m)
    stackd = np.hstack([E, g.Q])
    basis = _orth(stackd)
    r = basis.shape[1]
    Et, Qt = basis.conj().T @ E, basis.conj().T @ g.Q
    Pi = Et @ Et.conj().T
    Qo = _orth(Qt)
    P = Qo @ Qo.conj().T
    W = (2 * P - np.eye(r)) @ (2 * Pi - np.eye(r))
    return W, Qt, r


def qpe_distribution(W, psi, t):
    """Exact outcome distribution of t-qubit QPE of unitary W on state psi (vector, any norm).

    Returns (phases, probs): phases 2 pi k / 2^t in (-pi, pi], and their probabilities.
    """
    psi = psi / np.linalg.norm(psi)
    T_, Z = schur(W.astype(complex), output="complex")      # W normal: T_ diagonal, Z unitary eigenbasis
    evecs = Z
    phis = np.angle(np.diag(T_))
    weights = np.abs(evecs.conj().T @ psi) ** 2
    weights /= weights.sum()
    T = 2 ** t
    ks = np.arange(T)
    grid = 2 * np.pi * ks / T
    probs = np.zeros(T)
    for phi, w in zip(phis, weights):                         # Fejer kernel, closed form
        if w < 1e-16:
            continue
        d = phi - grid
        num, den = np.sin(T * d / 2), T * np.sin(d / 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            k2 = np.where(np.abs(den) < 1e-14, 1.0, (num / den) ** 2)
        probs += w * k2
    phases = np.where(grid > np.pi, grid - 2 * np.pi, grid)
    return phases, probs / probs.sum()


def mu_from_phase(phase):
    """Map a walk eigenphase (+-2 theta) to (c, mu): theta = |phase| / 2 in [0, pi/2]."""
    theta = np.abs(phase) / 2
    c = np.cos(theta)
    with np.errstate(divide="ignore"):
        mu = np.where(np.sin(theta) > 0, c / np.sin(theta), np.inf)
    return c, mu


def spectral_weights(A, B, x, normalise=True):
    """True (c_i, weight_i) of the input state Q x over all directions of range(M).

    Directions beyond the m cosines of Q1 have c = 0 (seen only by B).
    """
    g = gsvd(A, B, normalise)
    m = g.m
    n = g.Q.shape[1]
    _, c, Wh = np.linalg.svd(g.Q[:m], full_matrices=True)
    c_full = np.zeros(n)
    c_full[: len(c)] = np.clip(c, 0, 1)
    coeff = Wh.conj() @ (g.Q.conj().T @ (g.Q @ x))
    w = np.abs(coeff) ** 2
    return c_full, w / w.sum()
