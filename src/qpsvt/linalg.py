"""Classical linear algebra for QPSVT: stacking, the GSVD via the CS decomposition,
and the two projectors whose product carries the generalized singular values.

Notation (as in the paper):
    M = [A; B] (normalised so that ||M|| = 1),  R = (M* M)^{1/2},  Q = M R^{-1} = [Q1; Q2]
    Q1 = U C W*,  Q2 = V S W*,  C^2 + S^2 = I,  mu_i = c_i / s_i
    P = Q Q* (projector onto range(M)),  Pi_top = I_m (+) 0_p
"""
from dataclasses import dataclass

import numpy as np


def stack(A, B, normalise=True):
    """Return M = [A; B], scaled so that ||M||_2 = 1 if normalise is True, and the scale used."""
    A = np.asarray(A)
    B = np.asarray(B)
    if A.shape[1] != B.shape[1]:
        raise ValueError("A and B must have the same number of columns")
    M = np.vstack([A, B])
    scale = np.linalg.norm(M, 2) if normalise else 1.0
    return M / scale, scale


def kappa_M(A, B, rtol=1e-10):
    """Effective condition number of [A; B]: largest over smallest NONZERO singular value.

    This is the only conditioning parameter of QPSVT. It is finite even when [A; B] is
    rank-deficient, because the algorithm only uses the projector onto range([A; B]).
    """
    sv = np.linalg.svd(np.vstack([A, B]), compute_uv=False)
    nz = sv[sv > sv[0] * rtol]
    return nz[0] / nz[-1]


@dataclass
class GSVD:
    """GSVD of a pair through the CS decomposition of Q = M (M* M)^{+1/2}."""
    c: np.ndarray        # cosines, descending
    s: np.ndarray        # sines, s = sqrt(1 - c^2)
    mu: np.ndarray       # generalized singular values c/s (inf where s = 0)
    U: np.ndarray        # left singular vectors of Q1
    W: np.ndarray        # right singular vectors (n x k)
    Q: np.ndarray        # partial isometry M (M* M)^{+1/2}, shape (m+p) x n; an isometry if rank = n
    m: int               # rows of A
    rank: int            # rank of [A; B]
    Rpinv: np.ndarray    # (M* M)^{+1/2}: maps W to generalized right singular directions in feature space


def gsvd(A, B, normalise=True, rtol=1e-10):
    """Reference GSVD of (A, B), also for rank-deficient [A; B].

    Directions in the null space of [A; B] are seen by neither matrix and are left out
    of the meaningful part: only the first min(m, rank) cosines carry information.
    """
    M, _ = stack(A, B, normalise)
    m = np.asarray(A).shape[0]
    Um, sv, Vh = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(sv > sv[0] * rtol))
    Ur, Vr = Um[:, :r], Vh[:r].conj().T
    Q = Ur @ Vr.conj().T
    Rpinv = (Vr / sv[:r]) @ Vr.conj().T
    U, c, Wh = np.linalg.svd(Q[:m], full_matrices=False)
    c = np.clip(c, 0.0, 1.0)
    s = np.sqrt(np.clip(1.0 - c ** 2, 0.0, None))
    with np.errstate(divide="ignore"):
        mu = np.where(s > 0, c / np.where(s > 0, s, 1.0), np.inf)
    return GSVD(c=c, s=s, mu=mu, U=U, W=Wh.conj().T, Q=Q, m=m, rank=r, Rpinv=Rpinv)


def feature_directions(g, k):
    """Orthonormal basis of the top-k generalized right singular directions in feature space."""
    return np.linalg.qr(g.Rpinv @ g.W[:, :k])[0]


def projectors(A, B, normalise=True):
    """Return (P, Pi_top, M): P projects onto range(M) in C^(m+p); Pi_top onto the first m coordinates."""
    M, _ = stack(A, B, normalise)
    m = np.asarray(A).shape[0]
    N, n = M.shape
    Uf, sv, _ = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(sv > sv[0] * 1e-10))
    P = Uf[:, :r] @ Uf[:, :r].conj().T
    Pi = np.zeros((N, N))
    Pi[:m, :m] = np.eye(m)
    return P, Pi, M


def c_from_projectors(P, Pi, n):
    """Singular values of Pi_top P (the cosines c_i), descending, first n of them."""
    return np.sort(np.linalg.svd(Pi @ P, compute_uv=False))[::-1][:n]
