"""Block encodings of classical data (Lemma "Block encodings from classical data").

`kp_block_encoding` builds the two isometries of the Kerenidis-Prakash data
structure (GSLW Lemma 50, part 2) and returns U_R^* U_L, whose top block is
A / ||A||_F. `pair_from_data` rescales A and B to one common normalisation,
which keeps the generalized singular values of the pair.
"""
import numpy as np


def kp_block_encoding(A):
    """Return (E, F) with E = U_R^* U_L = A / ||A||_F, F = ||A||_F."""
    A = np.asarray(A)
    m, n = A.shape
    F = np.linalg.norm(A)
    rn = np.linalg.norm(A, axis=1)
    UR = np.zeros((m * n, m), dtype=complex)  # |i>|0> -> |i>|a_i/||a_i||>
    for i in range(m):
        UR[i * n:(i + 1) * n, i] = A[i].conj() / rn[i] if rn[i] > 0 else np.eye(n)[0]
    UL = np.zeros((m * n, n), dtype=complex)  # |0>|j> -> sum_i ||a_i||/F |i>|j>
    for j in range(n):
        UL[np.arange(m) * n + j, j] = rn / F
    return UR.conj().T @ UL, F


def pair_from_data(A, B):
    """Encode A and B with the common normalisation alpha = max(||A||_F, ||B||_F).

    Returns (A/alpha, B/alpha, alpha, kappa) where kappa = sqrt(2) alpha / sigma_min^+(M)
    is the parameter that Theorem 1 then uses.
    """
    EA, FA = kp_block_encoding(A)
    EB, FB = kp_block_encoding(B)
    alpha = max(FA, FB)
    s = np.linalg.svd(np.vstack([A, B]), compute_uv=False)
    s = s[s > 1e-10 * s[0]]
    return EA * FA / alpha, EB * FB / alpha, alpha, np.sqrt(2) * alpha / s[-1]


def kappa_F(A, B, rtol=1e-10):
    """Frobenius condition number ||M||_F / sigma_min^+(M) of M = [A; B]."""
    M = np.vstack([A, B])
    s = np.linalg.svd(M, compute_uv=False)
    s = s[s > rtol * s[0]]
    return np.linalg.norm(M) / s[-1]
