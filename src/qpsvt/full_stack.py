"""End-to-end operator simulation of QPSVT built from a block encoding of M.

Layers (all simulated as exact operators on the full register, no shortcuts):
  1. Block encoding U_X of X = Mhat^dagger, where Mhat = [M | 0] is M padded to N x N
     (unitary dilation, one ancilla qubit).
  2. Even QSVT on U_X with a threshold polynomial q, q(0) ~ -1, q(x) ~ +1 for |x| >= sigma_min(M),
     plus one LCU qubit for the real part: a unitary W on (2 ancillas + system) whose block with
     both ancillas in |0> is ~ q(Mhat Mhat^dagger) ~ 2P - I.
  3. Controlled projector NOT built from W:  C~_P = X_a H_a (|0><0|_a (x) I + |1><1|_a (x) W) H_a.
  4. The two-projector sequence (alternating phases about Pi_top and range(M)) with one more LCU
     qubit for its real part, exactly as in circuit.py, but with C~_P in place of the exact oracle.

Register order in the tensor products below (big-endian): lcu_out, a, w_lcu, w_be, system.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.special import erf, erfcinv

from .linalg import projectors
from .qsp import solve_phases, wx_to_reflection

I2 = np.eye(2)
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]])
P0 = np.diag([1.0, 0.0])
P1 = np.diag([0.0, 1.0])


def _kron(*ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


def _psd_sqrt(Y):
    w, V = np.linalg.eigh((Y + Y.conj().T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def dilation(Xm):
    """Unitary [[X, sqrt(I - X X*)], [sqrt(I - X* X), -X*]] with X in the top-left block (||X|| <= 1)."""
    S = Xm.shape[0]
    I = np.eye(S)
    return np.block([[Xm, _psd_sqrt(I - Xm @ Xm.conj().T)],
                     [_psd_sqrt(I - Xm.conj().T @ Xm), -Xm.conj().T]])


def _qsvt_sequence(U, psi):
    """Product over j of exp(i psi_j (2 Pi - I)) U^{+/-}, Pi = |0><0|_anc (x) I, U alternating with U^dagger.

    Matches the reflection convention prod_j (e^{i psi_j Z} R(x)): for a 1x1 block U = R(x).
    """
    D = U.shape[0]
    S = D // 2
    Z_anc = np.diag(np.concatenate([np.ones(S), -np.ones(S)]))
    O = np.eye(D, dtype=complex)
    for j, p in enumerate(psi):
        ph = np.diag(np.exp(1j * p * np.diag(Z_anc)))
        Uj = U.conj().T if (len(psi) - 1 - j) % 2 else U   # the rightmost factor uses U
        O = O @ ph @ Uj
    return O


def threshold_polynomial(smin, eps=1e-6, scale=1 - 1e-3, max_degree=4000):
    """Even polynomial q (Chebyshev coefficients) with q(0) ~ -scale and q ~ +scale on [smin, 1]."""
    theta = smin / 2
    k = 2 * erfcinv(eps) / smin
    g = lambda x: scale * erf(k * (np.abs(x) - theta))
    xg = np.linspace(-1, 1, 20001)
    mask = (np.abs(xg) >= smin) | (np.abs(xg) <= 1e-12)
    for D in range(2, max_degree, 2):
        cf = C.chebinterpolate(g, D)
        cf[1::2] = 0
        pv = C.chebval(xg, cf)
        if np.max(np.abs(pv[mask] - g(xg[mask]))) < eps and np.max(np.abs(pv)) < 1:
            return cf, D
    raise RuntimeError("no threshold polynomial found")


def reflection_unitary(M, eps=1e-6, scale=1 - 1e-3):
    """Unitary W on (w_lcu, w_be, system) whose block (ancillas |00>) approximates 2P - I.

    Returns (W, info) with info: degree, block error ||block - (2P - I)||, leakage bound.
    """
    N, n = M.shape
    Mhat = np.zeros((N, N), dtype=complex)
    Mhat[:, :n] = M
    U = dilation(Mhat.conj().T)                       # block-encodes Mhat^dagger
    _sv = np.linalg.svd(M, compute_uv=False)
    smin = _sv[_sv > _sv[0] * 1e-10][-1]          # smallest nonzero singular value
    cf, D = threshold_polynomial(smin, eps, scale)
    phases, fit = solve_phases(cf, D)
    psi, psic = wx_to_reflection(phases), wx_to_reflection(-phases)
    O1, O2 = _qsvt_sequence(U, psi), _qsvt_sequence(U, psic)
    D2 = O1.shape[0]
    # LCU qubit (high) over the QSVT register: H, controlled O1 / O2, H
    W = _kron(H, np.eye(D2)) @ (np.kron(P0, O1) + np.kron(P1, O2)) @ _kron(H, np.eye(D2))
    block = W[:N, :N]
    Uf = np.linalg.svd(M, full_matrices=True)[0]
    rk = int(np.sum(_sv > _sv[0] * 1e-10))
    R = 2 * Uf[:, :rk] @ Uf[:, :rk].conj().T - np.eye(N)
    err = np.linalg.norm(block - R, 2)
    return W, {"degree": D, "block_error": err, "phase_fit": fit,
               "leakage_bound": np.sqrt(max(0.0, 1 - (1 - err) ** 2))}


def full_stack_block(A, B, f, degree, eps=1e-6, scale=1 - 1e-3):
    """Run the whole stack and return (block Pi_top O P on the system, info)."""
    P, Pi, M = projectors(A, B)
    m = np.asarray(A).shape[0]
    N = M.shape[0]
    Wref, rinfo = reflection_unitary(M, eps, scale)
    dw = Wref.shape[0] // N                          # 4: two ancilla qubits of W
    Iw = np.eye(dw)
    Isys = np.eye(N)
    # controlled projector NOT on (a, w, sys): X_a H_a cW H_a
    cW = np.kron(P0, np.eye(dw * N)) + np.kron(P1, Wref)
    Ha = np.kron(H, np.eye(dw * N))
    Xa = np.kron(X, np.eye(dw * N))
    CP = Xa @ Ha @ cW @ Ha
    CP_dag = CP.conj().T
    R_top = 2 * Pi - Isys

    phases, _ = solve_phases(f, degree)
    psi, psic = wx_to_reflection(phases), wx_to_reflection(-phases)

    def branch(ps):
        dim = 2 * dw * N
        O = np.eye(dim, dtype=complex)
        for j, p in enumerate(ps):
            if j % 2 == 0:       # about Pi_top: exact and free
                G = np.kron(np.eye(2 * dw), np.cos(p) * Isys + 1j * np.sin(p) * R_top)
            else:                # about range(M): C~_P, RZ(2 psi) on a, C~_P^dagger
                RZ = np.kron(np.diag([np.exp(-1j * p), np.exp(1j * p)]), np.eye(dw * N))
                G = CP_dag @ RZ @ CP
            O = O @ G
        return O

    O = 0.5 * (branch(psi) + branch(psic))           # outer LCU, post-selected on |0>
    sysblock = O[:N, :N]                              # a = 0, w ancillas = 00
    return (Pi @ sysblock @ P)[:m], {"reflection": rinfo, "phases": phases}
