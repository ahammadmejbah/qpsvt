"""Matrix-level QPSVT and baselines.

qpsvt_exact            reference U f(C) W* from the classical GSVD
qpsvt_two_projector    the proposed algorithm: alternating phase-reflections about Pi_top and range(M);
                       returns the block Pi_top * O * P, which equals f(Pi_top P) = U f(C) W* Q*
reflection_polynomial  2P - I built from an even polynomial in M (what a quantum computer would do),
                       with the degree needed for a target error
naive_qpsvt            the naive pipeline (form Q1 = A R^{-1}, then QSVT on Q1), matrix level
stacked_tikhonov       the QSVT-only baseline for general-form Tikhonov, x = K_lambda^+ [b; 0]

All of these are exact matrix computations, not circuit simulations.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.special import erf, erfcinv

from .linalg import gsvd, projectors, stack
from .qsp import solve_phases, wx_to_reflection


# ----------------------------------------------------------------------------- reference
def qpsvt_exact(A, B, f, normalise=True):
    """Reference pair transformation U f(C) W* (an m x n matrix) for odd f."""
    g = gsvd(A, B, normalise)
    return (g.U * f(g.c)) @ g.W.conj().T


# ----------------------------------------------------------------------------- reflections
def _phase_reflection(psi, R):
    """exp(i psi R) for a reflection R (R^2 = I): cos(psi) I + i sin(psi) R."""
    return np.cos(psi) * np.eye(R.shape[0]) + 1j * np.sin(psi) * R


def _sequence(psi, R_top, R_P):
    """Product over j = 1..d of exp(i psi_j R_j), alternating R_top, R_P, R_top, ... (odd d)."""
    N = R_top.shape[0]
    O = np.eye(N, dtype=complex)
    for j, p in enumerate(psi):
        O = O @ _phase_reflection(p, R_top if j % 2 == 0 else R_P)
    return O


def reflection_polynomial(M, eps=1e-6, max_degree=20000):
    """Build an approximation of 2P - I (P = projector onto range(M)) from an even polynomial in M.

    Returns (R_approx, degree, error), error = ||R_approx - (2P - I)||_2.
    The degree grows linearly in kappa(M) (about 36.5 kappa at eps = 1e-6 in our tests).
    """
    N, n = M.shape
    Uf, sv, _ = np.linalg.svd(M, full_matrices=True)
    rank = int(np.sum(sv > sv[0] * 1e-10))
    smin = sv[rank - 1]                              # smallest NONZERO singular value
    theta = smin / 2
    k = 2 * erfcinv(eps) / smin
    step = lambda x: 0.5 * (1 + erf(k * (np.abs(x) - theta)))
    xg = np.linspace(-1, 1, 20001)
    mask = (np.abs(xg) >= smin) | (np.abs(xg) <= 1e-12)
    target = (np.abs(xg[mask]) >= smin).astype(float)
    for D in range(2, max_degree, 2):
        cf = C.chebinterpolate(step, D)
        pv = C.chebval(xg, cf)
        if np.max(np.abs(pv[mask] - target)) < 10 * eps and np.max(np.abs(pv)) <= 1 + 10 * eps:
            break
    else:
        raise RuntimeError("no polynomial found below max_degree")
    full_sv = np.zeros(N)
    full_sv[:n] = sv
    P_approx = (Uf * C.chebval(full_sv, cf)) @ Uf.conj().T
    R_approx = 2 * P_approx - np.eye(N)
    R_exact = 2 * (Uf[:, :rank] @ Uf[:, :rank].conj().T) - np.eye(N)
    return R_approx, D, np.linalg.norm(R_approx - R_exact, 2)


# ----------------------------------------------------------------------------- the algorithm
def qpsvt_two_projector(A, B, f=None, degree=None, phases=None, R_P=None, normalise=True):
    """Proposed QPSVT: QSVT for the projector pair (Pi_top, P), at matrix level.

    Give either (f, degree) with f odd and |f| < 1, or Wx `phases` directly.
    R_P: optional approximate reflection about range(M) (default: exact 2P - I).
    Returns (block, info): block = Pi_top O P restricted to rows 0..m-1, an m x (m+p) matrix
    equal to U f(C) W* Q*; info holds the phases and the phase-fit error.
    """
    P, Pi, M = projectors(A, B, normalise)
    m = np.asarray(A).shape[0]
    N = M.shape[0]
    fit_err = 0.0
    if phases is None:
        if f is None or degree is None:
            raise ValueError("give (f, degree) or phases")
        if degree % 2 == 0:
            raise ValueError("this routine implements odd degree (odd f)")
        phases, fit_err = solve_phases(f, degree)
    phases = np.asarray(phases)
    R_top = 2 * Pi - np.eye(N)
    if R_P is None:
        R_P = 2 * P - np.eye(N)
    psi = wx_to_reflection(phases)
    psi_conj = wx_to_reflection(-phases)            # gives the complex conjugate polynomial
    O = 0.5 * (_sequence(psi, R_top, R_P) + _sequence(psi_conj, R_top, R_P))  # real part
    block = (Pi @ O @ P)[:m]
    return block.real if np.isrealobj(M) else block, {"phases": phases, "fit_error": fit_err}


def _orth(X, rtol=1e-10):
    """Orthonormal basis of range(X) from an SVD. Unlike QR without pivoting, this is correct when
    the columns of X are linearly dependent (for example Q with rank-deficient [A; B])."""
    U, sv, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, :int(np.sum(sv > sv[0] * rtol))]


def qpsvt_two_projector_reduced(A, B, f=None, degree=None, phases=None, normalise=True):
    """Same output as qpsvt_two_projector followed by map_back (U f(C) W*, m x n), but simulated
    exactly in the invariant subspace span(range(Pi_top) + range(M)), of dimension <= m + n.

    Both reflections act as -I on the orthogonal complement of that subspace, so the restriction
    is exact; this makes data sets with many rows in B (m + p >> n) cheap to simulate.
    """
    g = gsvd(A, B, normalise)
    m = g.m
    N, n = g.Q.shape
    E = np.zeros((N, m))
    E[:m, :m] = np.eye(m)
    basis = _orth(np.hstack([E, g.Q]))
    r = basis.shape[1]
    Et, Qt = basis.conj().T @ E, basis.conj().T @ g.Q          # coordinates in the subspace
    Pi = Et @ Et.conj().T
    P = Qt @ Qt.conj().T
    if phases is None:
        phases, fit_err = solve_phases(f, degree)
    else:
        fit_err = 0.0
    phases = np.asarray(phases)
    R_top, R_P = 2 * Pi - np.eye(r), 2 * P - np.eye(r)
    O = 0.5 * (_sequence(wx_to_reflection(phases), R_top, R_P)
               + _sequence(wx_to_reflection(-phases), R_top, R_P))
    out = Et.conj().T @ O @ P @ Qt                            # = U f(C) W*
    return (out.real if np.isrealobj(g.Q) else out), {"phases": phases, "fit_error": fit_err,
                                                       "subspace_dim": r}


def qpsvt_even_reduced(A, B, f=None, degree=None, phases=None, normalise=True):
    """Even degree: returns the n x n operator W f(C) W* restricted to the row space of [A; B]
    (right side, coordinates w = R x; feature-space directions are R^{-1} w), simulated exactly in the invariant subspace.

    The alternating sequence starts with the reflection about range(M) and ends with the one about
    Pi_top; its block P O P equals sum_i f(c_i) v_i v_i^*, including f(0) on directions of range(M)
    that are seen only by B (c = 0). Mapping v_i = Q w_i back with Q* gives W f(C) W*.
    """
    g = gsvd(A, B, normalise)
    m = g.m
    N, n = g.Q.shape
    E = np.zeros((N, m))
    E[:m, :m] = np.eye(m)
    stacked = np.hstack([E, g.Q])
    basis = _orth(stacked)
    r = basis.shape[1]
    Et, Qt = basis.conj().T @ E, basis.conj().T @ g.Q
    Pi = Et @ Et.conj().T
    Qo = _orth(Qt)
    P = Qo @ Qo.conj().T
    if phases is None:
        if degree % 2:
            raise ValueError("even degree only")
        phases, fit_err = solve_phases(f, degree)
    else:
        fit_err = 0.0
    phases = np.asarray(phases)
    R_top, R_P = 2 * Pi - np.eye(r), 2 * P - np.eye(r)
    O = 0.5 * (_sequence(wx_to_reflection(phases), R_P, R_top)        # starts with R_P
               + _sequence(wx_to_reflection(-phases), R_P, R_top))
    out = Qt.conj().T @ P @ O @ P @ Qt                                 # = W f(C) W* on the row space
    return (out.real if np.isrealobj(g.Q) else out), {"phases": phases, "fit_error": fit_err}


def qpsvt_even_exact(A, B, f, normalise=True):
    """Reference W f(C) W* on the row space of [A; B], with c = 0 for directions not seen by A."""
    g = gsvd(A, B, normalise)
    m = g.m
    n = g.Q.shape[1]
    _, c, Wh = np.linalg.svd(g.Q[:m], full_matrices=True)
    c_full = np.zeros(n)
    c_full[: len(c)] = np.clip(c, 0, 1)
    Prow = g.Q.conj().T @ g.Q                                          # projector onto the row space
    return Prow @ (Wh.conj().T * f(c_full)) @ Wh @ Prow


def sign_sv(M, eps=1e-6, max_degree=20000):
    """Polar factor Q = sgn^(SV)(M) = U_r V_r^* from an ODD threshold polynomial in M.

    Same gap as the reflection (0 versus [sigma_min, 1]), so the same degree O(kappa_M log(1/eps)).
    Returns (Q_approx, degree, error ||Q_approx - Q||).
    """
    N, n = M.shape
    U, sv, Vh = np.linalg.svd(M, full_matrices=False)
    rank = int(np.sum(sv > sv[0] * 1e-10))
    smin = sv[rank - 1]
    k = 2 * erfcinv(eps) / smin
    g = lambda x: 0.5 * (erf(k * (x - smin / 2)) + erf(k * (x + smin / 2)))      # odd, ~ sgn for |x| >= smin
    xg = np.linspace(-1, 1, 20001)
    mask = np.abs(xg) >= smin
    for D in range(1, max_degree, 2):
        cf = C.chebinterpolate(g, D)
        cf[0::2] = 0
        pv = C.chebval(xg, cf)
        if np.max(np.abs(pv[mask] - np.sign(xg[mask]))) < 10 * eps and np.max(np.abs(pv)) <= 1 + 10 * eps:
            break
    else:
        raise RuntimeError("no polynomial found below max_degree")
    Qa = (U * C.chebval(sv, cf)) @ Vh
    Q = U[:, :rank] @ Vh[:rank]
    return Qa, D, np.linalg.norm(Qa - Q, 2)


def qpsvt_polar(A, B, f, degree, Q=None, normalise=True):
    """Polar-factor route: ordinary QSVT on the top block Q1 of Q = sgn^(SV)(M).

    Q1 = U C W*, so odd QSVT on a block encoding of Q1 gives U f(C) W* directly. With Q built by
    sign_sv (degree D), each of the d queries to Q1 costs D queries to M: O~(kappa_M d), the same
    as the two-projector route. Simulated here with a unitary dilation of Q1 and the reflection-
    convention QSVT sequence (exact operators). Returns (U f(C) W*, info).
    """
    from .full_stack import dilation, _qsvt_sequence
    g = gsvd(A, B, normalise)
    m = g.m
    N, n = g.Q.shape
    if Q is None:
        Q = g.Q
    Q1 = Q[:m]
    S = max(m, n)
    X = np.zeros((S, S), dtype=complex)
    X[:m, :n] = Q1
    U = dilation(X)
    phases, fit = solve_phases(f, degree)
    O = 0.5 * (_qsvt_sequence(U, wx_to_reflection(phases)) + _qsvt_sequence(U, wx_to_reflection(-phases)))
    out = O[:m, :n]
    return (out.real if np.isrealobj(g.Q) else out), {"phases": phases, "fit_error": fit}


def map_back(block, A, B, normalise=True):
    """Map the two-projector output (U f(C) W* Q*) back to C^n: multiply by Q.

    On a quantum computer this is one application of Q = M R^{-1}, an extra O~(kappa_M) queries.
    """
    return block @ gsvd(A, B, normalise).Q


# ----------------------------------------------------------------------------- baselines
def naive_qpsvt(A, B, f, normalise=True):
    """Naive pipeline at matrix level: Q1 = A R^{-1}, then the singular value transform f^(SV)(Q1).

    Same output as qpsvt_exact; on a quantum computer each query to Q1 costs O~(kappa_M^2).
    """
    g = gsvd(A, B, normalise)
    Q1 = g.Q[: g.m]
    U, c, Wh = np.linalg.svd(Q1, full_matrices=False)
    return (U * f(c)) @ Wh


def stacked_tikhonov(A, B, b, lam, normalise=True):
    """QSVT-only baseline: solve min ||Ax - b||^2 + lam^2 ||Bx||^2 via the stacked K = [A; lam B].

    Returns (x, kappa(K)). By Lemma 3, kappa(K) <= kappa_M / lam for 0 < lam <= 1.
    """
    M, scale = stack(A, B, normalise)
    m = np.asarray(A).shape[0]
    K = np.vstack([M[:m], lam * M[m:]])
    rhs = np.concatenate([np.asarray(b) / scale, np.zeros(M.shape[0] - m)])
    x, *_ = np.linalg.lstsq(K, rhs, rcond=None)
    sv = np.linalg.svd(K, compute_uv=False)
    return x, sv[0] / sv[-1]


# ----------------------------------------------------------------------------- cost model
def query_counts(kappa, d, eps=1e-6, c_reflection=36.5):
    """Rough query counts to the block encodings of A and B for one degree-d transform.

    c_reflection: measured constant D / kappa_M for the reflection at eps = 1e-6 (our tests).
    Naive: each of d queries to Q1 needs R^{-1} (~kappa) and amplification (~kappa).
    These are order-of-magnitude models, not tight bounds.
    """
    D = c_reflection * kappa * (1 + np.log10(max(d, 1)) / 6)   # mild log(d/eps) growth
    return {
        "two_projector": d * D,
        "naive": d * (c_reflection * kappa) * kappa,
        "qsvt_single_matrix": d,
    }
