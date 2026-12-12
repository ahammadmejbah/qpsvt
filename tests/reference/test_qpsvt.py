import numpy as np
import pytest
import scipy.linalg as sla
from numpy.polynomial import chebyshev as C
from scipy.special import erf

import qpsvt as q


@pytest.fixture(scope="module")
def blur():
    return q.blur_difference_pair(n=32)


# --- classical GSVD -------------------------------------------------------------------
def test_gsvd_matches_generalized_eigenproblem():
    """mu_i^2 are the generalized eigenvalues of (A*A, B*B) when B has full column rank."""
    A, B = q.random_pair(m=12, p=10, n=8, seed=1)
    g = q.gsvd(A, B, normalise=False)
    ev = np.sort(sla.eigh(A.T @ A, B.T @ B, eigvals_only=True))[::-1]
    assert np.allclose(np.sort(g.mu ** 2)[::-1], ev, rtol=1e-9)


def test_cs_decomposition_identity():
    A, B = q.random_pair(seed=2)
    g = q.gsvd(A, B)
    assert np.allclose(g.Q.T @ g.Q, np.eye(g.Q.shape[1]), atol=1e-12)
    assert np.allclose(g.c ** 2 + g.s ** 2, 1.0)


def test_special_case_B_identity():
    """Lemma 2: with B = I, the generalized singular values are the singular values of A."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((9, 6))
    g = q.gsvd(A, np.eye(6), normalise=False)
    assert np.allclose(np.sort(g.mu), np.sort(np.linalg.svd(A, compute_uv=False)), rtol=1e-10)


# --- principal angles -----------------------------------------------------------------
def test_principal_angles(blur):
    """The singular values of Pi_top P are the cosines c_i."""
    A, B = blur
    P, Pi, M = q.projectors(A, B)
    g = q.gsvd(A, B)
    assert np.allclose(q.c_from_projectors(P, Pi, A.shape[1]), g.c, atol=1e-12)


# --- QSP --------------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [5, 21, 51])
def test_qsp_phases_reproduce_target(degree):
    f = lambda x: 0.8 * erf(3 * x)
    phases, err = q.solve_phases(f, degree)
    assert err < 1e-9
    psi = q.wx_to_reflection(phases)
    for x in np.linspace(-1, 1, 17):
        assert abs(q.qsp_wx(x, phases) - q.qsp_reflection(x, psi)) < 1e-10


# --- the algorithm ---------------------------------------------------------------------
@pytest.mark.parametrize("pair", ["random", "blur"])
def test_two_projector_equals_exact(pair, blur):
    A, B = q.random_pair(seed=4) if pair == "random" else blur
    degree = 21
    f = lambda x: 0.8 * erf(3 * x)
    fpoly = lambda x: C.chebval(x, q.cheb_coeffs(f, degree, parity=1))
    block, info = q.qpsvt_two_projector(A, B, f=f, degree=degree)
    out = q.map_back(block, A, B)                    # U f(C) W*
    ref = q.qpsvt_exact(A, B, fpoly)
    assert info["fit_error"] < 1e-9
    assert np.abs(out - ref).max() < 1e-8


def test_naive_equals_exact():
    A, B = q.random_pair(seed=5)
    f = lambda x: 0.5 * x ** 3
    assert np.allclose(q.naive_qpsvt(A, B, f), q.qpsvt_exact(A, B, f), atol=1e-12)


def test_truncated_gsvd_filter(blur):
    """A smooth step in c keeps the directions with large mu and removes the others."""
    A, B = blur
    g = q.gsvd(A, B)
    theta_c = np.median(g.c)
    step = lambda x: 0.9 * erf(30 * (x - theta_c)) * 0.5 + 0.9 * erf(30 * (x + theta_c)) * 0.5
    block, _ = q.qpsvt_two_projector(A, B, f=step, degree=151)
    out = q.map_back(block, A, B)
    fpoly = lambda x: C.chebval(x, q.cheb_coeffs(step, 151, parity=1))
    assert np.abs(out - q.qpsvt_exact(A, B, fpoly)).max() < 1e-7


# --- the approximate reflection -------------------------------------------------------
def test_reflection_degree_linear_in_kappa(blur):
    A, B = blur
    ratios = []
    for lam in [1.0, 0.1, 0.03]:
        M, _ = q.stack(A, lam * B)
        _, D, err = q.reflection_polynomial(M, eps=1e-6)
        ratios.append(D / q.kappa_M(A, lam * B))
        assert err < 1e-4
    assert max(ratios) / min(ratios) < 1.2           # D grows linearly in kappa_M


def test_two_projector_with_approximate_reflection(blur):
    A, B = blur
    M, _ = q.stack(A, B)
    R_P, D, _ = q.reflection_polynomial(M, eps=1e-8)
    f = lambda x: 0.8 * erf(3 * x)
    exact_block, _ = q.qpsvt_two_projector(A, B, f=f, degree=21)
    approx_block, _ = q.qpsvt_two_projector(A, B, f=f, degree=21, R_P=R_P)
    assert np.abs(approx_block - exact_block).max() < 21 * 1e-6


# --- Lemma 3 ------------------------------------------------------------------------------
@pytest.mark.parametrize("lam", [1.0, 0.5, 0.1, 0.01])
def test_stacked_condition_bound(blur, lam):
    A, B = blur
    _, kK = q.stacked_tikhonov(A, B, np.ones(A.shape[0]), lam)
    assert kK <= q.kappa_M(A, B) / lam * (1 + 1e-9)


def test_reduced_simulation_matches_full(blur):
    A, B = blur
    f = lambda x: 0.8 * erf(3 * x)
    full, _ = q.qpsvt_two_projector(A, B, f=f, degree=21)
    red, info = q.qpsvt_two_projector_reduced(A, B, f=f, degree=21)
    assert info["subspace_dim"] <= A.shape[0] + A.shape[1]
    assert np.abs(q.map_back(full, A, B) - red).max() < 1e-9


def test_rank_deficient_pair():
    """More features than samples: [A; B] is rank-deficient and B is singular.
    QPSVT still works on range(M); kappa_M is the effective condition number."""
    rng = np.random.default_rng(11)
    A = rng.standard_normal((3, 12))
    B = rng.standard_normal((6, 12))             # rank([A; B]) = 9 < 12
    g = q.gsvd(A, B)
    assert g.rank == 9
    assert np.isfinite(q.kappa_M(A, B))
    f = lambda x: 0.8 * erf(3 * x)
    fpoly = lambda x: C.chebval(x, q.cheb_coeffs(f, 21, parity=1))
    full, _ = q.qpsvt_two_projector(A, B, f=f, degree=21)
    red, _ = q.qpsvt_two_projector_reduced(A, B, f=f, degree=21)
    ref = q.qpsvt_exact(A, B, fpoly)
    assert np.abs(q.map_back(full, A, B) - ref).max() < 1e-8
    assert np.abs(red - ref).max() < 1e-8
    # generalized eigen-relation on the row space: A*A x = mu^2 B*B x for the top directions
    X = g.Rpinv @ g.W[:, :2]
    for i in range(2):
        x = X[:, i]
        if g.s[i] < 1e-6:                        # mu = inf: B x = 0 but A x != 0, seen only by A
            assert np.linalg.norm(B @ x) < 1e-8 * np.linalg.norm(A @ x)
        else:
            lhs, rhs = A.T @ A @ x, g.mu[i] ** 2 * (B.T @ B @ x)
            assert np.linalg.norm(lhs - rhs) < 1e-8 * np.linalg.norm(lhs)
    # generic undersampled case: every direction of A lies in null(B), so all mu are infinite
    assert np.all(g.s[: A.shape[0]] < 1e-6)
    fin = np.where((g.s > 1e-6) & (g.mu > 1e-8))[0][:2]
    for i in fin:
        x = g.Rpinv @ g.W[:, i]
        lhs, rhs = A.T @ A @ x, g.mu[i] ** 2 * (B.T @ B @ x)
        assert np.linalg.norm(lhs - rhs) < 1e-7 * np.linalg.norm(lhs)


@pytest.mark.parametrize("pair", ["random", "blur", "rankdef"])
def test_even_degree_gives_right_side_operator(pair, blur):
    """Even f: the block P O P equals W f(C) W* on the right side, including f(0) on c = 0."""
    if pair == "random":
        A, B = q.random_pair(m=4, p=9, n=6, seed=8)            # m < n: some c = 0
    elif pair == "blur":
        A, B = blur
    else:
        rng = np.random.default_rng(12)
        A, B = rng.standard_normal((3, 12)), rng.standard_normal((6, 12))
    f = lambda x: 0.8 * np.cos(3 * x) ** 2 - 0.1                # even, |f| < 1
    fpoly = lambda x: C.chebval(x, q.cheb_coeffs(f, 20, parity=0))
    out, info = q.qpsvt_even_reduced(A, B, f=f, degree=20)
    assert info["fit_error"] < 1e-9
    assert np.abs(out - q.qpsvt_even_exact(A, B, fpoly)).max() < 1e-8


@pytest.mark.parametrize("pair", ["random", "blur", "rankdef"])
def test_polar_route_equals_exact_and_costs_the_same(pair, blur):
    """Equivalent route: QSVT on the top block of the polar factor Q = sgn^(SV)(M).
    Built from an odd threshold polynomial of about the same degree as the reflection."""
    if pair == "random":
        A, B = q.random_pair(seed=4)
    elif pair == "blur":
        A, B = blur
    else:
        A, B = np.random.default_rng(12).standard_normal((3, 12)), np.random.default_rng(13).standard_normal((6, 12))
    f = lambda x: 0.8 * erf(3 * x)
    ref = q.qpsvt_exact(A, B, lambda x: C.chebval(x, q.cheb_coeffs(f, 21, parity=1)))
    out, _ = q.qpsvt_polar(A, B, f, 21)
    assert np.abs(out - ref).max() < 1e-10
    M, _ = q.stack(A, B)
    Qa, D_sign, err = q.sign_sv(M, eps=1e-8)
    out2, _ = q.qpsvt_polar(A, B, f, 21, Q=Qa)
    assert np.abs(out2 - ref).max() < 21 * err
    _, D_refl, _ = q.reflection_polynomial(M, eps=1e-6)
    _, D_sign6, _ = q.sign_sv(M, eps=1e-6)
    assert 0.8 < D_sign6 / D_refl < 1.25


def test_reduced_simulation_with_dependent_columns():
    """Regression: rank-deficient [A; B] with exactly collinear features (as in the texture and
    MNIST benchmarks). A QR basis without pivoting dropped part of range(M); the SVD basis is exact."""
    from scipy.special import erf
    rng = np.random.default_rng(3)
    X = rng.standard_normal((60, 8))
    X = np.hstack([X[:, :3] + X[:, 3:6], X])            # 3 dependent features first: rank 8 of 11
    A, B = rng.standard_normal((4, 60)) @ X / 60, X
    f = lambda x: 0.8 * erf(3 * x)
    exact = q.qpsvt_exact(A, B, f)
    exact = exact[0] if isinstance(exact, tuple) else exact
    for degree in (41, 161):
        F, info = q.qpsvt_two_projector_reduced(A, B, f=f, degree=degree)
        assert np.linalg.norm(F - exact, 2) < 1e-6
    W, Qt, r = q.walk_operator(A, B)
    assert np.allclose(W @ W.conj().T, np.eye(r), atol=1e-10)   # the walk is unitary
