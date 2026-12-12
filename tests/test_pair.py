import numpy as np
import pytest
import scipy.linalg as sla

import qpsvt


def test_shapes_and_repr(rand_pair):
    assert rand_pair.shape == (6, 5, 4)
    assert "kappa_M" in repr(rand_pair)
    A, B = rand_pair
    assert A.shape == (6, 4) and B.shape == (5, 4)


def test_column_mismatch():
    with pytest.raises(ValueError):
        qpsvt.Pair(np.ones((3, 2)), np.ones((3, 4)))


def test_mu_are_generalized_eigenvalues(rand_pair):
    A, B = rand_pair
    ev = np.sort(sla.eigh(A.T @ A, B.T @ B, eigvals_only=True))[::-1]
    assert np.allclose(rand_pair.mu ** 2, ev, rtol=1e-9)


def test_kappa_finite_for_singular_B(singular_pair):
    assert np.isfinite(singular_pair.kappa)
    # direction e_0 is seen by A only: mu = inf
    assert np.isinf(singular_pair.mu[0])


def test_from_states_mu_matches_whitened_eigenvalues():
    rho, sigma = qpsvt.datasets.random_state_pair(n=5, seed=1)
    pr = qpsvt.Pair.from_states(rho, sigma)
    si = qpsvt.psd_power(sigma, -0.5)
    ev = np.sort(np.linalg.eigvalsh(si @ rho @ si))[::-1]
    assert np.allclose(pr.mu ** 2, ev, rtol=1e-8)


def test_principal_angles_from_projectors(blur_pair):
    P, Pi = blur_pair.projectors()
    c = qpsvt.c_from_projectors(P, Pi, blur_pair.n)
    assert np.allclose(np.cos(blur_pair.principal_angles()), c[: len(blur_pair.c)], atol=1e-10)


def test_functional_matches_object(rand_pair):
    import qpsvt.functional as F
    A, B = rand_pair
    f = qpsvt.poly.erf(3.0, 15)
    assert np.allclose(F.pair_svt(A, B, f), rand_pair.transform(f))
    assert np.isclose(F.kappa(A, B), rand_pair.kappa)
    assert np.allclose(F.generalized_singular_values(A, B), rand_pair.mu)


def test_plain_callable_needs_degree(rand_pair):
    with pytest.raises(ValueError):
        rand_pair.transform(lambda x: 0.5 * x)
    out = rand_pair.transform(lambda x: 0.5 * x, degree=1)
    g = rand_pair.gsvd()
    assert np.allclose(out, (g.U * (0.5 * g.c)) @ g.W.T, atol=1e-10)
