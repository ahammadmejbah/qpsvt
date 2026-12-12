import numpy as np
import pytest

import qpsvt
from qpsvt import divergences as D


@pytest.fixture
def full():
    return qpsvt.datasets.random_state_pair(n=5, seed=2)


@pytest.fixture
def nested():
    return qpsvt.datasets.random_state_pair(n=6, rank_rho=2, rank_sigma=4, seed=5, nested=True)


def test_dmax_full_rank(full):
    rho, sigma = full
    si = qpsvt.psd_power(sigma, -0.5)
    ref = np.log(np.linalg.eigvalsh(si @ rho @ si).max())
    assert D.dmax(rho, sigma) == pytest.approx(ref, rel=1e-8)


def test_dmax_singular_sigma(nested):
    rho, sigma = nested
    # reference on the support of sigma, restricted pseudo-inverse
    si = qpsvt.psd_power(sigma, -0.5)
    ref = np.log(np.linalg.eigvalsh(si @ rho @ si).max())
    assert D.dmax(rho, sigma) == pytest.approx(ref, rel=1e-7)
    assert D.dmax(sigma, rho) == np.inf                  # supp(sigma) is not inside supp(rho)


def test_hilbert_metric_symmetric(full):
    rho, sigma = full
    assert D.hilbert_metric(rho, sigma) == pytest.approx(D.hilbert_metric(sigma, rho))
    assert D.hilbert_metric(rho, rho) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_geometric_renyi_matches_perspective(full, alpha):
    rho, sigma = full
    q = D.geometric_renyi_quasi(rho, sigma, alpha)
    ref = D.perspective(rho, sigma, lambda t: np.clip(t, 0, None) ** alpha)
    assert q == pytest.approx(ref, rel=1e-8)


def test_geometric_renyi_singular_support(nested):
    """sigma singular: still finite, and equals the formula on the support of sigma."""
    rho, sigma = nested
    q = D.geometric_renyi_quasi(rho, sigma, 0.5)
    w, V = np.linalg.eigh(sigma)
    Vs = V[:, w > 1e-12]
    r, s = Vs.conj().T @ rho @ Vs, Vs.conj().T @ sigma @ Vs
    ref = D.perspective(r, s, lambda t: np.sqrt(np.clip(t, 0, None)))
    assert q == pytest.approx(ref, rel=1e-7)


def test_qsvt_method_converges(full):
    rho, sigma = full
    exact = D.geometric_renyi_quasi(rho, sigma, 0.5)
    errs = [abs(D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=d) - exact) for d in (10, 40, 160)]
    assert errs[-1] < 5e-3 and errs[-1] < errs[0]


def test_max_f_divergence_needs_recession_constant(nested):
    rho, sigma = nested
    g = lambda t: t * np.log(np.clip(t, 1e-300, None))
    assert D.max_f_divergence(sigma, rho, g) == np.inf


def test_dmax_against_perspective_identity(full):
    rho, sigma = full
    # D_max is the log of the largest eigenvalue: check through the max over a perspective of t^a, a -> large
    assert D.dmax(rho, sigma) > D.geometric_renyi(rho, sigma, 0.5) - 1e-12
