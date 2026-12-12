import numpy as np
import pytest

import qpsvt
from qpsvt import poly


def test_parity_inference_and_projection():
    assert poly.from_coefficients([0, 0.5, 0, 0.2]).is_odd
    assert not poly.from_coefficients([0.1, 0, 0.3]).is_odd
    with pytest.raises(ValueError):
        poly.from_coefficients([0.1, 0.2])
    p = poly.from_function(lambda x: 0.3 * x + 0.2, 5)        # parity 1 from degree: even part dropped
    assert p.is_odd and abs(p(0.0)) < 1e-14


@pytest.mark.parametrize("p", [poly.erf(3.0, 21), poly.power(0.5, 20), poly.threshold(0.4, 0.05, 40),
                               poly.step(0.5, 0.05, 41), poly.identity()])
def test_phases_reproduce_polynomial(p):
    x = np.linspace(-1, 1, 101)
    assert p.sup_norm() < 1
    assert np.max(np.abs(qpsvt.qsp_wx_many(x, p.phases).real - p(x))) < 1e-8
    assert p.fit_error < 1e-8


def test_from_phases_roundtrip():
    p = poly.erf(2.0, 11)
    q = poly.from_phases(p.phases)
    assert np.allclose(q.coeffs, p.coeffs, atol=1e-10)
    assert q.degree == p.degree


def test_sup_norm_guard():
    p = poly.from_coefficients([0, 1.5])
    with pytest.raises(ValueError, match="Rescale"):
        p.phases
    assert p.normalized().sup_norm() == pytest.approx(0.99)


def test_sign_meets_eps():
    p = poly.sign(gap=0.2, eps=1e-4)
    x = np.linspace(0.2, 1, 200)
    assert np.max(np.abs(p(x) - 0.99)) < 1e-3
    assert p.is_odd


def test_scalar_multiplication():
    p = poly.erf(3.0, 9)
    assert np.allclose((0.5 * p)(0.3), 0.5 * p(0.3))
    assert np.allclose((-p)(0.3), -p(0.3))
