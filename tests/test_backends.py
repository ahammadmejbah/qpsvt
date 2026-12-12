import numpy as np
import pytest

import qpsvt
from qpsvt import poly

ODD = poly.erf(3.0, 15)
EVEN = poly.power(0.5, 16)


@pytest.mark.parametrize("backend", ["reduced", "projector", "polar"])
@pytest.mark.parametrize("fixture", ["rand_pair", "blur_pair", "singular_pair"])
def test_odd_backends_agree_with_exact(backend, fixture, request):
    pr = request.getfixturevalue(fixture)
    ref = pr.transform(ODD, backend="exact")
    out = pr.transform(ODD, backend=backend)
    assert out.shape == (pr.m, pr.n)
    assert np.max(np.abs(out - ref)) < 1e-8


@pytest.mark.parametrize("fixture", ["rand_pair", "blur_pair", "singular_pair"])
def test_even_reduced_agrees_with_exact(fixture, request):
    pr = request.getfixturevalue(fixture)
    ref = pr.transform(EVEN, backend="exact")
    out = pr.transform(EVEN)
    assert out.shape == (pr.n, pr.n)
    assert np.max(np.abs(out - ref)) < 1e-8


def test_qiskit_backend(tiny_pair):
    pytest.importorskip("qiskit")
    f = poly.erf(3.0, 7)
    assert np.max(np.abs(tiny_pair.transform(f, backend="qiskit") - tiny_pair.transform(f, backend="exact"))) < 1e-8


def test_full_stack_backend(tiny_pair):
    f = poly.erf(3.0, 9)
    out = tiny_pair.transform(f, backend="full_stack")
    assert np.max(np.abs(out - tiny_pair.transform(f, backend="exact"))) < 1e-2


def test_even_rejected_on_odd_only_backend(rand_pair):
    with pytest.raises(ValueError, match="does not support even"):
        rand_pair.transform(EVEN, backend="polar")


def test_unknown_backend(rand_pair):
    with pytest.raises(ValueError, match="unknown backend"):
        rand_pair.transform(ODD, backend="gpu")


def test_default_backend_switch(rand_pair):
    try:
        qpsvt.set_default_backend("exact")
        assert qpsvt.get_default_backend() == "exact"
        assert np.allclose(rand_pair.transform(ODD), rand_pair.transform(ODD, backend="exact"))
    finally:
        qpsvt.set_default_backend("reduced")


def test_register_custom_backend(rand_pair):
    qpsvt.register_backend("zeros", lambda pair, p: np.zeros((pair.m, pair.n)), parities=(1,))
    assert "zeros" in qpsvt.available_backends()
    assert not rand_pair.transform(ODD, backend="zeros").any()


def test_pair_svt_module(rand_pair, blur_pair):
    T = qpsvt.PairSVT(ODD)
    assert "erf" in repr(T)
    out = T(rand_pair)
    assert np.allclose(out, T(*rand_pair))
    T.to("exact")
    assert np.allclose(T(rand_pair), out, atol=1e-8)
    x = np.arange(blur_pair.n, dtype=float)
    assert np.allclose(T.apply(blur_pair, x), T(blur_pair) @ x)


def test_pair_svt_from_phases(rand_pair):
    T = qpsvt.PairSVT(phases=ODD.phases)
    assert np.allclose(T(rand_pair), rand_pair.transform(ODD, backend="exact"), atol=1e-8)


def test_compose(rand_pair):
    C = qpsvt.Compose(qpsvt.PairSVT(ODD), qpsvt.PairSVT(EVEN))
    a, b = C(rand_pair)
    assert a.shape == (6, 4) and b.shape == (4, 4) and len(C) == 2


def test_mu_filter_selects_directions(blur_pair):
    """A step filter at c = 0.5 keeps exactly the directions with c > 0.5."""
    g = blur_pair.gsvd()
    p = poly.step(0.5, 0.02, 201)
    out = blur_pair.transform(p)
    keep = g.c > 0.55
    assert np.linalg.matrix_rank(out, tol=0.1) == int(keep.sum())
