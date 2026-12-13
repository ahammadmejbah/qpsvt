import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

import qpsvt  # noqa: E402
from qpsvt import poly  # noqa: E402
from qpsvt.pennylane import PairQSVT, full_phases, qsp_response, train_phases  # noqa: E402

ODD = poly.erf(3.0, 9)
EVEN = poly.power(0.5, 8)


def test_phase_convention_matches_qsp():
    for x in (-0.8, -0.1, 0.3, 0.95):
        assert abs(qsp_response(ODD.phases, x) - qpsvt.qsp_wx(x, ODD.phases).real) < 1e-12


@pytest.mark.parametrize("p", [ODD, EVEN], ids=["odd", "even"])
@pytest.mark.parametrize("fixture", ["tiny_pair", "rand_pair", "singular_pair"])
def test_backend_matches_exact(p, fixture, request):
    pr = request.getfixturevalue(fixture)
    out = pr.transform(p, backend="pennylane")
    ref = pr.transform(p, backend="exact")
    assert out.shape == ref.shape
    assert np.max(np.abs(out - ref)) < 1e-8


def test_backend_listed():
    assert "pennylane" in qpsvt.available_backends()


def test_complex_pair():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    B = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))
    pr = qpsvt.Pair(A, B)
    assert np.max(np.abs(pr.transform(ODD, backend="pennylane") - pr.transform(ODD, backend="exact"))) < 1e-8


def test_state_output_and_success_probability(tiny_pair):
    c = PairQSVT(tiny_pair)
    x = np.array([0.3, -1.0, 0.5])
    ref = tiny_pair.transform(ODD, backend="exact") @ x
    out = c(ODD.phases, x)
    assert np.max(np.abs(out - ref)) < 1e-8
    y = c.Vr.T @ x
    assert abs(c.success_probability(ODD.phases, x) - np.sum(ref ** 2) / np.sum(y ** 2)) < 1e-10
    ev = c(EVEN.phases, x)
    assert np.max(np.abs(ev - tiny_pair.transform(EVEN, backend="exact") @ x)) < 1e-8


def test_complex_polynomial_without_lcu(tiny_pair):
    c = PairQSVT(tiny_pair, real=False)
    assert len(c.wires) == c.n_sys
    out = c.matrix(ODD.phases)
    assert np.max(np.abs(out.real - tiny_pair.transform(ODD, backend="exact"))) < 1e-8
    assert np.abs(out.imag).max() > 1e-3                          # the complex QSP polynomial


def test_custom_wires_and_qnode_use(tiny_pair):
    c = PairQSVT(tiny_pair, lcu_wire="lcu", system_wires=["a", "b", "c"])
    dev = qml.device("default.qubit")

    @qml.qnode(dev)
    def circuit():
        c.ops(ODD.phases)
        return qml.probs(wires=["lcu"])

    assert circuit().shape == (2,)
    assert np.max(np.abs(c.matrix(ODD.phases) - tiny_pair.transform(ODD, backend="exact"))) < 1e-8


def test_autograd_gradient_matches_finite_difference(tiny_pair):
    from pennylane import numpy as pnp
    c = PairQSVT(tiny_pair)
    x = np.array([0.2, 0.7, -0.4])
    loss = lambda h: qml.math.sum(c(full_phases(h, 5), x) ** 2)
    h0 = np.array([0.6, -0.3, 0.2])
    g = qml.grad(loss)(pnp.array(h0, requires_grad=True))
    eps = 1e-6
    fd = [(loss(h0 + eps * e) - loss(h0 - eps * e)) / (2 * eps) for e in np.eye(3)]
    assert np.allclose(g, fd, atol=1e-6)


def test_jax_gradient(tiny_pair):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    c = PairQSVT(tiny_pair)
    loss = lambda ph: jnp.sum(c.matrix(ph) ** 2)
    g = jax.grad(loss)(jnp.array(ODD.phases))
    assert g.shape == ODD.phases.shape and np.all(np.isfinite(np.asarray(g)))


def test_torch_gradient(tiny_pair):
    torch = pytest.importorskip("torch")
    c = PairQSVT(tiny_pair)
    ph = torch.tensor(ODD.phases, requires_grad=True)
    loss = torch.sum(c.matrix(ph) ** 2)
    loss.backward()
    assert ph.grad is not None and torch.isfinite(ph.grad).all()
    # the state path, against autograd
    from pennylane import numpy as pnp
    x = np.array([0.2, 0.7, -0.4])
    ph2 = torch.tensor(ODD.phases, requires_grad=True)
    torch.sum(c(ph2, x) ** 2).backward()
    g_ag = qml.grad(lambda q: qml.math.sum(c(q, x) ** 2))(pnp.array(ODD.phases, requires_grad=True))
    assert np.allclose(ph2.grad.numpy(), g_ag, atol=1e-10)


def test_training_reduces_loss(tiny_pair):
    g = tiny_pair.gsvd()
    target = tiny_pair.transform(poly.from_function(lambda x: 0.8 * x ** 3, 5), backend="exact")
    loss = lambda c, ph: qml.math.sum((c.matrix(ph) - target) ** 2)
    p, hist = train_phases(tiny_pair, loss, degree=5, steps=60, stepsize=0.1)
    assert hist[-1] < 0.2 * hist[0]
    diff = tiny_pair.transform(p, backend="reduced") - tiny_pair.transform(p, backend="pennylane")
    assert np.max(np.abs(diff)) < 1e-8
    assert len(g.c) > 0


def test_specs(tiny_pair):
    c = PairQSVT(tiny_pair)
    assert "PCPhase" in str(c.specs(ODD.phases))
    assert "QSVT" in str(c.specs(ODD.phases, native=True))


@pytest.mark.parametrize("p", [ODD, EVEN], ids=["odd", "even"])
@pytest.mark.parametrize("real", [True, False])
def test_gate_sequence_equals_native_qsvt(rand_pair, p, real):
    c = PairQSVT(rand_pair, real=real)
    U1 = qml.matrix(lambda ph: c.ops(ph), wire_order=c.wires)(p.phases)
    U2 = qml.matrix(lambda ph: c.ops(ph, native=True), wire_order=c.wires)(p.phases)
    assert np.max(np.abs(U1 - U2)) < 1e-12


@pytest.mark.parametrize("device", ["default.qubit", "lightning.qubit"])
def test_parameter_shift_matches_backprop(tiny_pair, device):
    from pennylane import numpy as pnp
    f = poly.erf(3.0, 5)
    x = np.array([0.3, -1.0, 0.5])
    ref = PairQSVT(tiny_pair)
    c = PairQSVT(tiny_pair, device=qml.device(device, wires=ref.wires))
    ph = pnp.array(f.phases, requires_grad=True)
    g_ps = qml.jacobian(lambda q: c.output_probabilities(q, x, diff_method="parameter-shift")[1])(ph)
    g_bp = qml.jacobian(lambda q: ref.output_probabilities(q, x, diff_method="backprop")[1])(ph)
    assert np.allclose(g_ps, g_bp, atol=1e-8)


def test_lightning_state_output(tiny_pair):
    ref = PairQSVT(tiny_pair)
    c = PairQSVT(tiny_pair, device=qml.device("lightning.qubit", wires=ref.wires))
    x = np.array([0.3, -1.0, 0.5])
    assert np.max(np.abs(c(ODD.phases, x) - tiny_pair.transform(ODD, backend="exact") @ x)) < 1e-8


def test_output_probabilities_with_shots(tiny_pair):
    c = PairQSVT(tiny_pair)
    x = np.array([0.3, -1.0, 0.5])
    exact, succ = c.output_probabilities(ODD.phases, x)
    y = c.Vr.T @ x
    ref = tiny_pair.transform(ODD, backend="exact") @ x
    assert np.allclose(exact * np.sum(y ** 2), ref ** 2, atol=1e-10)
    assert abs(succ - c.success_probability(ODD.phases, x)) < 1e-10
    sampled, s2 = c.output_probabilities(ODD.phases, x, shots=20000)
    assert np.max(np.abs(sampled - exact)) < 0.03 and abs(s2 - succ) < 0.03
