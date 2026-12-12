import numpy as np
import pytest

torch = pytest.importorskip("torch")

import qpsvt  # noqa: E402
from qpsvt.nn import PairFilter, QSPPolynomial, qsp_polynomial  # noqa: E402


def test_torch_qsp_matches_numpy():
    ph = qpsvt.poly.erf(3.0, 11).phases
    x = np.linspace(-1, 1, 33)
    out = qsp_polynomial(torch.tensor(x), torch.tensor(ph)).numpy()
    assert np.allclose(out, qpsvt.qsp_wx_many(x, ph).real, atol=1e-12)


def test_gradient_matches_finite_difference():
    torch.manual_seed(0)
    m = QSPPolynomial(7)
    with torch.no_grad():
        m.half_phases.add_(0.3 * torch.randn_like(m.half_phases))
    x = torch.linspace(-0.9, 0.9, 9, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda h: qsp_polynomial(x, torch.cat([h, h.flip(0)])),
                                    (m.half_phases.detach().clone().requires_grad_(),))


@pytest.mark.parametrize("degree", [9, 10])
def test_pair_filter_matches_backend(rand_pair, degree):
    target = (lambda x: 0.7 * x ** 3) if degree % 2 else (lambda x: 0.7 * x ** 2)
    model = PairFilter(rand_pair, degree, init=target)
    out = model().detach().numpy()
    ref = qpsvt.PairSVT(phases=model.phases_numpy())(rand_pair)
    assert np.max(np.abs(out - ref)) < 1e-8


def test_training_reduces_loss(blur_pair):
    """Learn phases so the filter keeps the top-3 directions and removes the rest."""
    g = blur_pair.gsvd()
    target = torch.tensor((np.arange(len(g.c)) < 3) * 0.9)
    model = PairFilter(blur_pair, 15)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = ((model.filter_values() - target) ** 2).mean()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.3 * first
    p = model.to_polynomial()
    assert p.sup_norm() <= 1 + 1e-9                        # any phases give a valid polynomial
