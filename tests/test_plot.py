import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import qpsvt  # noqa: E402
import qpsvt.plot as qplt  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_plot_filter(blur_pair):
    fig = qplt.plot_filter(qpsvt.poly.erf(3.0, 21), pair=blur_pair, target=lambda x: 0.8 * np.tanh(3 * x))
    ax = fig.axes[0]
    assert len(ax.lines) >= 3
    xs, ys = ax.lines[0].get_data()
    assert np.allclose(ys, qpsvt.poly.erf(3.0, 21)(xs), atol=1e-8)       # through phases == polynomial


@pytest.mark.parametrize("kind", ["mu", "c", "angles"])
def test_plot_spectrum(blur_pair, kind):
    fig = qplt.plot_spectrum(blur_pair, kind=kind)
    assert "kappa" in fig.axes[0].get_title()


def test_plot_spectrum_bad_kind(blur_pair):
    with pytest.raises(ValueError):
        qplt.plot_spectrum(blur_pair, kind="x")


def test_plot_matrix_real_and_complex(rand_pair):
    fig = qplt.plot_matrix(rand_pair.transform(qpsvt.poly.erf(3.0, 15)))
    assert len(fig.axes) == 2                                          # image + colorbar
    fig = qplt.plot_matrix(np.ones((3, 3)) * 1j, colorbar=False)
    assert "abs" in fig.axes[0].get_title()


@pytest.mark.parametrize("kind", ["auto", "abs", "prob"])
def test_plot_vector(kind):
    x = np.array([1, -2, 0.5 + 1j])
    fig = qplt.plot_vector(x, kind=kind, labels=["a", "b", "c"])
    assert len(fig.axes[0].patches) == 3


def test_plot_qpe(rand_pair):
    est = qpsvt.estimate_spectrum(rand_pair, bits=6, seed=0)
    fig = qplt.plot_qpe(est, pair=rand_pair)
    segs = fig.axes[0].collections[0].get_segments()
    assert abs(sum(sg[1][1] for sg in segs) - 1) < 1e-5


def test_plot_backends(tiny_pair):
    fig = qplt.plot_backends(tiny_pair, qpsvt.poly.erf(3.0, 9))
    names = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "reduced" in names and "exact" not in names


def test_plot_training_and_subplots(blur_pair):
    fig, axs = plt.subplots(1, 2)
    out = qplt.plot_training([1.0, 0.1, 0.01], ax=axs[0])
    qplt.plot_spectrum(blur_pair, ax=axs[1])
    assert out is fig
