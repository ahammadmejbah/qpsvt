"""Plots of qpsvt objects (optional: ``pip install "qpsvt[plot]"``, which installs matplotlib).

Every function draws on ``ax`` if one is given (so plots can be combined into subplots) or on a
new figure otherwise, and returns the matplotlib ``Figure``. Show it with ``plt.show()`` or save it
with ``fig.savefig("name.pdf")``.

    import qpsvt, qpsvt.plot as qplt
    pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(32))
    qplt.plot_spectrum(pair)
    qplt.plot_filter(qpsvt.poly.erf(3.0, 21), pair=pair)
    qplt.plot_matrix(pair.transform(qpsvt.poly.erf(3.0, 21)))
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import colors as _mcolors
except ImportError as e:                                     # pragma: no cover
    raise ImportError("qpsvt.plot needs matplotlib: pip install 'qpsvt[plot]'") from e

from . import backends as _backends
from .pair import Pair, as_polynomial
from .qsp import qsp_wx_many

__all__ = ["plot_filter", "plot_spectrum", "plot_matrix", "plot_vector", "plot_qpe", "plot_backends",
           "plot_training"]

_BLUE, _ORANGE, _GREEN, _GREY = "#2a7ab0", "#e07b39", "#3a9d5d", "#7f8c98"


def _axes(ax, figsize=(5.0, 3.2)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return ax.figure, ax


def _tidy(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_filter(poly, pair: Optional[Pair] = None, degree: Optional[int] = None, through_phases: bool = True,
                target=None, ax=None, label: Optional[str] = None):
    """The polynomial p on [-1, 1]; with ``pair``, also the points (c_i, p(c_i)) it applies to.

    through_phases : evaluate p through its QSP phases (what the circuit implements) instead of
        the Chebyshev series. The two agree to the phase-fit error.
    target : optional callable drawn dashed for comparison.
    """
    p = as_polynomial(poly, degree)
    fig, ax = _axes(ax)
    x = np.linspace(-1, 1, 801)
    y = qsp_wx_many(x, p.phases).real if through_phases else p(x)
    ax.plot(x, y, color=_BLUE, lw=1.6, label=label or f"{p.name} (d={p.degree})")
    if target is not None:
        ax.plot(x, target(x), "--", color=_GREY, lw=1.0, label="target")
    if pair is not None:
        c = pair.c
        ax.plot(c, p(c), "o", color=_ORANGE, ms=4.5, zorder=3, label="$p(c_i)$ of the pair")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="$x$ (cosine $c$)", ylabel="$p(x)$", ylim=(-1.08, 1.08), xlim=(-1, 1))
    ax.legend(frameon=False, fontsize=8)
    _tidy(ax)
    return fig


def plot_spectrum(pair: Pair, kind: str = "mu", ax=None, log: Optional[bool] = None):
    """Generalized spectrum of a pair.

    kind : "mu" (generalized singular values; infinite ones drawn as triangles at the top),
        "c" (cosines), or "angles" (principal angles theta_i, in units of pi/2).
    """
    fig, ax = _axes(ax)
    idx = np.arange(1, len(pair.c) + 1)
    if kind == "mu":
        mu = pair.mu
        fin = np.isfinite(mu)
        log = True if log is None else log
        top = mu[fin].max() * (3 if log else 1.15) if fin.any() else 1.0
        ax.vlines(idx[fin], 1e-300 if log else 0, mu[fin], color=_BLUE, lw=1.2)
        ax.plot(idx[fin], mu[fin], "o", color=_BLUE, ms=4, label="finite $\\mu_i$")
        if (~fin).any():
            ax.plot(idx[~fin], np.full((~fin).sum(), top), "^", color=_ORANGE, ms=7,
                    label="$\\mu_i=\\infty$ (seen by A only)")
        ax.set_ylabel("$\\mu_i$")
        if log:
            ax.set_yscale("log")
            pos = mu[fin & (mu > 0)]
            if pos.size:
                ax.set_ylim(pos.min() / 3, top * 2)
        ax.legend(frameon=False, fontsize=8)
    elif kind == "c":
        ax.bar(idx, pair.c, color=_BLUE, width=0.7)
        ax.set(ylabel="$c_i$", ylim=(0, 1.05))
    elif kind == "angles":
        ax.bar(idx, pair.principal_angles() / (np.pi / 2), color=_BLUE, width=0.7)
        ax.set(ylabel="$\\theta_i / (\\pi/2)$", ylim=(0, 1.05))
    else:
        raise ValueError("kind must be 'mu', 'c' or 'angles'")
    ax.set(xlabel="index $i$", title=f"{pair.shape[0]}x{pair.n} / {pair.shape[1]}x{pair.n} pair,"
                                     f" $\\kappa_M$ = {pair.kappa:.3g}")
    _tidy(ax)
    return fig


def plot_matrix(M, ax=None, title: Optional[str] = None, cmap: str = "RdBu_r", part: str = "auto",
                colorbar: bool = True):
    """Heatmap of a matrix (for example the output of ``pair.transform``).

    part : "auto" (real part if the matrix is real, modulus if complex), "real", "imag" or "abs".
    A diverging colour scale centred on 0 is used for signed data.
    """
    M = np.asarray(M)
    if part == "auto":
        part = "abs" if np.iscomplexobj(M) and np.abs(M.imag).max() > 1e-12 else "real"
    data = {"real": M.real, "imag": M.imag, "abs": np.abs(M)}[part]
    fig, ax = _axes(ax, figsize=(4.4, 3.6))
    if part == "abs":
        im = ax.imshow(data, cmap="viridis", interpolation="nearest")
    else:
        v = np.abs(data).max() or 1.0
        im = ax.imshow(data, cmap=cmap, norm=_mcolors.TwoSlopeNorm(0, -v, v), interpolation="nearest")
    ax.set(xlabel="column", ylabel="row", title=title or f"{part} part, shape {M.shape}")
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=0.85)
    return fig


def plot_vector(x, ax=None, title: Optional[str] = None, kind: str = "auto", labels: Optional[Sequence] = None):
    """Bar chart of a vector or of the amplitudes of a state.

    kind : "auto" (signed bars for real x; for complex x, |x_k| coloured by phase), "abs", or
        "prob" (|x_k|^2 / ||x||^2).
    """
    x = np.asarray(x).ravel()
    fig, ax = _axes(ax)
    k = np.arange(len(x))
    if kind == "prob":
        ax.bar(k, np.abs(x) ** 2 / np.sum(np.abs(x) ** 2), color=_BLUE)
        ax.set_ylabel("probability")
    elif kind == "abs" or (kind == "auto" and np.iscomplexobj(x) and np.abs(x.imag).max() > 1e-12):
        ph = (np.angle(x) + np.pi) / (2 * np.pi)
        ax.bar(k, np.abs(x), color=plt.cm.twilight(ph))
        ax.set_ylabel("$|x_k|$ (colour: phase)")
    else:
        ax.bar(k, x.real, color=np.where(x.real >= 0, _BLUE, _ORANGE))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("$x_k$")
    if labels is not None:
        ax.set_xticks(k, labels, rotation=90 if len(k) > 8 else 0)
    ax.set(xlabel="index $k$", title=title or f"vector of length {len(x)}")
    _tidy(ax)
    return fig


def plot_qpe(estimate, pair: Optional[Pair] = None, ax=None):
    """Phase-estimation outcome distribution (from ``qpsvt.estimate_spectrum``) over the cosine c,
    with the true cosines of ``pair`` as dashed lines if it is given."""
    fig, ax = _axes(ax)
    c = estimate.c
    order = np.argsort(c)
    cs, ps = c[order], estimate.probs[order]
    uniq, inv = np.unique(np.round(cs, 12), return_inverse=True)       # +-phase give the same c
    w = np.bincount(inv, weights=ps)
    keep = w > 1e-6 * w.max()
    ax.vlines(uniq[keep], 0, w[keep], color=_BLUE, lw=2.2, label="QPE outcome probability")
    if pair is not None:
        for i, ci in enumerate(pair.c):
            ax.axvline(ci, color=_ORANGE, ls="--", lw=1.0, label="true $c_i$" if i == 0 else None)
    lab = "sampled frequencies" if estimate.samples is not None else "exact distribution"
    ax.set(xlabel="cosine $c$", ylabel="probability", xlim=(-0.02, 1.02),
           title=f"{lab}, {estimate.queries} walk steps per shot")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _tidy(ax)
    return fig


def plot_backends(pair: Pair, poly, backends: Optional[Sequence[str]] = None, degree: Optional[int] = None,
                  ax=None):
    """Max error of each backend against the exact GSVD result, on a log scale.

    backends : names to compare (default: the built-in backends that support the polynomial's parity;
        qiskit and full_stack only for pairs with m + p <= 16).
    """
    p = as_polynomial(poly, degree)
    if backends is None:
        builtin = ("reduced", "projector", "polar", "qiskit", "full_stack")
        backends = [b for b in builtin if b in _backends.available_backends()
                    and p.parity in _backends.get_backend(b)["parities"]]
        if pair.m + pair.p > 16:                               # full-unitary simulators: small pairs only
            backends = [b for b in backends if b not in ("qiskit", "full_stack")]
    ref = pair.transform(p, backend="exact")
    errs = [max(np.abs(pair.transform(p, backend=b) - ref).max(), 1e-17) for b in backends]
    fig, ax = _axes(ax)
    ax.bar(backends, errs, color=_BLUE)
    ax.set_yscale("log")
    for i, e in enumerate(errs):
        ax.text(i, e * 1.6, f"{e:.1e}", ha="center", fontsize=8)
    ax.set(ylabel="max |backend - exact|", title=f"{p.name}, degree {p.degree}", ylim=(min(errs) / 10, max(errs) * 30))
    _tidy(ax)
    return fig


def plot_training(losses: Sequence[float], ax=None, title: str = "training loss"):
    """Loss curve, for example from training ``qpsvt.nn.PairFilter`` phases."""
    fig, ax = _axes(ax)
    ax.semilogy(np.arange(len(losses)), np.asarray(losses, dtype=float), color=_BLUE, lw=1.4)
    ax.set(xlabel="step", ylabel="loss", title=title)
    _tidy(ax)
    return fig
