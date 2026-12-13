"""qpsvt: quantum pairwise singular value transformation.

Transform the generalized singular values of a matrix pair (A, B), with B allowed to be singular,
and estimate divergences between two quantum states, without inverting either one.

Quick start::

    import qpsvt
    A, B = qpsvt.datasets.blur_difference_pair(32)      # B is singular
    pair = qpsvt.Pair(A, B)
    f = qpsvt.poly.erf(k=3.0, degree=21)
    out = pair.transform(f)                             # U f(C) W*, simulated with QSP phases
    ref = pair.transform(f, backend="exact")            # classical reference

Main objects: :class:`Pair`, :class:`PairSVT`, the :mod:`qpsvt.poly` constructors,
:mod:`qpsvt.functional`, :mod:`qpsvt.divergences`, :func:`estimate_spectrum`, :class:`PairLDA`,
(with PyTorch installed) :mod:`qpsvt.nn` for trainable phases, and (with PennyLane installed)
:mod:`qpsvt.pennylane` for the circuit as ``qml.QSVT``.

The matrix-level reference functions of the research code (``gsvd``, ``qpsvt_two_projector``, ...)
are still exported under their old names.
"""
from . import backends, datasets, divergences, functional, poly
from ._version import __version__
from .backends import available_backends, get_default_backend, register_backend, set_default_backend
from .estimate import SpectrumEstimate, estimate_spectrum
from .examples import blur_difference_pair, random_pair
from .lda import PairLDA, lda_factors

# research-code (v1.1) API, unchanged
from .linalg import GSVD, c_from_projectors, feature_directions, gsvd, kappa_M, projectors, stack
from .modules import Compose, Module, PairSVT
from .pair import Pair, pair, psd_power
from .poly import Polynomial
from .qsp import cheb_coeffs, qsp_reflection, qsp_wx, qsp_wx_many, solve_phases, wx_to_reflection
from .spectrum import mu_from_phase, qpe_distribution, spectral_weights, walk_operator
from .transform import (
                        map_back,
                        naive_qpsvt,
                        qpsvt_even_exact,
                        qpsvt_even_reduced,
                        qpsvt_exact,
                        qpsvt_polar,
                        qpsvt_two_projector,
                        qpsvt_two_projector_reduced,
                        query_counts,
                        reflection_polynomial,
                        sign_sv,
                        stacked_tikhonov,
)

__all__ = [
    "__version__", "Pair", "pair", "Polynomial", "PairSVT", "Compose", "Module", "poly", "functional",
    "divergences", "datasets", "backends", "available_backends", "set_default_backend",
    "get_default_backend", "register_backend", "estimate_spectrum", "SpectrumEstimate", "PairLDA",
    "lda_factors", "psd_power",
    "stack", "kappa_M", "gsvd", "feature_directions", "projectors", "c_from_projectors", "GSVD",
    "solve_phases", "qsp_wx", "qsp_wx_many", "qsp_reflection", "wx_to_reflection", "cheb_coeffs",
    "qpsvt_exact", "qpsvt_two_projector", "qpsvt_two_projector_reduced", "qpsvt_even_reduced",
    "qpsvt_even_exact", "sign_sv", "qpsvt_polar", "reflection_polynomial", "map_back", "naive_qpsvt",
    "stacked_tikhonov", "query_counts", "blur_difference_pair", "random_pair", "walk_operator",
    "qpe_distribution", "mu_from_phase", "spectral_weights",
]
