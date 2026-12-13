"""Execution backends for pair transformations.

Every backend computes the same mathematical object for a :class:`~qpsvt.Pair` and a
:class:`~qpsvt.poly.Polynomial` p:

* odd p:  the m x n matrix U p(C) W*  (left and right generalized singular vectors), and
* even p: the n x n matrix W p(C) W* on the row space of M = [A; B],

but at different levels of simulation:

=============  =========================================================================  ======
name           what is simulated                                                          parity
=============  =========================================================================  ======
``exact``      classical GSVD, p applied to the cosines (reference; no QSP phases)         both
``reduced``    two-projector QSVT with the QSP phases, exactly, inside the invariant        both
               subspace span(range(Pi_top) + range(M)) (dimension <= m + n). Default.
``projector``  the same sequence on the full (m + p)-dimensional register, then map-back   odd
``polar``      ordinary QSVT on the top block of the polar factor Q = sgn(M)               odd
``qiskit``     a Qiskit circuit with projector oracles, simulated as an Operator            odd
``full_stack`` every layer from a block encoding of M (threshold QSVT reflection, LCU)     odd
``pennylane``  ``qml.QSVT`` circuit (PCPhase projectors, LCU real part), read from         both
               ``qml.matrix``; see :mod:`qpsvt.pennylane`
=============  =========================================================================  ======

``qiskit``, ``pennylane`` and ``full_stack`` simulate full unitaries and are only for a handful of qubits.
New backends can be added with :func:`register_backend`.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import transform as _t
from .full_stack import _qsvt_sequence, dilation
from .qsp import wx_to_reflection

__all__ = ["register_backend", "available_backends", "get_backend", "set_default_backend",
           "get_default_backend"]

_REGISTRY: Dict[str, dict] = {}
_DEFAULT = "reduced"


def register_backend(name: str, fn: Callable, parities=(0, 1), requires: str | None = None):
    """Register ``fn(pair, poly) -> ndarray`` under ``name`` for the given parities."""
    _REGISTRY[name] = {"fn": fn, "parities": tuple(parities), "requires": requires}


def available_backends() -> list:
    """Names of the backends whose optional dependencies are installed."""
    out = []
    for name, b in _REGISTRY.items():
        if b["requires"] is not None:
            try:
                __import__(b["requires"])
            except ImportError:
                continue
        out.append(name)
    return out


def set_default_backend(name: str):
    """Set the backend used when none is given (like ``torch.set_default_dtype``)."""
    global _DEFAULT
    get_backend(name)
    _DEFAULT = name


def get_default_backend() -> str:
    return _DEFAULT


def get_backend(name: str | None = None) -> dict:
    name = _DEFAULT if name is None else name
    if name not in _REGISTRY:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def run(pair, poly, backend: str | None = None) -> np.ndarray:
    b = get_backend(backend)
    name = _DEFAULT if backend is None else backend
    if poly.parity not in b["parities"]:
        kind = "odd" if poly.parity else "even"
        raise ValueError(f"backend {name!r} does not support {kind} polynomials; use 'reduced' or 'exact'")
    if b["requires"] is not None:
        try:
            __import__(b["requires"])
        except ImportError as e:
            raise ImportError(f"backend {name!r} needs {b['requires']}: pip install 'qpsvt[{b['requires']}]'") from e
    return b["fn"](pair, poly)


# ------------------------------------------------------------------------------ implementations
def _exact(pair, poly):
    if poly.is_odd:
        return _t.qpsvt_exact(pair.A, pair.B, poly, pair.normalise)
    return _t.qpsvt_even_exact(pair.A, pair.B, poly, pair.normalise)


def _reduced(pair, poly):
    if poly.is_odd:
        out, _ = _t.qpsvt_two_projector_reduced(pair.A, pair.B, phases=poly.phases, normalise=pair.normalise)
    else:
        out, _ = _t.qpsvt_even_reduced(pair.A, pair.B, phases=poly.phases, normalise=pair.normalise)
    return out


def _projector(pair, poly):
    block, _ = _t.qpsvt_two_projector(pair.A, pair.B, phases=poly.phases, normalise=pair.normalise)
    return _t.map_back(block, pair.A, pair.B, pair.normalise)


def _polar(pair, poly):
    g = pair.gsvd()
    m, n = g.m, g.Q.shape[1]
    S = max(m, n)
    X = np.zeros((S, S), dtype=complex)
    X[:m, :n] = g.Q[:m]
    U = dilation(X)
    ph = poly.phases
    O = 0.5 * (_qsvt_sequence(U, wx_to_reflection(ph)) + _qsvt_sequence(U, wx_to_reflection(-ph)))
    out = O[:m, :n]
    return out.real if np.isrealobj(g.Q) else out


def _qiskit(pair, poly):
    from .circuit import circuit_block
    block, _ = circuit_block(pair.A, pair.B, phases=poly.phases)
    Q = pair.gsvd().Q
    out = block[:, : Q.shape[0]] @ Q
    return out.real if np.isrealobj(Q) and np.abs(out.imag).max() < 1e-9 else out


def _full_stack(pair, poly):
    from .full_stack import full_stack_block
    from .linalg import gsvd
    if not pair.normalise:
        raise ValueError("the full_stack backend needs normalise=True")
    block, _ = full_stack_block(pair.A, pair.B, lambda x: poly(x), poly.degree)
    out = block @ gsvd(pair.A, pair.B).Q
    return out.real if np.isrealobj(pair.A) and np.isrealobj(pair.B) and np.abs(out.imag).max() < 1e-6 else out


register_backend("exact", _exact)
register_backend("reduced", _reduced)
register_backend("projector", _projector, parities=(1,))
register_backend("polar", _polar, parities=(1,))
register_backend("qiskit", _qiskit, parities=(1,), requires="qiskit")
def _pennylane(pair, poly):
    from .pennylane import PairQSVT
    return np.asarray(PairQSVT(pair).matrix(poly.phases))


register_backend("full_stack", _full_stack, parities=(1,))
register_backend("pennylane", _pennylane, requires="pennylane")
