"""Reusable transformation objects, in the style of ``torch.nn`` modules.

A :class:`PairSVT` holds one polynomial (and its cached QSP phases) and a backend. Build it once
and call it on many pairs::

    lowpass = qpsvt.PairSVT(qpsvt.poly.step(cut=0.5, width=0.05, degree=61))
    out1 = lowpass(pair1)
    out2 = lowpass(A2, B2)
"""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from . import backends as _backends
from .pair import Pair, as_polynomial
from .poly import Polynomial, from_phases

__all__ = ["Module", "PairSVT", "Compose"]


class Module:
    """Minimal base class: ``__call__`` forwards to ``forward``; ``repr`` shows ``extra_repr``."""

    def forward(self, *args, **kw):                         # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, *args, **kw):
        return self.forward(*args, **kw)

    def extra_repr(self) -> str:
        return ""

    def __repr__(self):
        return f"{type(self).__name__}({self.extra_repr()})"


def _as_pair(args) -> Pair:
    if len(args) == 1 and isinstance(args[0], Pair):
        return args[0]
    if len(args) == 2:
        return Pair(*args)
    raise TypeError("call with a Pair, or with (A, B)")


class PairSVT(Module):
    """Pair singular value transformation with a fixed polynomial.

    Give one of: a :class:`~qpsvt.poly.Polynomial`; a callable ``f`` with ``degree``; or QSP ``phases``.
    """

    def __init__(self, poly: Optional[Union[Polynomial, Callable]] = None, *, degree: Optional[int] = None,
                 phases=None, backend: Optional[str] = None):
        if phases is not None:
            if poly is not None:
                raise ValueError("give a polynomial or phases, not both")
            self.poly = from_phases(phases)
        elif poly is not None:
            self.poly = as_polynomial(poly, degree)
        else:
            raise ValueError("give a polynomial, (f, degree) or phases")
        if backend is not None:
            _backends.get_backend(backend)
        self.backend = backend

    @property
    def phases(self) -> np.ndarray:
        return self.poly.phases

    @property
    def degree(self) -> int:
        return self.poly.degree

    def to(self, backend: str) -> "PairSVT":
        """Same transformation on another backend (like ``module.to(device)``); returns self."""
        _backends.get_backend(backend)
        self.backend = backend
        return self

    def forward(self, *args) -> np.ndarray:
        return _as_pair(args).transform(self.poly, backend=self.backend)

    def apply(self, pair: Pair, x) -> np.ndarray:
        """Transformation applied to a vector (or the columns of a matrix) x in C^n."""
        return self(pair) @ np.asarray(x)

    def extra_repr(self):
        return f"{self.poly!r}, backend={self.backend or _backends.get_default_backend()!r}"


class Compose(Module):
    """Apply several PairSVT modules to the same pair and return their outputs as a list."""

    def __init__(self, *modules: PairSVT):
        self.modules = list(modules)

    def forward(self, *args):
        p = _as_pair(args)
        return [mod(p) for mod in self.modules]

    def __getitem__(self, i):
        return self.modules[i]

    def __len__(self):
        return len(self.modules)

    def extra_repr(self):
        return "\n  " + ",\n  ".join(repr(m) for m in self.modules) + "\n"
