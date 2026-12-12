"""Function-style API (like ``torch.nn.functional``): no objects to build.

    import qpsvt.functional as F
    out = F.pair_svt(A, B, f, degree=21)
"""
from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np

from .pair import Pair, as_polynomial
from .poly import Polynomial

__all__ = ["pair_svt", "generalized_singular_values", "kappa", "principal_angles", "filter_apply"]


def pair_svt(A, B, f: Union[Polynomial, Callable], degree: Optional[int] = None,
             backend: Optional[str] = None, normalise: bool = True) -> np.ndarray:
    """U f(C) W* (odd f) or W f(C) W* (even f) for the pair (A, B)."""
    return Pair(A, B, normalise=normalise).transform(as_polynomial(f, degree), backend=backend)


def filter_apply(A, B, x, f, degree: Optional[int] = None, backend: Optional[str] = None) -> np.ndarray:
    """pair_svt(A, B, f) @ x."""
    return pair_svt(A, B, f, degree, backend) @ np.asarray(x)


def generalized_singular_values(A, B) -> np.ndarray:
    """mu_i = c_i / s_i, descending; inf where B does not see a direction that A sees."""
    return Pair(A, B).mu


def kappa(A, B) -> float:
    """kappa_M of [A; B] (smallest NONZERO singular value in the denominator)."""
    return Pair(A, B).kappa


def principal_angles(A, B) -> np.ndarray:
    return Pair(A, B).principal_angles()
