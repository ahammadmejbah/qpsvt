"""Polynomials that a QSVT circuit can implement.

A :class:`Polynomial` is a real polynomial on [-1, 1] stored in the Chebyshev basis, with a
definite parity (odd or even) and sup-norm below 1. Those are exactly the conditions under which
quantum signal processing (QSP) phases exist, and the phases are computed lazily and cached.

Constructors for the filters used in the paper are module-level functions (each one is shrunk
slightly if its interpolant overshoots 0.995, so that QSP phases always exist)::

    import qpsvt
    p = qpsvt.poly.erf(k=3.0, degree=21)          # odd, smooth sign-like filter
    p = qpsvt.poly.from_function(f, degree=21)    # any function, parity inferred from degree
    p = qpsvt.poly.from_phases(phases)            # whatever a set of QSP phases implements
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.special import erf as _erf
from scipy.special import erfcinv as _erfcinv

from .qsp import qsp_wx_many, solve_phases

__all__ = ["Polynomial", "from_function", "from_coefficients", "from_phases", "erf", "sign",
           "threshold", "step", "power", "identity"]

_GRID = np.cos(np.linspace(0, np.pi, 4001))


class Polynomial:
    """Real polynomial p on [-1, 1] with definite parity, in the Chebyshev basis.

    Calling it evaluates p (NumPy broadcasting). ``phases`` gives symmetric Wx-convention QSP
    phases (phi_0 .. phi_d) with Re <0|U_Wx(x)|0> = p(x); they are solved on first use and cached.
    """

    def __init__(self, coeffs, parity: Optional[int] = None, name: str = "Polynomial",
                 _phases: Optional[np.ndarray] = None):
        cf = np.array(coeffs, dtype=float).ravel()
        if cf.size == 0:
            raise ValueError("empty coefficient array")
        nz = np.nonzero(np.abs(cf) > 1e-14 * max(1.0, np.abs(cf).max()))[0]
        cf = cf[: (nz[-1] + 1) if nz.size else 1]
        if parity is None:
            has_even = np.any(np.abs(cf[0::2]) > 1e-14)
            has_odd = np.any(np.abs(cf[1::2]) > 1e-14)
            if has_even and has_odd:
                raise ValueError("polynomial has no definite parity; pass parity=0 or 1 to project it")
            parity = 1 if has_odd else 0
        parity = int(parity) % 2
        cf = cf.copy()
        cf[(np.arange(cf.size) % 2) != parity] = 0.0
        self._coeffs = cf
        self._parity = parity
        self.name = name
        self._phases = None if _phases is None else np.asarray(_phases, dtype=float)
        self._fit_error = 0.0 if _phases is not None else None

    # -------------------------------------------------------------------------- properties
    @property
    def coeffs(self) -> np.ndarray:
        """Chebyshev coefficients (a copy)."""
        return self._coeffs.copy()

    @property
    def degree(self) -> int:
        """Degree used for QSP: at least 1, and with the polynomial's parity."""
        d = len(self._coeffs) - 1
        if d < 1:
            d = 2 if self._parity == 0 else 1
        if d % 2 != self._parity:
            d += 1
        return d

    @property
    def parity(self) -> int:
        """1 for odd, 0 for even."""
        return self._parity

    @property
    def is_odd(self) -> bool:
        return self._parity == 1

    def sup_norm(self) -> float:
        """max |p(x)| on [-1, 1] (on a dense Chebyshev grid)."""
        return float(np.max(np.abs(C.chebval(_GRID, self._coeffs))))

    def __call__(self, x):
        return C.chebval(np.asarray(x, dtype=float), self._coeffs)

    # -------------------------------------------------------------------------- QSP
    @property
    def phases(self) -> np.ndarray:
        """Symmetric Wx phases phi_0..phi_d (solved once, then cached)."""
        if self._phases is None:
            s = self.sup_norm()
            if s >= 1.0:
                raise ValueError(f"|p| reaches {s:.4f} >= 1 on [-1, 1]: no QSP phases exist. "
                                 "Rescale it first, for example p * 0.9 or p.normalized().")
            cf = np.zeros(self.degree + 1)
            cf[: len(self._coeffs)] = self._coeffs
            self._phases, self._fit_error = solve_phases(cf, self.degree)
        return self._phases.copy()

    @property
    def fit_error(self) -> float:
        """Max error of the QSP phases against p on [-1, 1] (solves the phases if needed)."""
        self.phases
        return float(self._fit_error)

    # -------------------------------------------------------------------------- algebra
    def __mul__(self, scalar):
        if not np.isscalar(scalar):
            return NotImplemented
        return Polynomial(self._coeffs * float(scalar), self._parity, name=f"{scalar} * {self.name}")

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def normalized(self, target: float = 0.99) -> "Polynomial":
        """Rescale so that max |p| = target (< 1). Returns (a new polynomial); see ``.scale_factor``."""
        s = self.sup_norm()
        out = self * (target / s) if s > 0 else self
        out.scale_factor = target / s if s > 0 else 1.0
        return out

    def __repr__(self):
        par = "odd" if self.is_odd else "even"
        return f"Polynomial(name={self.name!r}, degree={self.degree}, parity={par}, sup={self.sup_norm():.4f})"


# ------------------------------------------------------------------------------ constructors
def _capped(p: Polynomial, cap: float = 0.995) -> Polynomial:
    """Named filters: if the interpolant overshoots past `cap` (Gibbs ripple), shrink it to `cap`."""
    s = p.sup_norm()
    if s <= cap:
        return p
    out = p * (cap / s)
    out.name = p.name
    return out


def from_coefficients(coeffs, parity: Optional[int] = None, name="Polynomial") -> Polynomial:
    """Polynomial from Chebyshev coefficients."""
    return Polynomial(coeffs, parity, name)


def from_function(f: Callable, degree: int, parity: Optional[int] = None, name: Optional[str] = None) -> Polynomial:
    """Chebyshev interpolant of f of the given degree, projected onto one parity.

    parity defaults to degree % 2. The result is not rescaled: check ``sup_norm()`` < 1.
    """
    degree = int(degree)
    parity = degree % 2 if parity is None else int(parity)
    cf = C.chebinterpolate(f, degree)
    cf[(np.arange(cf.size) % 2) != parity] = 0.0
    return Polynomial(cf, parity, name or getattr(f, "__name__", "f"))


def from_phases(phases, name: str = "from_phases") -> Polynomial:
    """The polynomial Re <0|U_Wx(x)|0> that symmetric Wx phases (phi_0..phi_d) implement."""
    phases = np.asarray(phases, dtype=float)
    d = len(phases) - 1
    nodes = np.cos(np.pi * (np.arange(d + 1) + 0.5) / (d + 1))
    vals = qsp_wx_many(nodes, phases).real
    cf = C.chebfit(nodes, vals, d)
    return Polynomial(cf, d % 2, name, _phases=phases)


def identity(scale: float = 0.99) -> Polynomial:
    """p(x) = scale * x (degree 1): returns U C W*, the cosine block itself."""
    return Polynomial([0.0, scale], 1, name="identity")


def erf(k: float = 3.0, degree: int = 21, scale: float = 0.8) -> Polynomial:
    """Odd smooth sign: scale * erf(k x)."""
    return _capped(from_function(lambda x: scale * _erf(k * x), degree, 1, name=f"erf(k={k})"))


def sign(gap: float, eps: float = 1e-6, degree: Optional[int] = None, scale: float = 0.99) -> Polynomial:
    """Odd approximation of scale * sgn(x), eps-accurate for |x| >= gap.

    Degree defaults to the smallest odd degree that meets eps on a dense grid (grows as log(1/eps)/gap).
    """
    k = 2 * _erfcinv(eps) / gap
    g = lambda x: scale * 0.5 * (_erf(k * (x - gap / 2)) + _erf(k * (x + gap / 2)))
    if degree is not None:
        return _capped(from_function(g, degree, 1, name=f"sign(gap={gap})"))
    xg = np.linspace(-1, 1, 8001)
    mask = np.abs(xg) >= gap
    for d in range(1, 20001, 2):
        p = from_function(g, d, 1, name=f"sign(gap={gap})")
        pv = p(xg)
        if np.max(np.abs(pv[mask] - scale * np.sign(xg[mask]))) < 10 * eps and np.max(np.abs(pv)) < 1:
            return p
    raise RuntimeError("no polynomial found below degree 20000")


def threshold(cut: float, width: float, degree: int, low: float = 0.0, high: float = 0.99) -> Polynomial:
    """Even smooth step in |x|: about `low` for |x| < cut, `high` for |x| > cut, transition width ~ width."""
    g = lambda x: low + (high - low) * 0.5 * (1 + _erf((np.abs(x) - cut) / width))
    return _capped(from_function(g, degree, 0, name=f"threshold(cut={cut})"))


def step(cut: float, width: float, degree: int, scale: float = 0.99) -> Polynomial:
    """Odd smooth step: about 0 for |x| < cut and scale * sgn(x) beyond (keeps directions with c > cut)."""
    g = lambda x: scale * np.sign(x) * 0.5 * (1 + _erf((np.abs(x) - cut) / width))
    return _capped(from_function(g, degree, 1, name=f"step(cut={cut})"))


def power(alpha: float, degree: int, scale: float = 0.99) -> Polynomial:
    """Even approximation of scale * |x|^alpha (alpha > 0)."""
    return _capped(from_function(lambda x: scale * np.abs(x) ** alpha, degree, 0, name=f"|x|^{alpha}"))
