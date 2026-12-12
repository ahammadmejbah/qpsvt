"""Quantum signal processing (QSP) phase factors.

Wx convention:  U_Wx(x; phi_0..phi_d) = e^{i phi_0 Z} prod_{k=1}^{d} [ W(x) e^{i phi_k Z} ],
                W(x) = [[x, i sqrt(1-x^2)], [i sqrt(1-x^2), x]].
For symmetric phases, Re <0|U_Wx|0> = f(x) for a real polynomial f of degree d and parity d mod 2
with |f| < 1 on [-1, 1].

Reflection convention (used for QSVT with a pair of projectors):
                U_R(x; psi_1..psi_d) = prod_{j=1}^{d} [ e^{i psi_j Z} R(x) ],
                R(x) = [[x, sqrt(1-x^2)], [sqrt(1-x^2), -x]].
wx_to_reflection converts phases so that <0|U_R|0> = <0|U_Wx|0>.

The phase solver is the symmetric least-squares method of Dong, Meng, Whaley and Lin
(Phys. Rev. A 103, 042419, 2021), here with scipy's least_squares.
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import least_squares

Z = np.diag([1.0, -1.0])


def _rz(phi):
    return np.diag([np.exp(1j * phi), np.exp(-1j * phi)])


def _W(x):
    s = np.sqrt(max(0.0, 1.0 - x * x))
    return np.array([[x, 1j * s], [1j * s, x]])


def _R(x):
    s = np.sqrt(max(0.0, 1.0 - x * x))
    return np.array([[x, s], [s, -x]], dtype=complex)


def qsp_wx(x, phases):
    """<0|U_Wx(x)|0> for Wx phases (phi_0..phi_d)."""
    U = _rz(phases[0])
    Wx = _W(x)
    for p in phases[1:]:
        U = U @ Wx @ _rz(p)
    return U[0, 0]


def qsp_wx_many(xs, phases):
    """Vectorised <0|U_Wx(x)|0> for an array of x."""
    xs = np.asarray(xs, dtype=float)
    s = np.sqrt(np.clip(1.0 - xs * xs, 0.0, None))
    W = np.empty((len(xs), 2, 2), dtype=complex)
    W[:, 0, 0] = xs
    W[:, 1, 1] = xs
    W[:, 0, 1] = 1j * s
    W[:, 1, 0] = 1j * s
    # carry only the first row of the product: row vector r = <0| U
    r = np.zeros((len(xs), 2), dtype=complex)
    r[:, 0] = np.exp(1j * phases[0])
    for p in phases[1:]:
        r = np.einsum("ni,nij->nj", r, W)
        r[:, 0] *= np.exp(1j * p)
        r[:, 1] *= np.exp(-1j * p)
    return r[:, 0]


def qsp_reflection(x, psi):
    """<0|U_R(x)|0> for reflection phases (psi_1..psi_d)."""
    U = np.eye(2, dtype=complex)
    Rx = _R(x)
    for p in psi:
        U = U @ _rz(p) @ Rx
    return U[0, 0]


def wx_to_reflection(phases):
    """Convert Wx phases (d+1 of them) into reflection phases (d of them)."""
    phases = np.asarray(phases, dtype=float)
    d = len(phases) - 1
    psi = np.empty(d)
    psi[0] = phases[0] + phases[-1] + (d - 1) * np.pi / 2
    psi[1:] = phases[1:-1] - np.pi / 2
    return psi


def cheb_coeffs(f, degree, parity=None):
    """Chebyshev coefficients of f up to `degree`; zero the wrong parity if `parity` is 0 or 1."""
    cf = C.chebinterpolate(f, degree)
    if parity is not None:
        cf[(np.arange(len(cf)) % 2) != parity] = 0.0
    return cf


def solve_phases(target, degree, maxiter=2000, tol=1e-12):
    """Symmetric Wx phases phi_0..phi_d with Re <0|U_Wx(x)|0> = target(x).

    target: a callable, or Chebyshev coefficients (array). It must have parity degree % 2
    and |target| < 1 on [-1, 1] (scale it by about 0.9 if needed).
    Returns (phases, max_error_on_check_grid).
    """
    d = int(degree)
    if callable(target):
        cf = cheb_coeffs(target, d, parity=d % 2)
    else:
        cf = np.zeros(d + 1)
        cf[: len(target)] = target
    f = lambda x: C.chebval(x, cf)

    dt = (d + 2) // 2                                   # number of free (symmetric) phases
    nodes = np.cos((2 * np.arange(1, dt + 1) - 1) * np.pi / (4 * dt))   # positive Chebyshev nodes
    fx = f(nodes)

    def full(half):
        if d % 2 == 1:
            return np.concatenate([half, half[::-1]])
        return np.concatenate([half, half[-2::-1]])

    def resid(half):
        return qsp_wx_many(nodes, full(half)).real - fx

    half0 = np.zeros(dt)
    half0[0] = np.pi / 4
    sol = least_squares(resid, half0, xtol=tol, ftol=tol, gtol=tol, max_nfev=maxiter)
    phases = full(sol.x)
    grid = np.linspace(-1, 1, 401)
    err = np.max(np.abs(qsp_wx_many(grid, phases).real - f(grid)))
    return phases, err
