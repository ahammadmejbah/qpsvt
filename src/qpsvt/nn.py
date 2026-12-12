"""Differentiable QSP phases with PyTorch (optional: ``pip install "qpsvt[torch]"``).

The trainable parameters are the QSP phases themselves, so whatever the optimiser reaches is a
polynomial a quantum computer can implement (|p| <= 1 and definite parity hold by construction).
After training, hand the phases to any backend::

    import torch, qpsvt
    from qpsvt.nn import PairFilter

    pair = qpsvt.Pair(A, B)
    model = PairFilter(pair, degree=21)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        loss = ((model() @ x - target) ** 2).sum()
        loss.backward()
        opt.step()

    qpsvt.PairSVT(phases=model.phases_numpy())(pair)     # same matrix, simulated as a circuit
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as e:                                     # pragma: no cover
    raise ImportError("qpsvt.nn needs PyTorch: pip install 'qpsvt[torch]'") from e

from .pair import Pair
from .qsp import solve_phases

__all__ = ["qsp_polynomial", "QSPPolynomial", "PairFilter"]


def _full(half: torch.Tensor, degree: int) -> torch.Tensor:
    if degree % 2 == 1:
        return torch.cat([half, half.flip(0)])
    return torch.cat([half, half[:-1].flip(0)])


def qsp_polynomial(x: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Re <0|U_Wx(x)|0> for Wx phases phi_0..phi_d, differentiable in both x and phases."""
    x = x.to(torch.float64)
    phases = phases.to(torch.float64)
    s = torch.sqrt(torch.clamp(1 - x * x, min=0.0))
    r0 = torch.exp(1j * phases[0]) * torch.ones_like(x, dtype=torch.complex128)
    r1 = torch.zeros_like(r0)
    for p in phases[1:]:
        a = r0 * x + r1 * (1j * s)
        b = r0 * (1j * s) + r1 * x
        r0 = a * torch.exp(1j * p)
        r1 = b * torch.exp(-1j * p)
    return r0.real


class QSPPolynomial(nn.Module):
    """A degree-d polynomial parametrised by symmetric QSP phases (d//2 + 1 free parameters).

    init: "default" (phi_0 = pi/4, others 0), a NumPy array of full phases, or a callable target
    (phases are then solved to match it, a warm start).
    """

    def __init__(self, degree: int, init="default"):
        super().__init__()
        self.degree = int(degree)
        dt = (self.degree + 2) // 2
        if isinstance(init, str) and init == "default":
            half = np.zeros(dt)
            half[0] = math.pi / 4
        elif callable(init):
            full, _ = solve_phases(init, self.degree)
            half = full[:dt]
        else:
            full = np.asarray(init, dtype=float)
            if len(full) != self.degree + 1:
                raise ValueError(f"expected {self.degree + 1} phases")
            half = full[:dt]
        self.half_phases = nn.Parameter(torch.tensor(half, dtype=torch.float64))

    @property
    def parity(self) -> int:
        return self.degree % 2

    def phases(self) -> torch.Tensor:
        return _full(self.half_phases, self.degree)

    def phases_numpy(self) -> np.ndarray:
        return self.phases().detach().cpu().numpy().copy()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return qsp_polynomial(torch.as_tensor(x, dtype=torch.float64), self.phases())

    def to_polynomial(self):
        """The current polynomial as a :class:`qpsvt.poly.Polynomial` (with these phases attached)."""
        from .poly import from_phases
        return from_phases(self.phases_numpy())

    def extra_repr(self):
        return f"degree={self.degree}, parity={'odd' if self.parity else 'even'}"


class PairFilter(nn.Module):
    """Trainable pair transformation: forward() returns U p(C) W* (odd degree) or W p(C) W* (even).

    The GSVD of the pair is computed once (NumPy) and stored as buffers; only the phases train.
    """

    def __init__(self, pair: Pair, degree: int, init="default"):
        super().__init__()
        if not isinstance(pair, Pair):
            pair = Pair(*pair)
        self.qsp = QSPPolynomial(degree, init)
        g = pair.gsvd()
        if degree % 2 == 1:
            left, c, right = g.U, g.c, g.W
        else:
            _, c_, Wh = np.linalg.svd(g.Q[: g.m], full_matrices=True)
            c = np.zeros(pair.n)
            c[: len(c_)] = np.clip(c_, 0, 1)
            Prow = g.Q.conj().T @ g.Q
            right = Prow @ Wh.conj().T
            left = right
        cdt = torch.complex128 if np.iscomplexobj(left) or np.iscomplexobj(right) else torch.float64
        self.register_buffer("left", torch.tensor(np.ascontiguousarray(left), dtype=cdt))
        self.register_buffer("right", torch.tensor(np.ascontiguousarray(right), dtype=cdt))
        self.register_buffer("c", torch.tensor(np.ascontiguousarray(c), dtype=torch.float64))

    def filter_values(self) -> torch.Tensor:
        """p(c_i) for each cosine."""
        return self.qsp(self.c)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        pc = self.filter_values().to(self.left.dtype)
        Y = (self.left * pc) @ self.right.conj().T
        return Y if x is None else Y @ x

    def phases_numpy(self) -> np.ndarray:
        return self.qsp.phases_numpy()

    def to_polynomial(self):
        return self.qsp.to_polynomial()
