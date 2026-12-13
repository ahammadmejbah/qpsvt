"""QPSVT as a PennyLane circuit (optional: ``pip install "qpsvt[pennylane]"``).

The two-projector QPSVT is ordinary QSVT, :class:`pennylane.QSVT`, applied to one unitary:

* ``V`` is an ``N x N`` unitary (``N = 2^n_sys >= m + p``) whose first ``r`` columns are the left
  singular vectors of ``M = [A; B]`` (``r = rank M``). Its top-left ``m x r`` block has the same
  singular values as the top block ``Q1`` of the polar factor, the cosines ``c_i``.
* The input-side projector-controlled phases are ``qml.PCPhase(phi, dim=r)`` and the output-side ones
  ``qml.PCPhase(phi, dim=m)``, so the projectors are ``Pi_r`` (onto ``range M``, in the basis of ``V``)
  and ``Pi_top`` (onto the rows of ``A``).
* One extra qubit takes the real part of the QSP polynomial (a linear combination of the sequence
  with the phases ``phi`` and the sequence for ``conj(p)``), as in :mod:`qpsvt.circuit`.

``PairQSVT.ops(phases, native=True)`` applies this as one ``qml.QSVT`` operation. The default,
``native=False``, applies the same sequence gate by gate (the order of ``qml.QSVT``'s own
decomposition), with the LCU-controlled phases written as ``PCPhase`` gates on the joint register,
so that it runs on any device (``lightning.qubit`` included) and supports parameter-shift gradients
and finite shots (:meth:`PairQSVT.output_probabilities`).

The phases are the Wx phases of :mod:`qpsvt.qsp` (``Polynomial.phases``), converted with
``qml.transform_angles(phases, "QSP", "QSVT")``. Everything is written with ``qml.math``, so the
phases can be trained with any PennyLane interface (autograd, JAX, PyTorch) by backpropagation::

    import qpsvt
    from qpsvt.pennylane import PairQSVT

    pair = qpsvt.Pair(A, B)
    circ = PairQSVT(pair)
    f = qpsvt.poly.erf(3.0, 21)
    circ.matrix(f.phases)                 # U f(C) W*, read off the circuit unitary
    y = circ(f.phases, x)                 # U f(C) W* x, from the state of a QNode
    qpsvt.Pair(A, B).transform(f, backend="pennylane")    # the same, as a backend

As in the Qiskit backend, ``V`` is built classically and loaded as a ``qml.QubitUnitary``: it stands in
for the block-encoding layer, which is not compiled here. Circuits are therefore for a handful of
qubits (``qml.specs`` gives the resource count).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

try:
    import pennylane as qml
except ImportError as e:                                     # pragma: no cover
    raise ImportError("qpsvt.pennylane needs PennyLane: pip install 'qpsvt[pennylane]'") from e

from .linalg import stack
from .pair import Pair

__all__ = ["PairQSVT", "qsvt_angles", "full_phases", "qsp_response", "train_phases"]


# ------------------------------------------------------------------------------ phases
def qsvt_angles(phases):
    """PennyLane QSVT angles (``qml.PCPhase`` convention) for Wx phases ``phi_0..phi_d``."""
    return qml.transform_angles(phases, "QSP", "QSVT")


def full_phases(half, degree: int):
    """Symmetric phase vector from its first ``degree // 2 + 1`` entries (any interface)."""
    half = qml.math.stack([half[i] for i in range(len(half))]) if isinstance(half, (list, tuple)) else half
    rev = qml.math.stack([half[i] for i in range(len(half) - 1, -1, -1)])
    if degree % 2 == 1:
        return qml.math.concatenate([half, rev])
    return qml.math.concatenate([half, rev[1:]])


def qsp_response(phases, x):
    """Re <0|U|0> of the PennyLane QSVT sequence on the 1-qubit block encoding RX(2 arccos x).

    Equals ``qpsvt.qsp_wx(x, phases).real``: a check that the phase conventions agree.
    """
    ang = qsvt_angles(phases)
    op = qml.QSVT(qml.RX(2 * np.arccos(x), wires=0), [qml.PCPhase(a, dim=1, wires=0) for a in ang])
    return qml.math.real(qml.matrix(op, wire_order=[0])[0, 0])


def _like(arr, ref):
    """A NumPy constant in the interface and complex dtype of ``ref`` (torch, jax, autograd, numpy)."""
    interface = qml.math.get_interface(ref)
    arr = np.asarray(arr, dtype=complex)
    if interface == "torch":
        import torch
        return torch.as_tensor(arr, device=ref.device)
    if interface == "numpy":
        return arr
    return qml.math.asarray(arr, like=interface)


# ------------------------------------------------------------------------------ circuit
class PairQSVT:
    """The QPSVT circuit of a pair in PennyLane.

    Parameters
    ----------
    pair : Pair or (A, B)
    real : bool
        Add the LCU qubit that takes the real part of the polynomial (default True). Without it the
        circuit implements the complex QSP polynomial ``<0|U_Wx|0>``.
    lcu_wire, system_wires :
        Wire labels. Default: ``lcu_wire = 0`` and ``system_wires = 1..n_sys`` (big-endian, so the
        basis state ``|k>`` of the system register is row ``k`` of ``M``).
    device : a PennyLane device for :meth:`qnode` (default ``default.qubit``).
    """

    def __init__(self, pair, real: bool = True, lcu_wire=0, system_wires: Optional[Sequence] = None,
                 device=None):
        if not isinstance(pair, Pair):
            pair = Pair(*pair)
        self.pair = pair
        M, _ = stack(pair.A, pair.B, pair.normalise)
        rows, n = M.shape
        Um, sv, Vh = np.linalg.svd(M, full_matrices=True)
        r = int(np.sum(sv > sv[0] * pair.rtol)) if len(sv) else 0
        self.n_sys = max(1, int(np.ceil(np.log2(rows))))
        N = 1 << self.n_sys
        V = np.eye(N, dtype=complex)
        V[:rows, :rows] = Um
        self.V = V
        self.Vr = Vh[:r].conj().T                            # n x r: right singular vectors of M
        self.m, self.n, self.r, self.N = pair.m, n, r, N
        self.real = bool(real)
        self.lcu_wire = lcu_wire if self.real else None
        if system_wires is None:
            start = 1 if self.real else 0
            system_wires = list(range(start, start + self.n_sys))
        if len(system_wires) != self.n_sys:
            raise ValueError(f"need {self.n_sys} system wires, got {len(system_wires)}")
        self.system_wires = list(system_wires)
        self.wires = ([self.lcu_wire] if self.real else []) + self.system_wires
        self.device = device if device is not None else qml.device("default.qubit", wires=self.wires)
        self._is_real = np.isrealobj(pair.A) and np.isrealobj(pair.B)

    # -- operators
    def block_encoding(self):
        """``qml.QubitUnitary`` for V (its top-left m x r block has singular values c_i)."""
        return qml.QubitUnitary(self.V, wires=self.system_wires)

    def _dim(self, j):
        return self.r if j % 2 == 0 else self.m

    def projectors(self, phases) -> list:
        """The projector-controlled phase operators of the sequence (controlled on the LCU qubit if real)."""
        a = qsvt_angles(phases)
        if not self.real:
            return [qml.PCPhase(a[j], dim=self._dim(j), wires=self.system_wires) for j in range(len(a))]
        b = qsvt_angles(-phases)                             # the phases of conj(p)
        lcu, sw = self.lcu_wire, self.system_wires
        return [qml.prod(qml.ctrl(qml.PCPhase(b[j], dim=self._dim(j), wires=sw), lcu, control_values=1),
                         qml.ctrl(qml.PCPhase(a[j], dim=self._dim(j), wires=sw), lcu, control_values=0))
                for j in range(len(a))]

    def _projector_gates(self, a, b, dim):
        """Apply ``|0><0| (x) PCPhase(a) + |1><1| (x) PCPhase(b)`` with gates that support parameter-shift.

        ``PCPhase(b)`` on the system, then ``ctrl0(PCPhase(t))`` with ``t = a - b``, written as
        ``e^{it/2} PCPhase(t, dim) PCPhase(-t/2, N)`` on the joint (LCU + system) register.
        """
        joint = [self.lcu_wire] + self.system_wires
        t = a - b
        qml.PCPhase(b, dim=dim, wires=self.system_wires)
        qml.PCPhase(t, dim=dim, wires=joint)
        qml.PCPhase(-t / 2, dim=self.N, wires=joint)
        qml.GlobalPhase(-t / 2, wires=joint)

    def ops(self, phases, native: bool = False):
        """Quantum function: apply the circuit (use inside your own QNode).

        ``native=False`` (default) applies the QSVT sequence gate by gate (``PCPhase``,
        ``QubitUnitary``, ``GlobalPhase``), which works with every device and differentiation method,
        including parameter-shift and shots. ``native=True`` applies one ``qml.QSVT`` operation with
        :meth:`projectors` (nicer drawings; with ``real=True`` only backprop and finite differences can
        differentiate it). Both give the same unitary.
        """
        if native:
            if self.real:
                qml.Hadamard(self.lcu_wire)
            qml.QSVT(self.block_encoding(), self.projectors(phases))
            if self.real:
                qml.Hadamard(self.lcu_wire)
            return
        a = qsvt_angles(phases)
        b = qsvt_angles(-phases) if self.real else None
        V, sw = self.V, self.system_wires

        def proj(j):
            if self.real:
                self._projector_gates(a[j], b[j], self._dim(j))
            else:
                qml.PCPhase(a[j], dim=self._dim(j), wires=sw)

        # the order of qml.QSVT.compute_decomposition: P0, (V, P1, V^dag), P2, (V, P3, V^dag), ..., V, P_last
        if self.real:
            qml.Hadamard(self.lcu_wire)
        k = len(a)
        proj(0)
        for j in range(1, k - 1, 2):
            qml.QubitUnitary(V, wires=sw)
            proj(j)
            qml.QubitUnitary(V.conj().T, wires=sw)
            proj(j + 1)
        if k % 2 == 0:
            qml.QubitUnitary(V, wires=sw)
            proj(k - 1)
        if self.real:
            qml.Hadamard(self.lcu_wire)

    def __repr__(self):
        return (f"PairQSVT(m={self.m}, n={self.n}, rank={self.r}, system_qubits={self.n_sys}, "
                f"real={self.real})")

    # -- outputs
    def _degree_parity(self, phases):
        return (len(phases) - 1) % 2

    def unitary(self, phases):
        """The full circuit unitary (``qml.matrix``), differentiable in the phases."""
        return qml.matrix(self.ops, wire_order=self.wires)(phases)

    def matrix(self, phases):
        """The transformed matrix read from the circuit unitary (LCU qubit in |0>).

        odd degree: the m x n matrix U p(C) W*;  even degree: the n x n matrix W p(C) W*.
        Same convention as ``Pair.transform``.
        """
        Ufull = self.unitary(phases)
        Vr = _like(self.Vr, Ufull)
        VrH = _like(self.Vr.conj().T, Ufull)
        if self._degree_parity(phases) == 1:
            out = qml.math.matmul(Ufull[: self.m, : self.r], VrH)
        else:
            out = qml.math.matmul(Vr, qml.math.matmul(Ufull[: self.r, : self.r], VrH))
        if self._is_real and self.real:
            out = qml.math.real(out)
        return out

    def _input_state(self, x):
        x = np.asarray(x)
        y = self.Vr.conj().T @ x                            # coordinates of x in range(M*)
        nrm = float(np.linalg.norm(y))
        if nrm == 0:
            raise ValueError("x is orthogonal to the row space of [A; B]")
        amp = np.zeros(self.N, dtype=complex)
        amp[: self.r] = y / nrm
        return amp, nrm

    def qnode(self, interface: str = "auto", diff_method: str = "best"):
        """QNode ``(phases, x) -> state`` that prepares x/|x| on the input subspace and runs the circuit."""
        def circuit(phases, amp):
            qml.StatePrep(amp, wires=self.system_wires)
            self.ops(phases)
            return qml.state()
        return qml.QNode(circuit, self.device, interface=interface, diff_method=diff_method)

    def __call__(self, phases, x, interface: str = "auto"):
        """U p(C) W* x (odd) or W p(C) W* x (even), read from the output state; differentiable in phases."""
        amp, nrm = self._input_state(x)
        state = self.qnode(interface)(phases, amp)
        if self._degree_parity(phases) == 1:
            out = state[: self.m] * nrm
        else:
            out = qml.math.tensordot(_like(self.Vr, state), state[: self.r], axes=1) * nrm
        if self._is_real and self.real and np.isrealobj(x):
            out = qml.math.real(out)
        return out

    def success_probability(self, phases, x):
        """Probability of the post-selection (LCU qubit 0, output in the right subspace) for input x."""
        amp, _ = self._input_state(x)
        state = self.qnode()(phases, amp)
        k = self.m if self._degree_parity(phases) == 1 else self.r
        return qml.math.sum(qml.math.abs(state[:k]) ** 2)

    def output_probabilities(self, phases, x, shots: Optional[int] = None, diff_method: str = "best"):
        """Measured version of :meth:`__call__`, as on hardware.

        Prepares x, runs the circuit and measures ``qml.probs`` on all wires (``shots`` samples, or exact
        if None). Returns ``(probs, success)``: ``probs[k]`` is the probability of the LCU qubit in |0>
        and output basis state k (k < m for odd degree, < r for even), and ``success`` their sum. For odd
        degree ``probs * |y|^2`` estimates ``|U p(C) W* x|^2`` entrywise (``y`` = the part of x in the row
        space of M). Differentiable with parameter-shift.
        """
        amp, _ = self._input_state(x)

        def circuit(ph):
            qml.StatePrep(amp, wires=self.system_wires)
            self.ops(ph)
            return qml.probs(wires=self.wires)

        q = qml.QNode(circuit, self.device, diff_method=diff_method)
        if shots is not None:
            q = qml.set_shots(q, shots=shots)
        pr = q(phases)
        k = self.m if self._degree_parity(phases) == 1 else self.r
        probs = pr[:k]
        return probs, qml.math.sum(probs)

    def specs(self, phases, native: bool = False, max_expansion: Optional[int] = None):
        """``qml.specs`` resource summary of the circuit.

        ``native=False`` counts the gate-level sequence (``PCPhase``, ``QubitUnitary``, ...);
        ``native=True`` counts one ``qml.QSVT``. ``max_expansion`` decomposes that many levels first.
        """
        def circ():
            self.ops(phases, native=native)
            return qml.state()
        q = qml.QNode(circ, self.device)
        if max_expansion is not None:
            q = qml.transforms.decompose(q, max_expansion=max_expansion)
        return qml.specs(q)()


# ------------------------------------------------------------------------------ training
def train_phases(pair, loss_fn: Callable, degree: int, steps: int = 200, stepsize: float = 0.05,
                 init=None, verbose: bool = False):
    """Learn symmetric QSP phases with PennyLane autograd and ``qml.AdamOptimizer``.

    ``loss_fn(circuit, phases)`` gets the :class:`PairQSVT` and the full phase vector and returns a scalar,
    for example ``lambda c, ph: ((c.matrix(ph) - target) ** 2).sum()``.
    ``init``: None (phi_0 = pi/4, others 0), a full phase vector, or a Polynomial (warm start).

    Returns ``(polynomial, history)``: the trained phases as a :class:`qpsvt.poly.Polynomial` (ready
    for any backend) and the list of losses.
    """
    from pennylane import numpy as pnp

    from .poly import Polynomial, from_phases

    circ = pair if isinstance(pair, PairQSVT) else PairQSVT(pair)
    dt = degree // 2 + 1
    if init is None:
        half = np.zeros(dt)
        half[0] = np.pi / 4
    else:
        full = init.phases if isinstance(init, Polynomial) else np.asarray(init, dtype=float)
        if len(full) != degree + 1:
            raise ValueError(f"expected {degree + 1} phases")
        half = full[:dt]
    half = pnp.array(half, requires_grad=True)
    cost = lambda h: loss_fn(circ, full_phases(h, degree))
    opt = qml.AdamOptimizer(stepsize)
    history = []
    for step in range(steps):
        half, val = opt.step_and_cost(cost, half)
        history.append(float(val))
        if verbose and step % max(1, steps // 10) == 0:
            print(f"step {step:4d}  loss {float(val):.4e}")
    return from_phases(np.asarray(full_phases(np.asarray(half), degree))), history
