"""Circuit-level construction of the two-projector QPSVT in Qiskit (small sizes).

Registers (Qiskit little-endian order):
    system qubits 0..n_sys-1  hold C^N, N = 2^n_sys >= m + p (B is padded with zero rows)
    qubit n_sys               ancilla for the projector-controlled phases
    qubit n_sys + 1           LCU qubit that takes the real part of the QSP polynomial

Projector-controlled phase  exp(i phi (2 Pi - I)):
    C_Pi = Pi (x) X + (I - Pi) (x) I  (an oracle gate),  RZ(2 phi) on the ancilla,  C_Pi again.

The two projector oracles (Pi_top and P = projector onto range(M)) are given here as exact
unitary gates. On a fault-tolerant device C_P would itself be built by QSVT on a block encoding
of M (see transform.reflection_polynomial); that layer is not simulated here.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate, RZGate
from qiskit.quantum_info import Operator

from .linalg import projectors
from .qsp import solve_phases, wx_to_reflection


def _padded_projectors(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    m, n = A.shape
    N = 1 << int(np.ceil(np.log2(m + B.shape[0])))
    Bpad = np.vstack([B, np.zeros((N - m - B.shape[0], n))])
    P, Pi, M = projectors(A, Bpad)
    return P, Pi, M, int(np.log2(N))


def _controlled_projector_gate(Pi, label):
    N = Pi.shape[0]
    I = np.eye(N)
    C = np.block([[I - Pi, Pi], [Pi, I - Pi]])        # ancilla is the high bit
    return UnitaryGate(C, label=label)


def build_circuit(A, B, phases):
    """QuantumCircuit for Re P^(SV) of the projector pair (Pi_top, P), odd degree.

    phases: Wx phases (phi_0..phi_d) from qsp.solve_phases.
    Returns (circuit, n_sys, m).
    """
    P, Pi, _, n_sys = _padded_projectors(A, B)
    m = np.asarray(A).shape[0]
    psi = wx_to_reflection(np.asarray(phases))
    psi_conj = wx_to_reflection(-np.asarray(phases))
    if len(psi) % 2 == 0:
        raise ValueError("odd degree only")
    anc, lcu = n_sys, n_sys + 1
    sys_and_anc = list(range(n_sys)) + [anc]
    C_top = _controlled_projector_gate(Pi, "C_Pitop")
    C_P = _controlled_projector_gate(P, "C_P")

    qc = QuantumCircuit(n_sys + 2)
    qc.h(lcu)
    # operator product O = prod_j exp(i psi_j R_j): the rightmost factor acts first,
    # so the circuit applies j = d, d-1, ..., 1
    for j in reversed(range(len(psi))):
        C = C_top if j % 2 == 0 else C_P
        qc.append(C, sys_and_anc)
        qc.append(RZGate(2 * psi[j]).control(1, ctrl_state=0), [lcu, anc])
        qc.append(RZGate(2 * psi_conj[j]).control(1, ctrl_state=1), [lcu, anc])
        qc.append(C, sys_and_anc)
    qc.h(lcu)
    return qc, n_sys, m


def circuit_block(A, B, f=None, degree=None, phases=None):
    """Simulate the circuit and return the m x N block Pi_top O P (ancilla and LCU qubit in |0>).

    Comparable with transform.qpsvt_two_projector (whose block has m + p columns; here
    the extra zero-padding columns are included and are zero).
    """
    if phases is None:
        phases, _ = solve_phases(f, degree)
    qc, n_sys, m = build_circuit(A, B, phases)
    U = Operator(qc).data
    N = 1 << n_sys
    O = U[:N, :N]                         # ancilla = 0 and LCU = 0 on input and output
    P, Pi, _, _ = _padded_projectors(A, B)
    return (Pi @ O @ P)[:m], qc
