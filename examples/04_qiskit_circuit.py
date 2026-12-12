"""Build the two-projector QPSVT circuit in Qiskit and check it against the reference.

Needs: pip install "qpsvt[qiskit]"
"""
import numpy as np

import qpsvt
from qpsvt.circuit import build_circuit

pair = qpsvt.Pair.random(m=4, p=4, n=3, seed=7)
f = qpsvt.poly.erf(3.0, 7)
qc, n_sys, m = build_circuit(pair.A, pair.B, f.phases)
print(qc.draw(fold=120))
out = pair.transform(f, backend="qiskit")
print("max |circuit - reference| =", np.abs(out - pair.transform(f, backend="exact")).max())
