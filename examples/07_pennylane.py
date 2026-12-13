"""Run QPSVT as a PennyLane circuit, check it, and train the QSP phases with PennyLane autograd.

Needs: pip install "qpsvt[pennylane]"
"""
import numpy as np
import pennylane as qml

import qpsvt
from qpsvt.pennylane import PairQSVT, train_phases

pair = qpsvt.Pair.random(m=4, p=4, n=3, seed=7)
f = qpsvt.poly.erf(3.0, 9)

# 1. The circuit: qml.QSVT with PCPhase projectors, plus one qubit for the real part.
circ = PairQSVT(pair)
print(circ)


@qml.qnode(circ.device)
def run():
    circ.ops(f.phases, native=True)
    return qml.state()


print(qml.draw(run)())
print(circ.specs(f.phases).resources.gate_types)

# 2. It agrees with the classical reference, as a matrix and on a state.
ref = pair.transform(f, backend="exact")
print("max |pennylane - exact| =", np.abs(pair.transform(f, backend="pennylane") - ref).max())
x = np.array([0.3, -1.0, 0.5])
print("U f(C) W* x from the QNode state:", np.round(circ(f.phases, x), 6))
print("success probability:", float(circ.success_probability(f.phases, x)))

# 2b. As on hardware: 20 000 shots on lightning.qubit, and a parameter-shift gradient.
hw = PairQSVT(pair, device=qml.device("lightning.qubit", wires=circ.wires))
probs, success = hw.output_probabilities(f.phases, x, shots=20000)
print("sampled output probabilities:", np.round(probs, 3), " success:", float(success))
from pennylane import numpy as pnp  # noqa: E402

grad = qml.jacobian(lambda ph: hw.output_probabilities(ph, x, diff_method="parameter-shift")[1])
print("d success / d phases (parameter-shift):", np.round(grad(pnp.array(f.phases, requires_grad=True)), 4))

# 3. Train phases so that the circuit implements 0.8 x^3 on the generalized cosines.
target = pair.transform(qpsvt.poly.from_function(lambda t: 0.8 * t ** 3, 5), backend="exact")
loss = lambda c, ph: qml.math.sum((c.matrix(ph) - target) ** 2)
p, history = train_phases(circ, loss, degree=5, steps=150, stepsize=0.1)
print(f"loss {history[0]:.3e} -> {history[-1]:.3e}")
print("trained phases on the 'reduced' simulator vs the circuit:",
      np.abs(pair.transform(p, backend="reduced") - pair.transform(p, backend="pennylane")).max())
