# PennyLane

`qpsvt.pennylane` builds the QPSVT circuit with PennyLane's own QSVT primitives, so a pair
transformation can be drawn, simulated, inspected with `qml.specs`, used inside your own QNodes,
and trained end to end with autograd, JAX or PyTorch.

```
pip install "qpsvt[pennylane]"
```

Tested with PennyLane 0.45.1 (with `lightning.qubit` 0.45), PyTorch 2.15 and JAX 0.7.1. PennyLane 0.45 supports
JAX 0.7.1 only: with newer JAX, `qml.math` fails on JAX arrays (`jax.core.is_concrete` was removed).

## How the circuit is built

The two-projector QPSVT is ordinary QSVT on one unitary.

* **Block encoding.** `V` is an `N x N` unitary (`N = 2^n_sys >= m + p`) whose first `r` columns
  are the left singular vectors of `M = [A; B]`, `r = rank M`. Its top-left `m x r` block has the
  same singular values as `Q1`, the top block of the polar factor of `M`: the generalized cosines
  `c_i`. It enters the circuit as `qml.QubitUnitary`.
* **Projectors.** The input-side phases are `qml.PCPhase(phi, dim=r)` (the projector onto
  `range M` in the basis of `V`) and the output-side ones `qml.PCPhase(phi, dim=m)` (the rows of
  `A`). `qml.QSVT(V, projectors)` alternates them.
* **Real part.** One extra qubit (wire 0 by default) runs the sequence for `p` and for `conj(p)`
  in superposition, so the block with that qubit in `|0>` is `Re p` applied to the cosines.
* **Phases.** `Polynomial.phases` are Wx phases; `qml.transform_angles(phases, "QSP", "QSVT")`
  converts them. `qpsvt.pennylane.qsp_response` checks the conventions on a one-qubit `RX`
  block encoding.

## Two forms of the same circuit

`circ.ops(phases, native=True)` applies one `qml.QSVT` operation whose projectors are
`qml.ctrl(qml.PCPhase(...))` pairs. It draws nicely, but PennyLane 0.45 cannot take a
parameter-shift gradient through a controlled `PCPhase` (`Controlled.parameter_frequencies`
fails), so with the LCU qubit it supports only backprop and finite differences.

`circ.ops(phases)` (the default) applies the same sequence gate by gate, in the order of
`qml.QSVT`'s own decomposition. Each LCU-controlled phase pair is written without `qml.ctrl`:

    |0><0| (x) PCPhase(a) + |1><1| (x) PCPhase(b)
        = PCPhase(b) on the system  .  e^{it/2} PCPhase(t, dim) PCPhase(-t/2, N) on LCU + system,   t = a - b

(the last factor is a `qml.GlobalPhase`). The two forms give the same unitary to 1e-15 (tested).
The gate-level form runs on `default.qubit` and `lightning.qubit`, with backprop,
parameter-shift and finite differences, and with finite shots. The adjoint method is not supported
(neither device implements it for `PCPhase` and `QubitUnitary`).

As in the Qiskit backend, `V` is computed classically. It stands in for the block-encoding layer
(which the `full_stack` backend simulates matrix-by-matrix), so these circuits are for a handful of
qubits.

## Usage

```python
import numpy as np
import pennylane as qml
import qpsvt
from qpsvt.pennylane import PairQSVT

pair = qpsvt.Pair.random(m=4, p=4, n=3, seed=7)
f = qpsvt.poly.erf(3.0, 9)

pair.transform(f, backend="pennylane")    # odd: U f(C) W*;  even: W f(C) W*

circ = PairQSVT(pair)                     # 1 LCU qubit + 3 system qubits
circ.matrix(f.phases)                     # the same matrix, from qml.matrix of the circuit
circ(f.phases, x)                         # U f(C) W* x, read from the QNode's output state
circ.success_probability(f.phases, x)     # probability of the post-selection
circ.specs(f.phases)                      # gate counts: PCPhase, QubitUnitary, GlobalPhase, Hadamard

# as on hardware: sampled output probabilities and a parameter-shift gradient
hw = PairQSVT(pair, device=qml.device("lightning.qubit", wires=circ.wires))
probs, success = hw.output_probabilities(f.phases, x, shots=20000)
grad = qml.jacobian(lambda ph: hw.output_probabilities(ph, x, diff_method="parameter-shift")[1])

@qml.qnode(qml.device("default.qubit"))
def my_circuit():
    circ.ops(f.phases)                    # use the circuit inside your own QNode
    return qml.probs(wires=circ.system_wires)
```

Wire labels can be chosen with `PairQSVT(pair, lcu_wire="lcu", system_wires=["a", "b", "c"])`.
`PairQSVT(pair, real=False)` drops the LCU qubit and implements the complex QSP polynomial.

## Training the phases

All operations go through `qml.math`, so the output is differentiable in the phases with any
interface: autograd, JAX and PyTorch by backpropagation on `default.qubit` (each is tested against
the others or against finite differences), and parameter-shift on any device.

```python
from qpsvt.pennylane import train_phases

target = pair.transform(qpsvt.poly.from_function(lambda t: 0.8 * t**3, 5), backend="exact")
loss = lambda c, ph: qml.math.sum((c.matrix(ph) - target) ** 2)
p, history = train_phases(pair, loss, degree=5, steps=150, stepsize=0.1)
pair.transform(p, backend="reduced")      # the trained phases run on every backend
```

The trainable parameters are the free half of a symmetric phase vector, so any point the
optimiser reaches is a valid QSP sequence (`|p| <= 1`, definite parity). With JAX or PyTorch pass
a `jax.numpy` array or a `torch.tensor` of phases to `circ.matrix` or `circ(...)` and differentiate
as usual.

See `examples/07_pennylane.py` for a complete script.
