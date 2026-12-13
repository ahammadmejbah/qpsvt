<div align="center">



### QPSVT: Quantum Pairwise Singular Value Transformation for Python

Transform the generalized spectrum of a matrix pair, and compare two quantum states,<br>
**without ever inverting either one.**

[![PyPI](https://img.shields.io/pypi/v/qpsvt.svg)](https://pypi.org/project/qpsvt/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://pypi.org/project/qpsvt/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-141%20passing-brightgreen.svg)](#testing)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25123691.svg)](https://doi.org/10.5281/zenodo.25123691)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

[Installation](#installation) ·
[Quick start](#quick-start) ·
[Core concepts](#core-concepts) ·
[User guide (PDF)](docs/qpsvt_user_guide.pdf) ·
[Examples](#examples) ·
[Citing](#citing)

<img src="https://raw.githubusercontent.com/ahammadmejbah/qpsvt/main/docs/assets/qpsvt_overview.png" alt="Generalized singular values of a pair with a singular B, a degree-61 step filter, and the transformed matrix U f(C) W*" width="100%">

</div>

---

## Why qpsvt?

Many problems are naturally about **two** matrices at once: a signal and its noise, a
between-class and a within-class scatter, two quantum states ρ and σ. The quantity you want lives
in the *generalized* spectrum of the pair (A, B), which classically means forming A B⁻¹. That
breaks down when B is singular or badly conditioned, which is exactly when it matters most.

**QPSVT** applies a polynomial directly to the generalized singular values of (A, B), using only
the stacked matrix M = [A; B]. No inverse is formed, B may be singular, and the cost is governed
by a single number, the condition number κ of M.

`qpsvt` is the reference implementation. It simulates the algorithm at every level, from the exact
GSVD down to a gate-level Qiskit circuit, behind one API designed to feel like **PyTorch**.

## Highlights

- 🧮 **One object, one call.** `qpsvt.Pair(A, B).transform(f)` gives you U f(C) W*.
- 🔁 **Six interchangeable backends.** From the exact classical GSVD to a full block-encoding stack, all switchable with `.to(backend)`, just like moving a model between devices.
- 🎛️ **Polynomial library with automatic QSP phases.** `erf`, `sign`, `step`, `threshold`, `power`, or any function you supply. Phases are solved on first use and cached.
- ⚛️ **Quantum state divergences with singular states.** D<sub>max</sub>, the Hilbert metric, geometric Rényi divergences and maximal f-divergences, even when σ is not full rank.
- 🔥 **Trainable QSP phases in PyTorch.** Learn a filter by gradient descent; anything the optimiser reaches is implementable by construction.
- 🔌 **Real circuits.** Export the transformation as a Qiskit circuit with projector oracles, or run it as a PennyLane `qml.QSVT` circuit with shots and parameter-shift gradients.
- 📊 **Plotting built in.** Spectra, filters, matrices, phase estimation and backend comparisons in one line each.
- ✅ **Thoroughly tested.** 141 tests on Linux and Windows, Python 3.10 to 3.13, with every backend checked against the exact result.

## Installation

```bash
pip install qpsvt
```

The core package needs only NumPy and SciPy. Optional extras add the heavier integrations:

| Command | Adds |
|---|---|
| `pip install "qpsvt[qiskit]"` | Qiskit circuit backend |
| `pip install "qpsvt[pennylane]"` | PennyLane circuits (`qpsvt.pennylane`) and the `pennylane` backend |
| `pip install "qpsvt[torch]"` | Trainable QSP phases (`qpsvt.nn`) |
| `pip install "qpsvt[plot]"` | Plotting (`qpsvt.plot`, matplotlib) |
| `pip install "qpsvt[all]"` | All of the above |

Requires Python 3.10 or later. To install from source:

```bash
git clone https://github.com/ahammadmejbah/qpsvt.git
cd qpsvt
pip install -e ".[all,test]"
```

## Quick start

```python
import qpsvt

# A blur matrix and a first-difference operator: B is singular, so A B⁻¹ does not exist.
A, B = qpsvt.datasets.blur_difference_pair(32)

pair = qpsvt.Pair(A, B)
print(pair)            # Pair(m=32, p=31, n=32, rank=32, kappa_M=3.42, dtype=float64)
pair.mu[:3]            # generalized singular values: [inf, 9.69, 4.20]

f = qpsvt.poly.erf(k=3.0, degree=21)          # an odd, smooth sign filter with |f| < 1

out = pair.transform(f)                       # quantum simulation with QSP phases
ref = pair.transform(f, backend="exact")      # classical GSVD reference
abs(out - ref).max()                          # 7.9e-15
```

That is the whole workflow: build a pair, pick a polynomial, transform. Everything else in the
package is a variation on these three steps.

## Core concepts

If you know PyTorch, you already know the shape of the API.

| PyTorch | qpsvt | What it is |
|---|---|---|
| `torch.tensor` | `qpsvt.Pair(A, B)` | A matrix pair. Caches its GSVD and exposes `c`, `s`, `mu`, `kappa`, `rank`, `projectors()` and `transform()` |
| `nn.Module` | `qpsvt.PairSVT(poly)` | A reusable transformation with fixed QSP phases, callable on many pairs |
| `nn.Sequential` | `qpsvt.Compose(...)` | Chain transformations |
| `nn.functional` | `qpsvt.functional` | Stateless functions: `pair_svt`, `kappa`, `generalized_singular_values`, … |
| devices (`.to("cuda")`) | backends (`.to("qiskit")`) | Where and how the transformation is simulated |
| `nn.Parameter` | `qpsvt.nn.PairFilter` | QSP phases as trainable parameters |
| `torchvision.datasets` | `qpsvt.datasets` | Test pairs and random quantum states |

### Polynomials

A `qpsvt.poly.Polynomial` is a real polynomial on [-1, 1] with definite parity and |p| < 1, which
are exactly the conditions for QSP phases to exist.

```python
from qpsvt import poly

poly.erf(k, degree)                   # odd smooth sign
poly.sign(gap, eps)                   # odd sign, eps-accurate for |x| >= gap (degree chosen for you)
poly.step(cut, width, degree)         # odd: keeps directions with c > cut
poly.threshold(cut, width, degree)    # even step in |x|
poly.power(alpha, degree)             # even |x|^alpha
poly.from_function(f, degree)         # any function you like
poly.from_phases(phases)              # whatever a phase sequence implements

p.phases, p.fit_error, p.sup_norm()
```

**Parity decides the output.** Odd polynomials give the m × n matrix U p(C) W*; even ones give the
n × n matrix W p(C) W* on the row space of M.

### Backends

Every backend computes the same transformation. They differ in how much of the quantum algorithm
they simulate.

| Backend | Simulates | Parity |
|---|---|---|
| `exact` | Classical GSVD with p applied to the cosines (the reference) | both |
| `reduced` *(default)* | Two-projector QSVT with the phases, exactly, in the invariant subspace (dimension ≤ m + n) | both |
| `projector` | The same sequence on the full (m + p)-dimensional register, then mapped back | odd |
| `polar` | Ordinary QSVT on the top block of the polar factor Q | odd |
| `qiskit` | A Qiskit circuit with projector oracles, simulated as an `Operator` | odd |
| `pennylane` | A PennyLane QSVT circuit (`PCPhase` projectors, one LCU qubit for the real part), read with `qml.matrix` | both |
| `full_stack` | Every layer from a block encoding of M: threshold-QSVT reflection, controlled projectors, LCU | odd |

```python
T = qpsvt.PairSVT(f)
for backend in ("reduced", "projector", "polar"):
    print(backend, abs(T.to(backend)(pair) - ref).max())
# reduced   7.9e-15
# projector 2.8e-15
# polar     1.4e-15

qpsvt.set_default_backend("projector")       # change it globally
qpsvt.register_backend("mine", my_function)  # or plug in your own
```

`qiskit`, `pennylane` and `full_stack` simulate full unitaries, so keep them to a few qubits.

### Comparing two quantum states

Divergences are read off the pair (ρ<sup>1/2</sup>, σ<sup>1/2</sup>), so σ may be singular and no
inverse or matrix logarithm of σ is needed.

```python
from qpsvt import divergences as D

rho, sigma = qpsvt.datasets.random_state_pair(n=6, rank_rho=2, rank_sigma=4, seed=5, nested=True)

D.dmax(rho, sigma)                    # 1.757
D.dmax(sigma, rho)                    # inf: supp(sigma) is not inside supp(rho)
D.geometric_renyi(rho, sigma, 0.5)    # 1.379
D.hilbert_metric(rho, sigma)
D.max_f_divergence(rho, sigma, g, g_inf=...)

# The same quantity through the quantum algorithm, converging with the degree:
D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=160)   # error 1.0e-05
```

### Trainable phases with PyTorch

```python
import torch
from qpsvt.nn import PairFilter

model = PairFilter(pair, degree=21)                  # the parameters are QSP phases
opt = torch.optim.Adam(model.parameters(), lr=0.05)

for _ in range(300):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()

qpsvt.PairSVT(phases=model.phases_numpy())(pair)     # run the learned phases on any backend
```

Because the model *is* a phase sequence, every filter it learns can be implemented on a quantum
computer. There is no fitting step that could fail afterwards.

### PennyLane circuits

`qpsvt.pennylane` (needs the `pennylane` extra) writes the pair transformation as PennyLane QSVT:
the input-side projector is `qml.PCPhase(phi, dim=rank M)`, the output-side one
`qml.PCPhase(phi, dim=m)`, and the block encoding is a unitary whose top-left block has the
generalized cosines as singular values.

```python
import pennylane as qml
from qpsvt.pennylane import PairQSVT, train_phases

circ = PairQSVT(pair)
circ.matrix(f.phases)                              # U f(C) W*, from qml.matrix of the circuit
circ(f.phases, x)                                  # U f(C) W* x, from the QNode's output state
circ.specs(f.phases)                               # gate counts

hw = PairQSVT(pair, device=qml.device("lightning.qubit", wires=circ.wires))
probs, success = hw.output_probabilities(f.phases, x, shots=1000)   # sampled, as on hardware

p, losses = train_phases(pair, loss_fn, degree=9)  # learn phases with qml.AdamOptimizer
```

Use `circ.ops(phases)` inside your own QNodes. The circuit is differentiable in the phases with
autograd, JAX and PyTorch (backprop), and with parameter-shift on `default.qubit` and
`lightning.qubit`. See [`docs/pennylane.md`](docs/pennylane.md).

### Plotting

Every function in `qpsvt.plot` takes an optional `ax` and returns the matplotlib figure.

```python
import qpsvt.plot as qplt

qplt.plot_spectrum(pair)                        # generalized singular values, with inf marked
qplt.plot_filter(f, pair=pair)                  # p on [-1, 1], with the pair's points (c_i, p(c_i))
qplt.plot_matrix(pair.transform(f))             # heatmap of U f(C) W*
qplt.plot_vector(x)                             # complex amplitudes coloured by phase
qplt.plot_qpe(qpsvt.estimate_spectrum(pair), pair=pair)
qplt.plot_backends(pair, f)                     # error of each backend against the exact result
qplt.plot_training(losses)                      # loss curve while training phases
```

### Also included

- `qpsvt.estimate_spectrum(pair, x, bits, shots)` estimates the generalized spectrum by phase estimation on the walk operator.
- `qpsvt.PairLDA` is a scikit-learn style linear discriminant analysis through the pair (H<sub>b</sub>, H<sub>w</sub>). It works when the within-class scatter S<sub>w</sub> is singular.
- The research-code functions (`gsvd`, `qpsvt_two_projector`, `solve_phases`, `sign_sv`, …) remain available under their original names, so existing scripts keep working.

## How it works

1. **Stack and normalise.** Form M = [A; B] and its polar factor Q = M (M*M)<sup>+1/2</sup>.
2. **Read the GSVD as a CS decomposition.** The top and bottom blocks of Q share right singular vectors W. Their singular values are cosines c<sub>i</sub> and sines s<sub>i</sub>, and the generalized singular values are μ<sub>i</sub> = c<sub>i</sub> / s<sub>i</sub>. When s<sub>i</sub> = 0 (B is singular), μ<sub>i</sub> = ∞ and nothing breaks.
3. **Alternate two projectors.** Quantum singular value transformation with the projector onto the top block and the projector onto range(M) applies p to the cosines. Odd p gives U p(C) W*; even p gives W p(C) W*.
4. **Pay only for κ.** The polynomial degree, and so the circuit depth, scales with the condition number of M, not with the conditioning of B.

The QSP phases are computed in the W<sub>x</sub> convention by symmetric least squares. The full
derivation, with proofs, is in the accompanying paper.

## Examples

| Script | What it shows |
|---|---|
| [`01_quickstart.py`](examples/01_quickstart.py) | Transform the spectrum of a pair with a singular B, on several backends |
| [`02_state_divergences.py`](examples/02_state_divergences.py) | Divergences between quantum states when σ is singular |
| [`03_train_phases_torch.py`](examples/03_train_phases_torch.py) | Learn QSP phases with PyTorch |
| [`04_qiskit_circuit.py`](examples/04_qiskit_circuit.py) | Build and simulate the Qiskit circuit |
| [`05_lda.py`](examples/05_lda.py) | Linear discriminant analysis with a singular within-class scatter |
| [`06_plots.py`](examples/06_plots.py) | Spectrum, filter, transformed matrix and phase estimation plots |
| [`07_pennylane.py`](examples/07_pennylane.py) | Run the circuit in PennyLane, sample it with shots, train phases |

## Documentation

- **[User guide (PDF, 24 pages)](docs/qpsvt_user_guide.pdf)**: concepts, 31 worked examples with their real output, troubleshooting and the full API reference.
- [`docs/`](docs/) also holds the MkDocs site sources: quick start, concepts and API.

## Testing

```bash
pip install -e ".[all,test]"
pytest
```

The suite has **141 tests**: 96 for the package API, and 45 reference tests carried over from the
original research code. Tests for Qiskit, PennyLane, PyTorch, matplotlib and scikit-learn are skipped
automatically when those packages are not installed. CI runs on Ubuntu (Python 3.10 to 3.13) and
Windows.

## Project layout

```
qpsvt/
├── src/qpsvt/
│   ├── pair.py          # Pair: the central object
│   ├── poly.py          # Polynomial and the filter library
│   ├── modules.py       # PairSVT, Compose
│   ├── functional.py    # stateless API
│   ├── backends.py      # backend registry
│   ├── divergences.py   # quantum state divergences
│   ├── estimate.py      # phase estimation of the spectrum
│   ├── lda.py           # PairLDA
│   ├── nn.py            # trainable phases (PyTorch)
│   ├── pennylane.py     # PennyLane QSVT circuit, shots, gradients
│   ├── plot.py          # visualisation (matplotlib)
│   └── datasets.py      # test pairs and random states
├── examples/            # runnable scripts
├── tests/               # pytest suite
└── docs/                # user guide (PDF) and site sources
```

## Scope

`qpsvt` is a classical simulator and reference implementation. It is built for verifying the
algorithm, prototyping filters, and constructing circuits for small instances. It does not claim
a speed-up over classical linear algebra on today's hardware.

## Citing

If `qpsvt` helps your research, please cite the paper:

```bibtex
@unpublished{Ahammad2026QPSVT,
  author = {Mejbah Ahammad},
  title  = {{QPSVT}: Quantum Pairwise Singular Value Transformation},
  note   = {Submitted to Quantum},
  year   = {2026}
}
```

To cite the software itself (version 0.2.0 with the research code, archived on Zenodo):

```bibtex
@software{Ahammad2026qpsvt,
  author    = {Mejbah Ahammad},
  title     = {qpsvt: a Python package for quantum pairwise singular value transformation},
  version   = {0.2.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25123691},
  url       = {https://doi.org/10.5281/zenodo.25123691}
}
```

Citation metadata is also in [`CITATION.cff`](CITATION.cff).

## Author

**Mejbah Ahammad**, Department of Computer Science, American International University-Bangladesh
· ORCID [0000-0002-8759-0589](https://orcid.org/0000-0002-8759-0589)

## License

Released under the [MIT License](LICENSE).
