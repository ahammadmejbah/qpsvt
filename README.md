# qpsvt

**Quantum pairwise singular value transformation in Python.**

`qpsvt` transforms the generalized singular values of a matrix pair (A, B), with B allowed to be
singular, and estimates divergences between two quantum states, without inverting either one.
It simulates the QPSVT algorithm at several levels (exact GSVD, QSP-phase sequences, a Qiskit
circuit, and the full stack built from a block encoding of M = [A; B]) behind one API shaped
like PyTorch: a `Pair` object, reusable transformation modules, a functional interface,
switchable backends and trainable QSP phases.

```python
import qpsvt

A, B = qpsvt.datasets.blur_difference_pair(32)   # B is singular: A B^{-1} does not exist
pair = qpsvt.Pair(A, B)
pair.kappa                                       # 3.42, the only conditioning parameter
pair.mu[:3]                                      # generalized singular values: [inf, 9.69, 4.20]

f = qpsvt.poly.erf(k=3.0, degree=21)             # odd filter with |f| < 1
out = pair.transform(f)                          # U f(C) W*, simulated with QSP phases
ref = pair.transform(f, backend="exact")         # classical reference; agrees to 1e-14
```

## Install

From the package folder:

```
pip install .                 # NumPy and SciPy only
pip install ".[qiskit]"       # + the Qiskit circuit backend
pip install ".[torch]"        # + trainable QSP phases (qpsvt.nn)
pip install ".[plot]"         # + plotting (qpsvt.plot, matplotlib)
pip install ".[all,test]"     # everything, plus pytest and scikit-learn
```

Python 3.10 or later. The package is not on PyPI yet.

## The pieces

| PyTorch | qpsvt | What it is |
|---|---|---|
| `torch.tensor` | `qpsvt.Pair(A, B)` | A matrix pair. Caches the GSVD; exposes `c`, `s`, `mu`, `kappa`, `rank`, `projectors()`, `transform()` |
| `nn.Module` | `qpsvt.PairSVT(poly)` | A transformation with fixed QSP phases, callable on many pairs; `.to(backend)` |
| `nn.functional` | `qpsvt.functional` | `pair_svt(A, B, f, degree)`, `kappa`, `generalized_singular_values`, ... |
| devices | backends | `exact`, `reduced` (default), `projector`, `polar`, `qiskit`, `full_stack`; `set_default_backend`, `register_backend` |
| `nn.Parameter` | `qpsvt.nn.PairFilter` | QSP phases as trainable parameters; any phases the optimiser reaches are implementable |
| `torchvision.datasets` | `qpsvt.datasets` | Test pairs and random quantum states |

### Polynomials

A `qpsvt.poly.Polynomial` is a real polynomial on [-1, 1] with a definite parity and |p| < 1,
which are the conditions for QSP phases to exist. Phases are solved on first use and cached.

```python
from qpsvt import poly
poly.erf(k, degree)                    # odd smooth sign
poly.sign(gap, eps)                    # odd sign, eps-accurate for |x| >= gap (degree chosen for you)
poly.step(cut, width, degree)          # odd: keeps directions with c > cut
poly.threshold(cut, width, degree)     # even step in |x|
poly.power(alpha, degree)              # even |x|^alpha
poly.from_function(f, degree)          # any function (parity = degree % 2)
poly.from_phases(phases)               # whatever a phase sequence implements
p.phases, p.fit_error, p.sup_norm()
```

Odd polynomials give the m x n matrix U p(C) W*; even ones give the n x n matrix W p(C) W* on the
row space of M.

### Backends

| Backend | Simulates | Parity |
|---|---|---|
| `exact` | Classical GSVD, p applied to the cosines (reference) | both |
| `reduced` | Two-projector QSVT with the phases, exactly, in the invariant subspace (dimension at most m + n) | both |
| `projector` | The same sequence on the full (m + p)-dimensional register, then map-back | odd |
| `polar` | Ordinary QSVT on the top block of the polar factor Q | odd |
| `qiskit` | A Qiskit circuit with projector oracles, simulated as an `Operator` | odd |
| `full_stack` | Every layer from a block encoding of M: threshold-QSVT reflection, controlled projectors, LCU | odd |

`qiskit` and `full_stack` simulate full unitaries; keep them to a few qubits.

### Comparing two quantum states

```python
from qpsvt import divergences as D
D.dmax(rho, sigma)                         # inf when supp(rho) is not inside supp(sigma)
D.hilbert_metric(rho, sigma)
D.geometric_renyi(rho, sigma, alpha=0.5)   # sigma may be singular
D.max_f_divergence(rho, sigma, g, g_inf=...)
D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=80)   # through the even transform
```

### Trainable phases (PyTorch)

```python
import torch
from qpsvt.nn import PairFilter

model = PairFilter(pair, degree=21)                 # parameters: the QSP phases
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(300):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()
qpsvt.PairSVT(phases=model.phases_numpy())(pair)   # run the learned phases on any backend
```

### Plots

`qpsvt.plot` (needs the `plot` extra) draws the package's objects. Every function takes an optional
`ax` and returns the matplotlib figure.

```python
import qpsvt.plot as qplt
qplt.plot_spectrum(pair)                     # generalized singular values (inf marked), cosines or angles
qplt.plot_filter(f, pair=pair)               # p on [-1, 1] through its phases, with (c_i, p(c_i))
qplt.plot_matrix(pair.transform(f))          # heatmap of U f(C) W*
qplt.plot_vector(x)                          # bars; complex amplitudes coloured by phase
qplt.plot_qpe(qpsvt.estimate_spectrum(pair), pair=pair)
qplt.plot_backends(pair, f)                  # error of each backend against the exact result
qplt.plot_training(losses)                   # loss curve when training phases
```

### Also included

* `qpsvt.estimate_spectrum(pair, x, bits, shots)`: phase estimation on the walk operator.
* `qpsvt.PairLDA`: scikit-learn style LDA through the pair (H_b, H_w); works when S_w is singular.
* The research-code functions (`gsvd`, `qpsvt_two_projector`, `solve_phases`, `sign_sv`, ...) under
  their v1.1 names, so existing scripts keep working.

## Examples

`examples/` holds six scripts: quick start, state divergences, training phases with PyTorch,
the Qiskit circuit, LDA, and plots. The full user guide is `docs/qpsvt_user_guide.pdf`.

## Tests

```
pip install ".[all,test]"
pytest
```

116 tests: 71 for the new API, and in `tests/reference/` 45 of the 48 tests of the research code
(v1.1). The other three need the experiment scripts; `PairLDA` has its own scikit-learn check.
Qiskit, PyTorch, matplotlib and scikit-learn tests are skipped when those packages are missing.

## Scope

This is a classical simulator and reference implementation of the algorithm, for checking the
paper's claims, prototyping filters and building circuits for small instances. It claims no
speed-up over classical linear algebra.

## Citing

See `CITATION.cff`. Paper: M. Ahammad, *QPSVT: Quantum Pairwise Singular Value Transformation*
(submitted to *Quantum*).

## Licence

MIT.
