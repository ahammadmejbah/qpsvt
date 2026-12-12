# Introduction

`qpsvt` is a Python package for **quantum pairwise singular value transformation (QPSVT)**. It
transforms the generalized singular values of a matrix pair (A, B) with the same number of
columns, where B may be singular, and it estimates divergences between two quantum states,
without inverting either matrix or either state.

The package simulates the algorithm of the paper *QPSVT: Quantum Pairwise Singular Value
Transformation* (M. Ahammad, submitted to *Quantum*) at several levels, from the exact classical
GSVD up to a Qiskit circuit and a full simulation built from a block encoding of M = [A; B]. All
levels sit behind one interface, designed to feel like PyTorch:

| PyTorch | qpsvt | Role |
|---|---|---|
| `torch.tensor` | `qpsvt.Pair(A, B)` | The object every operation takes |
| `torch.nn.Module` | `qpsvt.PairSVT(poly)` | A reusable transformation |
| `torch.nn.functional` | `qpsvt.functional` | The same operations as plain functions |
| devices (`.to("cuda")`) | backends (`.to("qiskit")`) | Where and how the computation is simulated |
| `torch.nn.Parameter` | `qpsvt.nn.PairFilter` | QSP phases you can train with autograd |
| `torchvision.datasets` | `qpsvt.datasets` | Test pairs and random quantum states |

Every code example in this guide was run with qpsvt 0.2.0 when the PDF was built, and the output
printed under each example is the real output of that run.

<div class="note"><b>Scope.</b> qpsvt is a classical simulator and reference implementation. It is
meant for checking the paper's claims, prototyping filters and building circuits for small
instances. It claims no speed-up over classical linear algebra.</div>

# Installation

qpsvt needs Python 3.10 or later. The core needs only NumPy and SciPy; Qiskit and PyTorch are
optional extras.

```text
cd "E:\All Quantum\QPSVT Quantum Pairwise Singular Value Transformation"

pip install ./qpsvt-lib                 # core: NumPy and SciPy
pip install "./qpsvt-lib[qiskit]"       # + the Qiskit circuit backend
pip install "./qpsvt-lib[torch]"        # + trainable QSP phases (qpsvt.nn)
pip install "./qpsvt-lib[plot]"         # + plotting (qpsvt.plot, matplotlib)
pip install "./qpsvt-lib[all,test]"     # everything, plus pytest and scikit-learn
pip install -e "./qpsvt-lib[all,test]"  # editable install, for development
```

The built wheel can also be installed directly:

```text
pip install qpsvt-lib/dist/qpsvt-0.2.0-py3-none-any.whl
```

Check the installation, and see which backends are usable on your machine:

```python run
import qpsvt
print("version :", qpsvt.__version__)
print("backends:", qpsvt.available_backends())
```

Run the test suite from the package folder with `pytest` (116 tests). Tests that need Qiskit,
PyTorch, matplotlib or scikit-learn are skipped when those packages are missing.

# Quick start

A deblurring-style pair: A is a Gaussian blur and B a first-difference operator. B is singular
(its kernel is the constant vector), so A B<sup>−1</sup> does not exist, yet the pair is perfectly
well conditioned for QPSVT.

```python run
import numpy as np
import qpsvt

A, B = qpsvt.datasets.blur_difference_pair(n=32)
pair = qpsvt.Pair(A, B)
print(pair)
print("kappa_M          :", round(pair.kappa, 4))
print("top generalized singular values:", np.round(pair.mu[:4], 4))
```

The first generalized singular value is infinite: the constant direction is seen by A and not by B.
Now apply a filter. `qpsvt.poly.erf` builds an odd polynomial approximation of 0.8·erf(kx);
`transform` runs the two-projector QSVT sequence with its QSP phases and returns U f(C) W*.

```python run
f = qpsvt.poly.erf(k=3.0, degree=21)
print(f)

out = pair.transform(f)                        # quantum algorithm, simulated (default backend)
ref = pair.transform(f, backend="exact")       # classical GSVD reference
print("output shape:", out.shape)
print("max |simulation - reference| =", np.abs(out - ref).max())
```

# Concepts

## The pair and its CS decomposition

Stack M = [A; B] and scale it so that ‖M‖ = 1, as a block encoding would. Let
Q = M (M*M)<sup>+1/2</sup> = [Q<sub>1</sub>; Q<sub>2</sub>] be its polar factor, a partial isometry onto
range(M). The CS decomposition gives

<div class="eq">Q<sub>1</sub> = U C W*,&nbsp;&nbsp; Q<sub>2</sub> = V S W*,&nbsp;&nbsp; C² + S² = I,&nbsp;&nbsp; μ<sub>i</sub> = c<sub>i</sub> / s<sub>i</sub>.</div>

The μ<sub>i</sub> are the generalized singular values of (A, B); μ<sub>i</sub> = ∞ for a direction
that A sees and B does not. The conditioning parameter is κ<sub>M</sub>, the ratio of the largest to
the smallest *nonzero* singular value of M. It stays finite when B (or A) is singular.

## Two projectors

The cosines c<sub>i</sub> are the singular values of Π<sub>top</sub>P, where P projects onto range(M)
and Π<sub>top</sub> onto the first m coordinates. QSVT on this pair of projectors, with alternating
phase reflections about Π<sub>top</sub> and range(M), applies a polynomial p to every c<sub>i</sub>:

* **odd p** gives the m × n matrix U p(C) W*;
* **even p** gives the n × n matrix W p(C) W* on the row space of M.

One reflection about range(M) costs O(κ<sub>M</sub> log(1/ε)) queries to a block encoding of M, so a
degree-d transformation costs Õ(κ<sub>M</sub> d) queries, which the paper shows is optimal.

## Polynomials and phases

QSP phases exist for a real polynomial with definite parity and |p| ≤ 1 on [−1, 1]. qpsvt stores
polynomials in the Chebyshev basis, checks both conditions, and solves symmetric phases
(Wx convention; Dong, Meng, Whaley and Lin, 2021) the first time they are needed.

# The Pair object

`qpsvt.Pair(A, B, normalise=True, rtol=1e-10, inf_tol=1e-7)` holds the two matrices and caches
their GSVD. `qpsvt.pair(A, B)` is a lowercase shorthand, like `torch.tensor`.

## Creating pairs

```python run
import numpy as np
import qpsvt

rng = np.random.default_rng(0)
p1 = qpsvt.Pair(rng.standard_normal((6, 4)), rng.standard_normal((5, 4)))
p2 = qpsvt.pair(*qpsvt.datasets.random_pair(m=12, p=10, n=8, seed=1))
p3 = qpsvt.Pair.random(m=6, p=5, n=4, seed=3)

rho, sigma = qpsvt.datasets.random_state_pair(n=4, seed=1)
p4 = qpsvt.Pair.from_states(rho, sigma)       # (rho^{1/2}, sigma^{1/2})

for p in (p1, p2, p3, p4):
    print(p)
```

## Properties

| Attribute or method | Meaning |
|---|---|
| `A`, `B`, `m`, `p`, `n`, `shape`, `dtype` | The matrices and their sizes; `shape` is (m, p, n) |
| `M`, `scale` | The stacked, normalised M = [A; B], and the factor it was divided by |
| `kappa` | κ<sub>M</sub> (smallest *nonzero* singular value in the denominator) |
| `rank` | Rank of M |
| `c`, `s`, `mu` | Cosines, sines and generalized singular values, descending |
| `principal_angles()` | θ<sub>i</sub> = arccos c<sub>i</sub> |
| `gsvd()` | The full `GSVD` record: `U`, `W`, `Q`, `Rpinv`, `c`, `s`, `mu`, `m`, `rank` |
| `projectors()` | (P, Π<sub>top</sub>) as dense matrices |
| `feature_directions(k)` | Orthonormal basis of the top-k generalized right singular directions in feature space |
| `transform(f, degree=None, backend=None)` | The pair transformation (next chapter) |
| `walk()` | Walk operator (2P − I)(2Π<sub>top</sub> − I) in the invariant subspace |

```python run
pair = qpsvt.Pair.random(m=6, p=5, n=4, seed=3)
print("shape :", pair.shape, " rank:", pair.rank, " kappa:", round(pair.kappa, 4))
print("c     :", np.round(pair.c, 4))
print("s     :", np.round(pair.s, 4))
print("mu    :", np.round(pair.mu, 4))
print("angles:", np.round(pair.principal_angles(), 4))

# mu^2 are the generalized eigenvalues of (A^T A, B^T B) when B has full column rank
import scipy.linalg as sla
A, B = pair
ev = np.sort(sla.eigh(A.T @ A, B.T @ B, eigvals_only=True))[::-1]
print("mu^2 == generalized eigenvalues:", np.allclose(pair.mu ** 2, ev))
```

## Singular matrices

Directions that only A sees get μ = ∞; directions that only B sees get μ = 0. κ<sub>M</sub> stays
finite in both cases.

```python run
rng = np.random.default_rng(11)
A = rng.standard_normal((5, 6)); A[:, 1] = 0      # A does not see e_1
B = rng.standard_normal((7, 6)); B[:, 0] = 0      # B does not see e_0: B is singular
sp = qpsvt.Pair(A, B)
print(sp)
print("mu:", np.round(sp.mu, 4))
```

# Polynomials

All filters are `qpsvt.poly.Polynomial` objects: a real polynomial in the Chebyshev basis with a
definite parity. Calling one evaluates it; `.phases` returns (and caches) its QSP phases.

## Constructors

| Constructor | Polynomial |
|---|---|
| `poly.erf(k=3.0, degree=21, scale=0.8)` | Odd: scale · erf(kx), a smooth sign |
| `poly.sign(gap, eps=1e-6, degree=None, scale=0.99)` | Odd sign, ε-accurate for \|x\| ≥ gap; picks the degree if not given |
| `poly.step(cut, width, degree, scale=0.99)` | Odd: keeps directions with c > cut, removes the rest |
| `poly.threshold(cut, width, degree, low=0, high=0.99)` | Even step in \|x\| |
| `poly.power(alpha, degree, scale=0.99)` | Even: scale · \|x\|<sup>α</sup> |
| `poly.identity(scale=0.99)` | Degree 1: scale · x |
| `poly.from_function(f, degree, parity=None)` | Chebyshev interpolant of any function; parity defaults to degree mod 2 |
| `poly.from_coefficients(coeffs, parity=None)` | From Chebyshev coefficients |
| `poly.from_phases(phases)` | The polynomial a list of symmetric Wx phases implements |

The named constructors shrink their result slightly if the interpolant overshoots 0.995, so their
phases always exist.

```python run
from qpsvt import poly

filters = [poly.erf(3.0, 21), poly.sign(gap=0.2, eps=1e-4), poly.step(0.5, 0.05, 41),
           poly.threshold(0.4, 0.05, 40), poly.power(0.5, 20), poly.identity()]
for p in filters:
    print(p)
```

## Evaluating, phases and fit error

```python run
p = poly.erf(3.0, 21)
x = np.array([-0.5, 0.0, 0.25, 1.0])
print("p(x)        :", np.round(p(x), 6))
print("degree      :", p.degree, " odd:", p.is_odd, " sup |p|:", round(p.sup_norm(), 6))
print("phases (first 4 of", len(p.phases), "):", np.round(p.phases[:4], 6))
print("phase fit error:", p.fit_error)

# the phases reproduce p through the QSP product
print("QSP check:", np.allclose(qpsvt.qsp_wx_many(x, p.phases).real, p(x)))

# round trip: phases -> polynomial
q = poly.from_phases(p.phases)
print("from_phases round trip:", np.allclose(q.coeffs, p.coeffs, atol=1e-10))
```

## Your own function

A plain function becomes a polynomial with `from_function`. If it reaches |p| ≥ 1, `.phases`
raises an error; rescale with a number or with `.normalized()`.

```python run
from scipy.special import erf

g = poly.from_function(lambda x: np.tanh(4 * x), degree=31)
print(g, " sup =", round(g.sup_norm(), 4))
try:
    g.phases
except ValueError as e:
    print("ValueError:", str(e)[:70], "...")

g = g.normalized(0.95)                  # or: 0.95 * g / g.sup_norm()
print(g, " fit error =", g.fit_error)

h = 0.5 * poly.erf(2.0, 11)             # scalar multiplication keeps the parity
print(h)
```

# Transforming a pair

## Pair.transform

`pair.transform(f, degree=None, backend=None)` accepts a `Polynomial`, or a plain function with a
`degree`. An odd polynomial returns U f(C) W* (m × n); an even one returns W f(C) W* (n × n).

```python run
pair = qpsvt.Pair.random(m=6, p=5, n=4, seed=3)
g = pair.gsvd()

odd = pair.transform(poly.erf(3.0, 15))
even = pair.transform(poly.power(0.5, 16))
print("odd  ->", odd.shape, "  even ->", even.shape)

# the degree-1 identity gives back U C W* (times its scale 0.99)
I1 = pair.transform(poly.identity())
print("identity == 0.99 U C W*:", np.allclose(I1, 0.99 * (g.U * g.c) @ g.W.T))

# a plain function needs a degree
cube = pair.transform(lambda x: 0.7 * x ** 3, degree=3)
print("f(c) = 0.7 c^3 :", np.allclose(cube, (g.U * 0.7 * g.c ** 3) @ g.W.T))
```

## PairSVT: a reusable module

`qpsvt.PairSVT` holds one polynomial and its cached phases, like an `nn.Module` holds its weights.
Call it with a `Pair` or with `(A, B)`; `.to(backend)` moves it to another backend;
`.apply(pair, x)` multiplies the result by a vector.

```python run
lowpass = qpsvt.PairSVT(poly.step(cut=0.5, width=0.03, degree=101))
print(lowpass)

blur = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=16))
out = lowpass(blur)                                  # or lowpass(A, B)
kept = int((blur.c > 0.5).sum())
print("directions with c > 0.5:", kept, "   rank of output:", np.linalg.matrix_rank(out, tol=0.1))

x = np.ones(blur.n)
print("apply to a vector, first 3 entries:", np.round(lowpass.apply(blur, x)[:3], 5))

# a module built directly from QSP phases
T = qpsvt.PairSVT(phases=poly.erf(3.0, 15).phases)
print("degree:", T.degree, " ", T.poly)
```

`qpsvt.Compose` runs several modules on the same pair and returns a list of outputs:

```python run
bank = qpsvt.Compose(qpsvt.PairSVT(poly.erf(3.0, 15)), qpsvt.PairSVT(poly.power(0.5, 16)))
outs = bank(pair)
print(len(bank), "modules ->", [o.shape for o in outs])
```

## The functional interface

`qpsvt.functional` (imported as `F`, like `torch.nn.functional`) does the same without objects.

```python run
import qpsvt.functional as F

A, B = qpsvt.datasets.random_pair(m=6, p=5, n=4, seed=3)
print("kappa :", round(F.kappa(A, B), 4))
print("mu    :", np.round(F.generalized_singular_values(A, B), 4))
print("angles:", np.round(F.principal_angles(A, B), 4))
out = F.pair_svt(A, B, poly.erf(3.0, 15))
print("pair_svt:", out.shape, " same as Pair.transform:", np.allclose(out, qpsvt.Pair(A, B).transform(poly.erf(3.0, 15))))
y = F.filter_apply(A, B, np.ones(4), lambda x: 0.5 * x, degree=1)
print("filter_apply:", np.round(y, 5))
```

# Backends

All backends compute the same matrix, at different levels of simulation.

| Backend | What is simulated | Parity |
|---|---|---|
| `exact` | Classical GSVD, p applied to the cosines (the reference; no phases) | odd, even |
| `reduced` (default) | Two-projector QSVT with the QSP phases, exactly, in the invariant subspace of dimension at most m + n | odd, even |
| `projector` | The same sequence on the full (m + p)-dimensional register, then map-back | odd |
| `polar` | Ordinary QSVT on the top block of the polar factor Q | odd |
| `qiskit` | A Qiskit circuit with projector oracles, simulated as an `Operator` | odd |
| `full_stack` | Every layer from a unitary dilation of M: threshold-QSVT reflection, controlled projectors, LCU | odd |

`qiskit` and `full_stack` simulate full unitaries; keep them to a few qubits.

## Comparing backends

```python run
tiny = qpsvt.Pair.random(m=4, p=4, n=3, seed=7)
f = poly.erf(3.0, 9)
ref = tiny.transform(f, backend="exact")
for name in ["reduced", "projector", "polar", "qiskit", "full_stack"]:
    err = np.abs(tiny.transform(f, backend=name) - ref).max()
    print(f"{name:>10}: max error {err:.2e}")
```

`full_stack` builds the reflection about range(M) itself, from a threshold polynomial of
M, so its error reflects that polynomial's accuracy (below 10<sup>−3</sup> here).

## Default backend and moving modules

```python run
print("default:", qpsvt.get_default_backend())
qpsvt.set_default_backend("exact")
print("default:", qpsvt.get_default_backend())
qpsvt.set_default_backend("reduced")

T = qpsvt.PairSVT(poly.erf(3.0, 9))
print(T.to("polar"))
```

## Adding a backend

A backend is any function `fn(pair, poly)` that returns the output matrix. Register it with the
parities it supports.

```python run
def scaled_exact(pair, p):
    """Example backend: the exact result, computed directly from the GSVD."""
    g = pair.gsvd()
    return (g.U * p(g.c)) @ g.W.conj().T

qpsvt.register_backend("my_backend", scaled_exact, parities=(1,))
print("my_backend" in qpsvt.available_backends())
print(np.allclose(tiny.transform(f, backend="my_backend"), ref))
```

## The Qiskit circuit

`qpsvt.circuit.build_circuit(A, B, phases)` returns the Qiskit `QuantumCircuit` itself: system
qubits, one ancilla for the projector-controlled phases and one LCU qubit for the real part.

```python run
from qpsvt.circuit import build_circuit

qc, n_sys, m = build_circuit(tiny.A, tiny.B, poly.erf(3.0, 3).phases)
print("system qubits:", n_sys, "  total qubits:", qc.num_qubits, "  depth:", qc.depth())
print("gate counts:", dict(qc.count_ops()))
```

# Comparing quantum states

With A = ρ<sup>1/2</sup> and B = σ<sup>1/2</sup>, the μ<sub>i</sub>² are the eigenvalues of
σ<sup>−1/2</sup>ρσ<sup>−1/2</sup> on the common support, and μ<sub>i</sub> = ∞ on directions of supp(ρ)
outside supp(σ). `qpsvt.divergences` computes divergences from this pair, with no inverse of ρ or
σ, so σ may be singular and the supports may differ.

| Function | Quantity |
|---|---|
| `dmax(rho, sigma)` | D<sub>max</sub>(ρ‖σ) = log min{λ : ρ ≤ λσ}; ∞ if supp ρ ⊄ supp σ |
| `hilbert_metric(rho, sigma)` | D<sub>max</sub>(ρ‖σ) + D<sub>max</sub>(σ‖ρ) |
| `max_f_divergence(rho, sigma, g, g_inf=None, method="exact")` | Tr[σ<sup>1/2</sup> g(σ<sup>−1/2</sup>ρσ<sup>−1/2</sup>) σ<sup>1/2</sup>] |
| `geometric_renyi_quasi(rho, sigma, alpha)` | Q̂<sub>α</sub> = Tr[σ (σ<sup>−1/2</sup>ρσ<sup>−1/2</sup>)<sup>α</sup>], 0 < α < 1 |
| `geometric_renyi(rho, sigma, alpha)` | D̂<sub>α</sub> = log Q̂<sub>α</sub> / (α − 1) |
| `perspective(rho, sigma, g)` | The direct formula (inverts σ); a classical cross-check |

All logarithms are natural. The f-divergences use the identity
Tr[(ρ + σ) W h(C) W*] with h(c) = (1 − c²) g(c² / (1 − c²)), an even pair transformation.

## Full-rank states

```python run
from qpsvt import divergences as D

rho, sigma = qpsvt.datasets.random_state_pair(n=5, seed=2)
print("D_max(rho||sigma)  =", round(D.dmax(rho, sigma), 6))
print("Hilbert metric     =", round(D.hilbert_metric(rho, sigma), 6))
print("geometric Renyi 1/2=", round(D.geometric_renyi(rho, sigma, 0.5), 6))

# cross-check against the formula that inverts sigma
Q = D.geometric_renyi_quasi(rho, sigma, 0.5)
P = D.perspective(rho, sigma, np.sqrt)
print("Q_1/2 via the pair =", round(Q, 10), "  via sigma^{-1/2}:", round(P, 10))
```

## Singular σ and different supports

Here ρ has rank 2 inside the support of σ, which has rank 4 in dimension 6.

```python run
rho, sigma = qpsvt.datasets.random_state_pair(n=6, rank_rho=2, rank_sigma=4, seed=5, nested=True)
print("D_max(rho||sigma) =", round(D.dmax(rho, sigma), 6))
print("D_max(sigma||rho) =", D.dmax(sigma, rho), "  (supp sigma is not inside supp rho)")
print("geometric Renyi   =", round(D.geometric_renyi(rho, sigma, 0.5), 6))

# relative entropy-type g grows superlinearly: infinite unless you give its recession constant
g = lambda t: t * np.log(np.clip(t, 1e-300, None))
print("max f-divergence (sigma||rho), g = t log t:", D.max_f_divergence(sigma, rho, g))
```

## Through the quantum transformation

`method="qsvt"` builds an even polynomial of the given degree for h and runs it through a backend.
The error falls as the degree grows.

```python run
exact = D.geometric_renyi_quasi(rho, sigma, 0.5)
for d in (10, 40, 160):
    est = D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=d)
    print(f"degree {d:>3}: {est:.8f}   error {abs(est - exact):.2e}")
```

# Estimating the spectrum

The walk operator (2P − I)(2Π<sub>top</sub> − I) has eigenphases ±2θ<sub>i</sub> with
cos θ<sub>i</sub> = c<sub>i</sub>. `qpsvt.estimate_spectrum(pair, x=None, bits=8, shots=None, seed=None)`
returns the exact t-qubit phase-estimation distribution for the input state Qx, or samples from it.

```python run
pair = qpsvt.Pair.random(m=6, p=5, n=4, seed=3)
g = pair.gsvd()
x = g.Rpinv @ g.W[:, 0]                      # input along the top generalized direction

est = qpsvt.estimate_spectrum(pair, x=x, bits=10)
print("true mu_1       :", round(g.mu[0], 4))
print("most likely mu  :", round(est.mode(), 4))
print("walk steps/shot :", est.queries)

est = qpsvt.estimate_spectrum(pair, bits=6, shots=1000, seed=1)   # random input, sampled
vals, counts = np.unique(np.round(est.samples, 2), return_counts=True)
top = np.argsort(counts)[::-1][:4]
print("most frequent sampled mu (value, count):", [(float(v), int(c)) for v, c in zip(vals[top], counts[top])])
print("true mu:", np.round(pair.mu, 2), " (6 bits: resolution about 0.1 rad in the angle)")
```

# Linear discriminant analysis

`qpsvt.PairLDA` is a scikit-learn style estimator. The LDA directions are the top generalized
right singular directions of the pair (H<sub>b</sub>, H<sub>w</sub>) of between-class and within-class
factors, so the within-class scatter is never inverted and may be singular.
`method="exact"` uses the classical GSVD; `method="qsvt"` runs an odd step filter through a backend.
It has `fit`, `transform`, `decision_function`, `predict` and `score`.

```python run
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

for method in ("exact", "qsvt"):
    model = qpsvt.PairLDA(method=method).fit(Xtr, ytr)
    print(f"PairLDA {method:<5}: accuracy {model.score(Xte, yte):.4f}")
sk = LinearDiscriminantAnalysis().fit(Xtr, ytr)
print(f"scikit-learn : accuracy {sk.score(Xte, yte):.4f}")
print("same predictions:", np.array_equal(qpsvt.PairLDA().fit(Xtr, ytr).predict(Xte), sk.predict(Xte)))
print("projected shape :", model.transform(Xte).shape)
```

More features than samples (singular within-class scatter):

```python run
rng = np.random.default_rng(0)
X = np.vstack([rng.standard_normal((10, 40)), rng.standard_normal((10, 40)) + 1.5])
y = np.r_[np.zeros(10), np.ones(10)]
print("training accuracy:", qpsvt.PairLDA().fit(X, y).score(X, y))
```

# Trainable phases with PyTorch

`qpsvt.nn` (install with the `torch` extra) makes the QSP phases trainable parameters. Any phases
the optimiser reaches implement a valid polynomial (|p| ≤ 1, fixed parity), so a learned filter
can always be run as a quantum circuit.

| Class or function | Role |
|---|---|
| `qsp_polynomial(x, phases)` | Re⟨0\|U<sub>Wx</sub>(x)\|0⟩, differentiable in x and the phases |
| `QSPPolynomial(degree, init="default")` | `nn.Module` with d/2 + 1 free symmetric phases; `init` may be a target function (warm start) or a phase array |
| `PairFilter(pair, degree, init="default")` | `nn.Module` whose `forward()` returns U p(C) W* (odd) or W p(C) W* (even); `filter_values()` gives p(c<sub>i</sub>) |
| `.phases_numpy()`, `.to_polynomial()` | Export the trained phases to the rest of qpsvt |

## Learning a filter

The goal: keep the top three generalized directions of a blur pair and remove the rest.

```python run
import torch
from qpsvt.nn import PairFilter

pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=24))
target = torch.tensor((np.arange(len(pair.c)) < 3) * 0.9)

torch.manual_seed(0)
model = PairFilter(pair, degree=21)
print(model)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for step in range(301):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   loss {loss.item():.3e}")

print("learned p(c_i), first 5:", np.round(model.filter_values().detach().numpy()[:5], 3) + 0.0)
```

## From trained phases to a circuit

```python run
phases = model.phases_numpy()
T = qpsvt.PairSVT(phases=phases, backend="reduced")
torch_out = model().detach().numpy()
print("max |torch - QSVT simulation| =", np.abs(torch_out - T(pair)).max())
print("learned polynomial:", model.to_polynomial())
```

## Warm start and gradients

```python run
from qpsvt.nn import QSPPolynomial, qsp_polynomial

m = QSPPolynomial(11, init=lambda x: 0.8 * x ** 3)       # phases solved to match the target first
xs = torch.linspace(-1, 1, 5, dtype=torch.float64)
print("warm-start values:", np.round(m(xs).detach().numpy(), 6))
print("target           :", np.round(0.8 * xs.numpy() ** 3, 6))

phi = torch.tensor(poly.erf(3.0, 7).phases, requires_grad=True)
y = qsp_polynomial(torch.tensor([0.3], dtype=torch.float64), phi).sum()
y.backward()
print("d p(0.3) / d phases:", np.round(phi.grad.numpy(), 4))
```

# Visualisation

`qpsvt.plot` (install with the `plot` extra, which adds matplotlib) draws the objects of the package.
Every function takes an optional `ax`, so plots can be combined into subplots, and returns the
matplotlib `Figure`; show it with `plt.show()` or save it with `fig.savefig(...)`.

| Function | Draws |
|---|---|
| `plot_filter(poly, pair=None, target=None)` | The polynomial on [−1, 1], evaluated through its QSP phases; with a pair, the points (c<sub>i</sub>, p(c<sub>i</sub>)) |
| `plot_spectrum(pair, kind="mu")` | Generalized singular values (log scale, ∞ marked), cosines (`"c"`) or principal angles (`"angles"`) |
| `plot_matrix(M, part="auto")` | Heatmap of a matrix, such as the output of `transform`; modulus for complex matrices |
| `plot_vector(x, kind="auto")` | Bar chart of a vector; complex amplitudes coloured by phase; `"prob"` for \|x<sub>k</sub>\|² |
| `plot_qpe(estimate, pair=None)` | Phase-estimation distribution over the cosine, with the true c<sub>i</sub> |
| `plot_backends(pair, poly)` | Error of every backend against the exact result |
| `plot_training(losses)` | Loss curve when training phases |

## Spectrum and filter

```python run figure=viz_spectrum_filter
import matplotlib.pyplot as plt
import qpsvt
import qpsvt.plot as qplt

pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=16))
f = qpsvt.poly.step(cut=0.5, width=0.05, degree=61)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
qplt.plot_spectrum(pair, ax=axs[0])
qplt.plot_filter(f, pair=pair, ax=axs[1])
fig.savefig("viz_spectrum_filter.pdf")
print("kept directions:", int((pair.c > 0.5).sum()), "of", len(pair.c))
```

## Matrices and vectors

```python run figure=viz_matrix_vector
out = pair.transform(f)                     # U f(C) W*, 16 x 16
x = np.ones(pair.n)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
qplt.plot_matrix(out, ax=axs[0], title="U f(C) W*  (step filter)")
qplt.plot_vector(out @ x, ax=axs[1], title="filtered vector  U f(C) W* 1")
fig.savefig("viz_matrix_vector.pdf")
print("output shape:", out.shape, " rank:", np.linalg.matrix_rank(out, tol=0.1))
```

## Phase estimation and backends

```python run figure=viz_qpe_backends
small = qpsvt.Pair.random(m=6, p=5, n=4, seed=3)
est = qpsvt.estimate_spectrum(small, bits=7, seed=0)
tiny = qpsvt.Pair.random(m=4, p=4, n=3, seed=7)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
qplt.plot_qpe(est, pair=small, ax=axs[0])
qplt.plot_backends(tiny, qpsvt.poly.erf(3.0, 9), ax=axs[1])
fig.savefig("viz_qpe_backends.pdf")
print("true cosines:", np.round(small.c, 3))
```

## Training curve and quantum states

```python run figure=viz_training_state
import torch
from qpsvt.nn import PairFilter

model = PairFilter(pair, degree=21)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
target = torch.tensor((np.arange(len(pair.c)) < 3) * 0.9)
losses = []
for _ in range(200):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()
    losses.append(loss.item())

rho, sigma = qpsvt.datasets.random_state_pair(n=8, seed=1)
w, V = np.linalg.eigh(rho)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), constrained_layout=True)
qplt.plot_training(losses, ax=axs[0])
qplt.plot_vector(V[:, -1], ax=axs[1], title="top eigenvector of rho (complex)")
fig.savefig("viz_training_state.pdf")
print(f"final loss {losses[-1]:.2e}")
```

For a circuit diagram, Qiskit draws the circuit that `qpsvt.circuit.build_circuit` returns:
`qc.draw("mpl")` (Qiskit's own drawer; it may need the `pylatexenc` package).

# Research-code compatibility

Every function of the research code (v1.1) is still exported under its old name, so existing
scripts and the experiments of the paper keep working with `import qpsvt as q`.

| Module | Functions |
|---|---|
| `linalg` | `stack`, `kappa_M`, `gsvd`, `feature_directions`, `projectors`, `c_from_projectors`, `GSVD` |
| `qsp` | `solve_phases`, `qsp_wx`, `qsp_wx_many`, `qsp_reflection`, `wx_to_reflection`, `cheb_coeffs` |
| `transform` | `qpsvt_exact`, `qpsvt_two_projector`, `qpsvt_two_projector_reduced`, `qpsvt_even_reduced`, `qpsvt_even_exact`, `sign_sv`, `qpsvt_polar`, `reflection_polynomial`, `map_back`, `naive_qpsvt`, `stacked_tikhonov`, `query_counts` |
| `spectrum` | `walk_operator`, `qpe_distribution`, `mu_from_phase`, `spectral_weights` |
| `full_stack` | `dilation`, `threshold_polynomial`, `reflection_unitary`, `full_stack_block` |
| `data` | `kp_block_encoding`, `pair_from_data`, `kappa_F` |
| `circuit` | `build_circuit`, `circuit_block` (needs Qiskit) |
| `examples` | `blur_difference_pair`, `random_pair` |

```python run
import qpsvt as q
from scipy.special import erf

A, B = q.blur_difference_pair(n=32)
f = lambda x: 0.8 * erf(3 * x)
block, info = q.qpsvt_two_projector(A, B, f=f, degree=21)
out = q.map_back(block, A, B)
print("kappa_M:", round(q.kappa_M(A, B), 4), "  phase fit error:", info["fit_error"])
print("old API == new API:", np.allclose(out, q.Pair(A, B).transform(q.poly.from_function(f, 21))))
Qa, D_deg, errQ = q.sign_sv(q.stack(A, B)[0], eps=1e-6)
print("polar factor by a degree", D_deg, "odd polynomial, error", f"{errQ:.1e}")
print("query model:", {k: round(v) for k, v in q.query_counts(q.kappa_M(A, B), 21).items()})
```

# API summary

The tables below are generated from the installed package: the signature and the first line of
each docstring.

@@API@@

# Troubleshooting

| Message | Cause and fix |
|---|---|
| `ValueError: \|p\| reaches ... >= 1` | No QSP phases exist for this polynomial. Rescale it: `0.9 * p` or `p.normalized()` |
| `ValueError: polynomial has no definite parity` | A coefficient list mixes odd and even terms. Pass `parity=0` or `1` to project it |
| `ValueError: a plain function needs a degree` | `pair.transform(f)` with a plain function: add `degree=...` |
| `ValueError: backend 'polar' does not support even polynomials` | Only `exact` and `reduced` take even polynomials |
| `ImportError: backend 'qiskit' needs qiskit` | `pip install "./qpsvt-lib[qiskit]"` |
| `ImportError: qpsvt.nn needs PyTorch` | `pip install "./qpsvt-lib[torch]"` |
| `ImportError: qpsvt.plot needs matplotlib` | `pip install "./qpsvt-lib[plot]"` |
| `ValueError: A and B must have the same number of columns` | The pair is (m × n, p × n) |
| `qiskit` or `full_stack` is very slow | They simulate full unitaries; keep m + p to a few qubits |

# Citation and licence

If you use qpsvt, please cite: M. Ahammad, *QPSVT: Quantum Pairwise Singular Value
Transformation*, submitted to *Quantum* (2026). The package is released under the MIT licence.
