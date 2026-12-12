# Quick start

## Install

```
pip install .              # from the package folder; NumPy and SciPy only
pip install ".[qiskit]"    # circuit backend
pip install ".[torch]"     # trainable phases
```

## A pair and its generalized spectrum

```python
import qpsvt

A, B = qpsvt.datasets.blur_difference_pair(32)   # B: first differences, singular
pair = qpsvt.Pair(A, B)
print(pair)            # Pair(m=32, p=31, n=32, rank=32, kappa_M=3.42, dtype=float64)
pair.mu[:3]            # [inf, 9.69, 4.20]: the constant vector is seen by A only
pair.kappa             # finite although B is singular
```

## Transform it

```python
f = qpsvt.poly.erf(k=3.0, degree=21)
out = pair.transform(f)                      # default backend "reduced": QSP phases, exact simulation
ref = pair.transform(f, backend="exact")     # classical GSVD
```

Reuse one transformation on many pairs, and move it between backends:

```python
T = qpsvt.PairSVT(f)
T(pair)
T.to("polar")(pair)
T.to("qiskit")(small_pair)                   # needs qiskit; a few qubits only
```

Function style:

```python
import qpsvt.functional as F
F.pair_svt(A, B, lambda x: 0.8 * x ** 3, degree=3)
```

## Compare two quantum states

```python
from qpsvt import divergences as D
rho, sigma = qpsvt.datasets.random_state_pair(6, rank_rho=2, rank_sigma=4, nested=True)
D.dmax(rho, sigma)
D.geometric_renyi(rho, sigma, 0.5)
D.geometric_renyi_quasi(rho, sigma, 0.5, method="qsvt", degree=80)
```

## Learn a filter

```python
import torch
from qpsvt.nn import PairFilter

model = PairFilter(pair, degree=21)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(300):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()

qpsvt.PairSVT(phases=model.phases_numpy())(pair)
```

More in the `examples/` folder.
