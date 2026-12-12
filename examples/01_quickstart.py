"""Transform the generalized spectrum of a pair whose B is singular."""
import numpy as np

import qpsvt

A, B = qpsvt.datasets.blur_difference_pair(n=32)     # B: first differences, rank n - 1
pair = qpsvt.Pair(A, B)
print(pair)
print("largest generalized singular values:", np.round(pair.mu[:4], 4))

f = qpsvt.poly.erf(k=3.0, degree=21)                 # odd filter, |f| < 1
print(f)

out = pair.transform(f)                              # two-projector QSVT with QSP phases (default backend)
ref = pair.transform(f, backend="exact")             # classical GSVD reference
print("max |quantum simulation - reference| =", np.abs(out - ref).max())

# the same transformation as a reusable module, run on several backends
T = qpsvt.PairSVT(f)
for backend in ("reduced", "projector", "polar"):
    print(f"{backend:>10}:", np.abs(T.to(backend)(pair) - ref).max())
