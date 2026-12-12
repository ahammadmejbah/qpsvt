"""Learn QSP phases with PyTorch autograd, then run them as a quantum transformation.

Needs: pip install "qpsvt[torch]"
"""
import numpy as np
import torch

import qpsvt
from qpsvt.nn import PairFilter

pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=24))
g = pair.gsvd()
target = torch.tensor((np.arange(len(g.c)) < 3) * 0.9)     # keep the top 3 directions, drop the rest

model = PairFilter(pair, degree=21)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for step in range(300):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.4e}")

# The trained phases are a valid QSP sequence by construction: run them on a simulator backend.
T = qpsvt.PairSVT(phases=model.phases_numpy(), backend="reduced")
print("max |torch - QSVT simulation| =", np.abs(model().detach().numpy() - T(pair)).max())
