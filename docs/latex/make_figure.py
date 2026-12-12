"""Figure: qpsvt filters evaluated through their QSP phases, and a filter learned with qpsvt.nn."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import qpsvt
from qpsvt import poly
from qpsvt.nn import PairFilter

import glob
from matplotlib import font_manager
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf") + glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm/lmroman10-*.otf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
x = np.linspace(-1, 1, 801)
qsp = lambda p: qpsvt.qsp_wx_many(x, p.phases).real          # evaluated through the phases

fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1), constrained_layout=True)
for p, lab, ls in [(poly.erf(3.0, 21), "erf$(k{=}3)$, $d{=}21$", "-"),
                   (poly.step(0.5, 0.05, 61), "step$(0.5)$, $d{=}61$", "--"),
                   (poly.sign(0.2, 1e-4), "sign$(\\delta{=}0.2)$, $d{=}101$", ":")]:
    ax[0].plot(x, qsp(p), ls, lw=1.3, label=lab)
ax[0].set(xlabel="$x$ (cosine $c$)", ylabel="$p(x)$", title="Odd filters", ylim=(-1.05, 1.05))
ax[0].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=24))
target = torch.tensor((np.arange(len(pair.c)) < 3) * 0.9)
torch.manual_seed(0)
model = PairFilter(pair, degree=21)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(301):
    opt.zero_grad()
    loss = ((model.filter_values() - target) ** 2).mean()
    loss.backward()
    opt.step()
learned = model.to_polynomial()
for p, lab, ls in [(poly.threshold(0.4, 0.05, 40), "threshold$(0.4)$, $d{=}40$", "-"),
                   (poly.power(0.5, 20), "$|x|^{1/2}$, $d{=}20$", "--"),
                   (learned, "learned, $d{=}21$", "-")]:
    ax[1].plot(x, qsp(p), ls, lw=1.3 if lab[0] != "l" else 1.0, label=lab)
ax[1].plot(pair.c, target.numpy(), "o", ms=3, color="k", label="target at $c_i$")
ax[1].set(xlabel="$x$ (cosine $c$)", title="Even filters and a learned odd filter", ylim=(-1.05, 1.05))
ax[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.savefig("fig_filters.pdf")
print("saved")
