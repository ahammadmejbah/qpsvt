"""Plot a pair's spectrum, a filter, the transformed matrix and a phase-estimation run.

Needs: pip install "qpsvt[plot]"
"""
import matplotlib.pyplot as plt

import qpsvt
import qpsvt.plot as qplt

pair = qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=16))
f = qpsvt.poly.step(cut=0.5, width=0.05, degree=61)

fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
qplt.plot_spectrum(pair, ax=axs[0, 0])
qplt.plot_filter(f, pair=pair, ax=axs[0, 1])
qplt.plot_matrix(pair.transform(f), ax=axs[1, 0], title="U f(C) W*")
qplt.plot_qpe(qpsvt.estimate_spectrum(pair, bits=7, seed=0), pair=pair, ax=axs[1, 1])
fig.savefig("qpsvt_plots.png", dpi=150)
print("saved qpsvt_plots.png")
if plt.get_backend().lower() != "agg":      # no window when running headless
    plt.show()
