# Changelog

## 0.3.0 (13 December 2026)

New
- `qpsvt.pennylane` (optional, `pip install "qpsvt[pennylane]"`): `PairQSVT` builds the QPSVT circuit
  with `qml.QSVT` and `qml.PCPhase` projectors plus one LCU qubit for the real part; `matrix`,
  state output, `success_probability`, `output_probabilities` (finite shots), `specs`, `ops` for use
  inside other QNodes (gate-level by default, `native=True` for one `qml.QSVT`). Differentiable in
  the phases with autograd, JAX and PyTorch (backprop) and with parameter-shift on any device,
  `lightning.qubit` included. `train_phases` (PennyLane `AdamOptimizer`), `qsvt_angles`,
  `full_phases`, `qsp_response`.
- `pennylane` backend (odd and even polynomials): `pair.transform(f, backend="pennylane")`.
- `pennylane` extra (PennyLane >= 0.45, also in `all`), 25 tests in `tests/test_pennylane.py` (skipped without
  PennyLane), `examples/07_pennylane.py`, `docs/pennylane.md`, a CI job with PennyLane, CPU PyTorch and JAX 0.7.1.

## 0.2.1 (12 December 2026)

- Zenodo DOI (10.5281/zenodo.25123691): README badge and software BibTeX, `CITATION.cff`, and
  project URLs on PyPI (repository, issues, user guide, DOI). The README figure now shows on PyPI.
- The source archive now includes `tests/conftest.py`, the reference tests and the examples
  (`MANIFEST.in`), so all 116 tests run from the sdist. The 0.2.0 sdist lacked them.

## 0.2.0 (12 December 2026)

First release as an installable package, built from the research code v1.1.

New
- `qpsvt.plot` (optional, `pip install "qpsvt[plot]"`): `plot_filter`, `plot_spectrum`, `plot_matrix`,
  `plot_vector`, `plot_qpe`, `plot_backends`, `plot_training`. 12 tests; `examples/06_plots.py`.
- User guide (`docs/qpsvt_user_guide.pdf`) in the QSL LaTeX template, with a Visualisation chapter.
- `Pair` object with cached GSVD, `mu`, `kappa`, `transform`, `from_states`.
- `qpsvt.poly`: `Polynomial` with cached QSP phases; `erf`, `sign`, `step`, `threshold`, `power`,
  `from_function`, `from_phases`.
- `PairSVT` and `Compose` modules; `qpsvt.functional`.
- Six backends behind one call (`exact`, `reduced`, `projector`, `polar`, `qiskit`, `full_stack`),
  `set_default_backend`, `register_backend`.
- `qpsvt.divergences`: `dmax`, `hilbert_metric`, `max_f_divergence`, `geometric_renyi`, with an
  exact and a QSVT method.
- `estimate_spectrum` (phase estimation on the walk operator).
- `PairLDA` (scikit-learn style).
- `qpsvt.nn` (optional PyTorch): `QSPPolynomial`, `PairFilter`, differentiable in the phases.
- `pyproject.toml` with extras, GitHub Actions CI, docs, examples.

Unchanged
- The v1.1 modules (`linalg`, `qsp`, `transform`, `spectrum`, `full_stack`, `data`, `circuit`,
  `examples`) and their top-level names.
- One tolerance relaxed in `tests/reference/test_full_stack.py` (unitarity of the dilation,
  1e-10 to 1e-8): on NumPy 2.5 / SciPy 1.18 the PSD square roots lose about sqrt(machine epsilon).
