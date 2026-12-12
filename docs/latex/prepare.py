"""Turn guide.md into LaTeX for the QSL template: run each ```python run block with the installed
qpsvt, insert its real output, generate the API tables, convert with pandoc."""
import contextlib
import inspect
import io
import re
import subprocess
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import qpsvt  # noqa: E402

warnings.filterwarnings("ignore")
SRC, OUT = sys.argv[1], sys.argv[2]
text = open(SRC, encoding="utf-8").read()

# ---------------------------------------------------------------- citations and template-specific text
CITES = [
    ("simulates the algorithm of the paper *QPSVT: Quantum Pairwise Singular Value\nTransformation* (M. Ahammad, submitted to *Quantum*)",
     "simulates the algorithm of the paper *QPSVT: Quantum Pairwise Singular Value\nTransformation* \\citep{Ahammad2026QPSVT}"),
    ("designed to feel like PyTorch:", "designed to feel like PyTorch \\citep{Paszke2019}:"),
    ("(Wx convention; Dong, Meng, Whaley and Lin, 2021)", "(Wx convention, \\citealp{Dong2021})"),
    ("The CS decomposition gives", "The CS decomposition \\citep{VanLoan1976,PaigeSaunders1981} gives"),
    ("QSVT on this pair of projectors,", "QSVT \\citep{Gilyen2019,Martyn2021} on this pair of projectors,"),
    ("which the paper shows is optimal.", "which the paper shows is optimal \\citep{Ahammad2026QPSVT}."),
    ("returns the Qiskit `QuantumCircuit` itself:", "returns the Qiskit \\citep{Qiskit2024} `QuantumCircuit` itself:"),
    ("`qpsvt.divergences` computes divergences from this pair,",
     "`qpsvt.divergences` computes divergences, including the maximal f-divergences \\citep{Matsumoto2018}, from this pair,"),
    ("`qpsvt.PairLDA` is a scikit-learn style estimator.", "`qpsvt.PairLDA` is a scikit-learn \\citep{Pedregosa2011} style estimator."),
    ("If you use qpsvt, please cite: M. Ahammad, *QPSVT: Quantum Pairwise Singular Value\nTransformation*, submitted to *Quantum* (2026).",
     "If you use qpsvt, please cite the paper \\citep{Ahammad2026QPSVT}."),
]
for a, b in CITES:
    assert a in text, a
    text = text.replace(a, b)

text = text.replace("Every code example in this guide was run with qpsvt 0.2.0 when the PDF was built, and the output\nprinted under each example is the real output of that run.",
                    "Every code example in this guide was run with qpsvt 0.2.0 when this document was compiled, and the\noutput printed under each example is the real output of that run.")

text = text.replace("| `ValueError: \\|p\\| reaches ... >= 1` |", "| `ValueError: ... no QSP phases exist` |")
assert "no QSP phases exist` |" in text
text = re.sub(r'<div class="note"><b>(.*?)</b>(.*?)</div>',
              lambda m: "\\begin{notebox}\\textbf{" + m.group(1) + "}" + m.group(2).replace("\n", " ") + "\\end{notebox}",
              text, flags=re.S)
text = re.sub(r'<div class="eq">.*?</div>',
              lambda m: r"$$Q_1 = U C W^{*},\qquad Q_2 = V S W^{*},\qquad C^2 + S^2 = I,\qquad \mu_i = c_i / s_i.$$",
              text, flags=re.S)
text = re.sub(r"<sub>(.*?)</sub>", r"\\textsubscript{\1}", text)
text = re.sub(r"<sup>(.*?)</sup>", r"\\textsuperscript{\1}", text)

# ---------------------------------------------------------------- figure after the polynomial constructors table
FIG = r"""
```{=latex}
\begin{figure}[H]
  \centering
  \includegraphics[width=\textwidth]{fig_filters.pdf}
  \caption{Polynomial filters from \texttt{qpsvt.poly}, evaluated with their QSP phases. Left: odd filters,
  which give $U p(C) W^{*}$. Right: even filters, which give $W p(C) W^{*}$, and an odd filter learned with
  \texttt{qpsvt.nn.PairFilter} (Section~\ref{sec:torch}) that keeps the three directions with the largest
  cosines of a blur/difference pair. It is fitted only at the cosines $c_i$ (dots), so it oscillates freely
  between them, but it stays within $[-1, 1]$ because it is defined by its phases.}
  \label{fig:filters}
\end{figure}
```
"""
text = text.replace("The named constructors shrink their result slightly", FIG + "\nThe named constructors shrink their result slightly")
text = text.replace("# Trainable phases with PyTorch", "# Trainable phases with PyTorch {#sec:torch}")

# ---------------------------------------------------------------- run the examples
ns = {}
count = 0


def env(code, name, title, opts=""):
    return "\\begin{" + name + "}" + (f"[{opts}]" if opts else "") + "{" + title + "}\n" + code.rstrip("\n") + "\n\\end{" + name + "}\n"


def raw(tex):
    return "\n```{=latex}\n" + tex + "```\n"


TASK_NAMES = ['check_installation', 'quick_start_pair', 'quick_start_transform', 'creating_pairs', 'pair_properties', 'singular_matrices', 'polynomial_constructors', 'phases_and_fit_error', 'custom_polynomial', 'pair_transform', 'pairsvt_module', 'compose_modules', 'functional_interface', 'comparing_backends', 'default_backend', 'custom_backend', 'qiskit_circuit', 'full_rank_divergences', 'singular_sigma_divergences', 'qsvt_divergence_estimate', 'spectrum_estimation', 'lda_wine', 'lda_singular_scatter', 'learning_a_filter', 'trained_phases_to_circuit', 'warm_start_and_gradients', 'viz_spectrum_filter', 'viz_matrix_vector', 'viz_qpe_backends', 'viz_training_state', 'research_code_api']


FIG_CAPTIONS = {
    "viz_spectrum_filter": "Output of \\texttt{viz\\_spectrum\\_filter.py}. Left: \\texttt{plot\\_spectrum} of the 16-point "
                           "blur/difference pair; the triangle is the infinite $\\mu_1$ (constant vector, seen by $A$ only). "
                           "Right: \\texttt{plot\\_filter} of a step filter, with the cosines $c_i$ of the pair.",
    "viz_matrix_vector": "Output of \\texttt{viz\\_matrix\\_vector.py}: \\texttt{plot\\_matrix} of the transformed matrix "
                         "$U f(C) W^{*}$ and \\texttt{plot\\_vector} of its action on the all-ones vector.",
    "viz_qpe_backends": "Output of \\texttt{viz\\_qpe\\_backends.py}. Left: \\texttt{plot\\_qpe}, the 7-bit "
                        "phase-estimation distribution with the true cosines (dashed). Right: \\texttt{plot\\_backends}, "
                        "the error of each backend against the exact GSVD.",
    "viz_training_state": "Output of \\texttt{viz\\_training\\_state.py}. Left: \\texttt{plot\\_training}, the loss while "
                          "training QSP phases. Right: \\texttt{plot\\_vector} of a complex eigenvector; the bar colour "
                          "shows the phase.",
}


def run_block(m):
    """Code and its output as macOS Terminal windows; kept on one page when they fit (< 42 lines)."""
    global count
    lang, flag, figname, code = m.group(1), m.group(2), m.group(3), m.group(4)
    if lang != "python":
        return raw(env(code, "macshell", "zsh"))
    if flag != "run":
        return raw(env(code, "maccode", "snippet.py"))
    count += 1
    fname = TASK_NAMES[count - 1].replace("_", "\\textunderscore{}") + ".py"
    name = fname
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, f"<block {count}>", "exec"), ns)
    res = buf.getvalue().rstrip()
    short = code.count("\n") + res.count("\n") < 42
    opts = "unbreakable" if short else ""
    tex = env(code, "maccode", name, opts)
    if res:
        tex += env(res, "macout", "zsh \\textemdash{} python3 " + fname, opts)
    if short:
        tex = "\\par\\noindent\\begin{minipage}{\\linewidth}\n" + tex + "\\end{minipage}\\par\\medskip\n"
    if figname:
        import matplotlib.pyplot as plt
        plt.close("all")
        tex += ("\\begin{figure}[H]\n\\centering\n\\includegraphics[width=\\textwidth]{" + figname + ".pdf}\n"
                "\\caption{" + FIG_CAPTIONS[figname] + "}\n\\label{fig:" + figname + "}\n\\end{figure}\n")
    return raw(tex)


text = re.sub(r"```(\w+)(?: (run)(?: figure=(\w+))?)?\n(.*?)```", run_block, text, flags=re.S)


# ---------------------------------------------------------------- API tables
def first_line(obj):
    d = (inspect.getdoc(obj) or "").strip().split("\n\n")[0].replace("\n", " ")
    d = re.sub(r":\w+:`~?([^`]*)`", r"\1", d).replace("``", "`")
    parts = d.split("`")
    for i in range(0, len(parts), 2):            # escape markdown outside code spans
        t = parts[i].replace("\\", "\\\\")
        for ch in "*_^~[]<>$":
            t = t.replace(ch, "\\" + ch)
        parts[i] = t
    return "`".join(parts).replace("|", "\\|")


def api_table(title, items):
    rows = []
    for name, obj in items:
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = ""
        sig = re.sub(r"'([^']*)'", r"\1", sig).replace("Optional[", "Opt[").replace("(self, ", "(").replace("(self)", "()")
        sig = re.sub(r" -> .*$", "", sig)
        rows.append(f"| `{name}{sig}` | {first_line(obj)} |")
    head = "| Name and signature | Description |\n|-------------------------------------------|------------------------------------------|"
    return f"## {title}\n\n{head}\n" + "\n".join(rows) + "\n"


from qpsvt import divergences, functional, lda, nn, poly  # noqa: E402
from qpsvt import plot as qplot  # noqa: E402

P = qpsvt.Pair
api = "\n".join([
    api_table("Top level", [("Pair", P), ("pair", qpsvt.pair), ("PairSVT", qpsvt.PairSVT),
                            ("Compose", qpsvt.Compose), ("estimate_spectrum", qpsvt.estimate_spectrum),
                            ("PairLDA", qpsvt.PairLDA), ("lda_factors", lda.lda_factors),
                            ("psd_power", qpsvt.psd_power), ("available_backends", qpsvt.available_backends),
                            ("set_default_backend", qpsvt.set_default_backend),
                            ("get_default_backend", qpsvt.get_default_backend),
                            ("register_backend", qpsvt.register_backend)]),
    api_table("Pair and PairSVT methods",
              [(f"Pair.{n}", getattr(P, n)) for n in ("from_states", "random", "gsvd", "principal_angles", "projectors",
                                                      "feature_directions", "transform", "walk")] +
              [(f"PairSVT.{n}", getattr(qpsvt.PairSVT, n)) for n in ("forward", "to", "apply")]),
    api_table("qpsvt.poly", [(n, getattr(poly, n)) for n in poly.__all__] +
              [(f"Polynomial.{n}", getattr(poly.Polynomial, n)) for n in ("sup_norm", "normalized")]),
    api_table("qpsvt.functional", [(n, getattr(functional, n)) for n in functional.__all__]),
    api_table("qpsvt.divergences", [(n, getattr(divergences, n)) for n in divergences.__all__]),
    api_table("qpsvt.datasets", [(n, getattr(qpsvt.datasets, n)) for n in qpsvt.datasets.__all__]),
    api_table("qpsvt.nn (PyTorch)", [(n, getattr(nn, n)) for n in nn.__all__]),
    api_table("qpsvt.plot (matplotlib)", [(n, getattr(qplot, n)) for n in qplot.__all__]),
])
text = text.replace("The tables below are generated from the installed package: the signature and the first line of\neach docstring.\n\n@@API@@",
                    "The tables below are generated from the installed package: the signature and the first line of\neach docstring.\n\n" + api)
assert "@@API@@" not in text

open(OUT.replace(".tex", ".md"), "w", encoding="utf-8").write(text)
tex = subprocess.run(["pandoc", "-f", "markdown+raw_tex+raw_attribute-implicit_figures", "-t", "latex", "--columns=90"],
                     input=text, capture_output=True, text=True, check=True).stdout
tex = tex.replace("Q̂", "\\ensuremath{\\hat{Q}}").replace("D̂", "\\ensuremath{\\hat{D}}")
open(OUT, "w", encoding="utf-8").write(tex)
print("examples run:", count)
