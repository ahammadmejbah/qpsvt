"""Build the qpsvt user guide PDF: run every ```python run block and insert its real output."""
import contextlib
import html
import inspect
import io
import re
import sys
import warnings

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer, TextLexer
from weasyprint import HTML

import qpsvt

warnings.filterwarnings("ignore")
SRC, OUT = sys.argv[1], sys.argv[2]
text = open(SRC, encoding="utf-8").read()
ns = {}
blocks = []
FMT = HtmlFormatter(nowrap=False, cssclass="hl")


def run_block(m):
    lang, flag, code = m.group(1), m.group(2), m.group(3)
    lexer = PythonLexer() if lang == "python" else TextLexer()
    out_html = highlight(code, lexer, FMT)
    if flag == "run":
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"<block {len(blocks)}>", "exec"), ns)
        out = buf.getvalue().rstrip()
        if out:
            out_html += f'<div class="outlabel">Output</div><pre class="output">{html.escape(out)}</pre>'
    key = f"@@BLOCK{len(blocks)}@@"
    blocks.append(out_html)
    return "\n\n" + key + "\n\n"


text = re.sub(r"```(\w+)(?: (run))?\n(.*?)```", run_block, text, flags=re.S)


def first_line(obj):
    d = inspect.getdoc(obj) or ""
    d = d.strip().split("\n\n")[0].replace("\n", " ")
    d = re.sub(r":\w+:`~?([^`]*)`", r"\1", d).replace("``", "")
    return d


def api_rows(title, items):
    rows = []
    for name, obj in items:
        try:
            sig = str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = ""
        sig = re.sub(r"'([^']*)'", r"\1", sig).replace("Optional[", "Opt[")
        sig = sig.replace("(self, ", "(").replace("(self)", "()")
        rows.append(f"<tr><td><code>{html.escape(name)}{html.escape(sig)}</code></td><td>{html.escape(first_line(obj))}</td></tr>")
    return f"<h3>{title}</h3><table class='api'><tr><th>Name and signature</th><th>Description</th></tr>{''.join(rows)}</table>"


from qpsvt import divergences, functional, lda, nn, poly  # noqa: E402

P = qpsvt.Pair
api = "".join([
    api_rows("qpsvt (top level)", [("Pair", P), ("pair", qpsvt.pair), ("PairSVT", qpsvt.PairSVT),
                                    ("Compose", qpsvt.Compose), ("estimate_spectrum", qpsvt.estimate_spectrum),
                                    ("PairLDA", qpsvt.PairLDA), ("lda_factors", lda.lda_factors),
                                    ("psd_power", qpsvt.psd_power),
                                    ("available_backends", qpsvt.available_backends),
                                    ("set_default_backend", qpsvt.set_default_backend),
                                    ("get_default_backend", qpsvt.get_default_backend),
                                    ("register_backend", qpsvt.register_backend)]),
    api_rows("Pair methods", [(f"Pair.{n}", getattr(P, n)) for n in
                              ("from_states", "random", "gsvd", "principal_angles", "projectors",
                               "feature_directions", "transform", "walk")]),
    api_rows("PairSVT methods", [(f"PairSVT.{n}", getattr(qpsvt.PairSVT, n)) for n in ("forward", "to", "apply")]),
    api_rows("qpsvt.poly", [(n, getattr(poly, n)) for n in poly.__all__] +
             [(f"Polynomial.{n}", getattr(poly.Polynomial, n)) for n in ("sup_norm", "normalized")]),
    api_rows("qpsvt.functional", [(n, getattr(functional, n)) for n in functional.__all__]),
    api_rows("qpsvt.divergences", [(n, getattr(divergences, n)) for n in divergences.__all__]),
    api_rows("qpsvt.datasets", [(n, getattr(qpsvt.datasets, n)) for n in qpsvt.datasets.__all__]),
    api_rows("qpsvt.nn (PyTorch)", [(n, getattr(nn, n)) for n in nn.__all__]),
])

body = markdown.markdown(text, extensions=["tables", "attr_list", "md_in_html"])
for i, b in enumerate(blocks):
    body = body.replace(f"<p>@@BLOCK{i}@@</p>", b).replace(f"@@BLOCK{i}@@", b)
body = body.replace("<p>@@API@@</p>", api)

# number chapters and sections, build the table of contents
toc, ch, sec = [], 0, 0


def number(m):
    global ch, sec
    tag, title = m.group(1), m.group(2)
    if tag == "h1":
        ch += 1
        sec = 0
        anchor = f"c{ch}"
        toc.append(f"<li class='tc1'><a href='#{anchor}'>{ch}&nbsp;&nbsp;{title}</a></li>")
        return f"<h1 id='{anchor}'><span class='num'>{ch}</span>{title}</h1>"
    sec += 1
    anchor = f"c{ch}s{sec}"
    toc.append(f"<li class='tc2'><a href='#{anchor}'>{ch}.{sec}&nbsp;&nbsp;{title}</a></li>")
    return f"<h2 id='{anchor}'>{ch}.{sec}&nbsp;&nbsp;{title}</h2>"


body = re.sub(r"<(h1|h2)>(.*?)</\1>", number, body)

css = FMT.get_style_defs(".hl") + open(__file__.replace("build.py", "style.css")).read()
cover = f"""
<section class="cover">
  <div class="kicker">User guide</div>
  <div class="title">qpsvt</div>
  <div class="subtitle">Quantum pairwise singular value transformation in Python</div>
  <div class="rule"></div>
  <div class="meta">Version {qpsvt.__version__} &middot; 12 December 2026<br>Mejbah Ahammad</div>
  <pre class="coverc">import qpsvt
pair = qpsvt.Pair(A, B)                       # B may be singular
out  = pair.transform(qpsvt.poly.erf(3.0, 21))  # U f(C) W*</pre>
</section>
<section class="toc"><h1 class="tochead">Contents</h1><ul>{''.join(toc)}</ul></section>
"""
doc = f"<html><head><meta charset='utf-8'><title>qpsvt user guide</title><style>{css}</style></head><body>{cover}<main>{body}</main></body></html>"
open(OUT.replace(".pdf", ".html"), "w", encoding="utf-8").write(doc)
HTML(string=doc).write_pdf(OUT)
print("blocks run:", sum(1 for b in blocks if "Output" in b), "of", len(blocks))
