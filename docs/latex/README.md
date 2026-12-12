# User guide in the QSL LaTeX template

`main.tex` uses `qsl-template.sty`. The chapters are in `body.tex`, generated from `guide.md`.

To regenerate after changing `guide.md` or the package (needs pandoc and the installed qpsvt with all extras):

```
python make_figure.py                  # fig_filters.pdf
python prepare.py guide.md body.tex    # runs every example, inserts its output
latexmk -pdf main.tex                  # pdflatex + bibtex
```

To edit only the text, change `body.tex` and run `latexmk -pdf main.tex`.
