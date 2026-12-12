# Building the PDF user guide

`guide.md` is the source. `build.py` runs every ```` ```python run ```` block with the installed
qpsvt, puts its real output under the code, generates the API tables from the package, and writes
the PDF with WeasyPrint.

```
pip install "..[all,test]" weasyprint markdown pygments
python build.py guide.md ../qpsvt_user_guide.pdf
```
