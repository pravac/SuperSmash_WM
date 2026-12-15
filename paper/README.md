# Paper

`main.tex` is the paper; `refs.bib` the bibliography. Tables (`tables/*.tex`) and figures (`figures/*.pdf`)
are generated from run outputs, so every number traces back to a result file:

```bash
.venv/bin/python paper/make_assets.py      # rebuild tables/ and figures/ from runs/
cd paper && latexmk -pdf main.tex          # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Numbers still waiting on a run are shown in red brackets (`\tbd{...}`); missing tables or figures show a
red placeholder box, so the document compiles at any stage.
