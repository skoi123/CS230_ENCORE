# ENCORE poster

The poster is a 30 in × 20 in landscape PDF, the size the course requires. It is due on Gradescope Wed Dec 9, 8:30 AM. The poster session is 9–10 AM at spot 62.

- `poster.tex` is the source, a single file. All charts and the model diagram are drawn in TikZ/pgfplots inside it, so there are no image files.
- `poster.pdf` is the compiled poster. A copy is in `deliverables/ENCORE_poster.pdf`.

## Edit and compile

**Overleaf:** upload `poster.tex` to a new project. Use the pdfLaTeX compiler. All packages it needs are in standard TeX Live.

**Local:**
```bash
cd poster && tectonic poster.tex
```
`latexmk -pdf poster.tex` also works.

After editing, copy the new PDF to `deliverables/ENCORE_poster.pdf`.

## Where things are in `poster.tex`

| What | Where |
|---|---|
| Colours (cardinal header; chart series blue = ours, orange = stats MLP, green = metadata MLP) | `\definecolor` block at the top |
| Font sizes (body 20.5 pt) | `\bodysize`, `\smallsize`, `\tinysize` |
| Title, names, emails, QR link | `HEADER` block |
| Sections | `COLUMN 1` to `COLUMN 4` blocks. Each column is a fixed-height `minipage`, so check that the last line of each column still fits after you edit. |
| Numbers | They come from `final_report/analysis.json` and the README results table. Train/val/test MAE are means over 3 seeds. The CIs are paired artist-bootstrap intervals. |

## To do

- Sahil's email in the header is still the placeholder `SAHIL-EMAIL@stanford.edu`.
