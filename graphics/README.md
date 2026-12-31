# Figure and table sources

`python build_all.py` reads `../results` and writes `../build/figures/*.pdf` and `../build/tables/*.tex`. It needs numpy, pandas, matplotlib and a local copy of Times New Roman (regular). The font file is not redistributed.

`style.py` draws at final print size, so 1 pt in a script is 1 pt on paper. On save it rejects any label that is not Times New Roman regular, lies outside 10 to 10.95 pt, contains mathtext, leaves the canvas or overlaps another label, and any axes title.

| Script | Data |
| --- | --- |
| `fig_example.py` | exact arithmetic for the two-text example |
| `fig_pipeline.py` | converts `pipeline/fig_pipeline.svg` to PDF. No measured data |
| `fig_response.py` | exact response of Eq. 15 and the kernel of Eq. 8, with the constants of `code/motar.py` |
| `fig_domains.py` | `all.csv`. Differences between MoTaR and NTS in AUROC and F1 |
| `fig_drafts.py` | `hart_histogram.csv`, `hart_quartiles.csv`, `hart_support.csv` |
| `fig_mechanism.py` | `deciles.csv`, `ablation_paired.csv`, `evo_mechanism.csv`, `paired_extensions.csv`. HART and EvoBench traces sit in separate panels with one legend |
| `fig_false_alarm.py` | `falcon_negative.csv` |
| `fig_length.py`, `fig_perturbation.py` | `subgroups.csv` |
| `fig_language.py` | `transfer_intervals.csv` |
| `tables.py` | all tables. Baselines come from `native_controls.csv`, `lrr_bf16.csv`, `dual_operating.csv` and `extended_provenance.csv`, and the published language values from `../protocols/published_languages.csv` |

Colors keep one meaning throughout: blue and orange are MoTaR and NTS, purple and ochre are machine and human drafts, teal and rose are the modal and the tail term. Curves keep every vertex, because path simplification would turn histogram steps into slopes. Marker shape, line style, position or a label repeats every distinction.

## Editing Figure 2

`pipeline/fig_pipeline.drawio` is an uncompressed native draw.io file with live text and no picture. Every box, bar, line and label is a separate object in a named group. An arrow is a line and a separate head, so select both to move one, and lines do not follow a box that is moved. The editor works at four times print size. To make a PDF from an edited file, export it with draw.io desktop, then scale it so that the labels are 10.4 points:

```bash
draw.io -x -f pdf --crop --border 32 -o edited.pdf pipeline/fig_pipeline.drawio
```

`pipeline/fig_pipeline.svg` is the same drawing at print size, and `fig_pipeline.py` turns it into the PDF of the paper. It reads only straight paths and plain labels, so it does not read an SVG saved by another editor. `pipeline/example.py` computes the constructed five-word example, whose segments, bars and gray numbers are exact, and compares it with the released scorer. The first word is context, and the four words after it are scored.
