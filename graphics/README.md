# Figure and table sources

Run `python graphics/build_all.py` from the release root. The scripts read `results/` and `protocols/`, then write ten vector PDFs to `build/figures/` and 32 LaTeX tables to `build/tables/`. Use the versions in `graphics/requirements.txt` and a local copy of Times New Roman regular. Set `TIMES_NEW_ROMAN` to the font file when necessary. The font file is not redistributed.

The figures use final print dimensions. The shared style checks family, weight, size, canvas boundaries and label collisions. Curve simplification is disabled to preserve bin edges. Colors identify the variable in the legend above each plot. Labels, line patterns, markers or fixed positions distinguish series.

| Figure and script | Inputs and interpretation |
| --- | --- |
| 1, fig_example.py | Constructed distributions with equal likelihood. |
| 2, fig_pipeline.py | Converts the editable vector example to PDF. See below. |
| 3, fig_response.py | Response in Eq. 15 and kernel in Eq. 8 using the score constants. |
| 4, fig_domains.py | all.csv. Paired differences from NTS in AUROC and F1, by domain. |
| 5, fig_drafts.py | hart_histogram.csv, hart_quartiles.csv and hart_support.csv. Eight histograms, quartiles and level-specific class counts. |
| 6, fig_mechanism.py | deciles.csv, ablation_paired.csv, evo_mechanism.csv and paired_extensions.csv. Decile means of the modal term, the relative position weights and full-minus-ablated effects. |
| 7, fig_false_alarm.py | falcon_negative.csv. Counts, rates and Wilson intervals under two RAID thresholds. |
| 8, fig_length.py | subgroups.csv. Four bins per task, with the first length and text count printed for each bin. |
| 9, fig_perturbation.py | raid_conditions.csv. Five detectors across twelve perturbations, two decoders and two repetition settings. |
| 10, fig_language.py | all.csv, languages.csv and protocols/published_languages.csv. Five news languages and their equal-weight mean. |

`tables.py` reads the retained numerical precision. It adds the published reference blocks described in `REPRODUCIBILITY.md`. The domain tables emphasize unrounded maxima. Entries that print alike can differ after the last digit shown.

## Editing Figure 2

`pipeline/fig_pipeline.drawio` is an uncompressed native draw.io file with live text and no picture. Every box, bar, line and label is a separate object in a named group. An arrow is a line and a separate head, so select both to move one, and lines do not follow a box that is moved. The editor works at four times print size. To make a PDF from an edited file, export it with draw.io desktop, then scale it so that the labels are 10.4 points:

```bash
draw.io -x -f pdf --crop --border 32 -o edited.pdf pipeline/fig_pipeline.drawio
```

`pipeline/fig_pipeline.svg` is the same drawing at print size, and `fig_pipeline.py` turns it into the PDF of the paper. It reads only straight paths and plain labels, so it does not read an SVG saved by another editor. `pipeline/example.py` computes the constructed five-word example, whose segments, bars and gray numbers are exact, and compares it with the released scorer. The first word is context, and the four words after it are scored.
