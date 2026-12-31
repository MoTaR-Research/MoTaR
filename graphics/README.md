# Rebuilding the figures and tables

Use Python 3.11, the dependencies in `graphics/requirements.txt` and a local copy of Times New Roman Regular. Set `TIMES_NEW_ROMAN` to the path to its TrueType file when needed. Run the following commands from the repository root.

~~~sh
python graphics/verify.py
python graphics/build_all.py
~~~

The renderer writes ten PDFs to `build/figures` and 32 LaTeX tables to `build/tables`. It reads aggregate records at their retained precision. The table generator keeps published reference blocks separate from measured results. See [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for those sources.

## The RAID example in Figures 2 and 3

The figure shows a window of four scored tokens after the word *In* in a RAID development recipe. The scores at the right use all 379 predicted positions in the 380-token input. The selection used the domain, length, eligibility and readability of the short window before examining the score.

`pipeline/display.json` contains the five printed words, probability masses by rank group, observed intervals, relative column lengths and the reductions used in the fusion step. The script plots the square root of each group mass and reports the observed probability on its original scale. It computes the tail residual over the observed interval. Each feature column has its own scale. The script combines the two full-document branch means with the entropy-weighted support term before rounding. The four rows alone cannot recover the full document score.

`pipeline/fig_pipeline.drawio` contains 51 editable labels and 25 connected arrows. Three text-free images supply six illustration placements. `pipeline/fig_pipeline_vector.drawio` uses vector shapes throughout. `pipeline/fig_pipeline.svg` supplies the paths and labels to the PDF renderer. The editable sources are independent. The tests compare the labels and connected endpoints, and the renderer checks the data marks. To export the vector-only variant separately, run `MOTAR_FIGURES=build/vector python graphics/fig_pipeline.py --vector`.

## Plot inputs

The four task codes R2, H3, H2 and H1 mean RAID, HART L3, HART L2 and HART L1. The HART tasks share records. In the CSV files G means a machine draft, M in the paper. H is a human draft. A suffix of -edit denotes a revised draft. The twelve configurations and their display names are listed in graphics/comparisons.py. The historical key crc is MoTaR. A second high-precision NTS control, meanstd, is kept for numerical checks and prefixes. It is excluded from the twelve-way rankings. Reported ranks use unrounded values. Per-cell maxima need not come from a single detector.

| Figure | Quantities and source |
|---|---|
| 1 | Constructed common-distribution examples from graphics/construction.py. The two-token pair ties under equal-weight likelihood at every positive temperature, log rank, LRR and NTS. The additional weighted control appears in Appendix E. |
| 2 | One archived Falcon-7B score and four consecutive feature rows, as described above. The output is a continuous score, not a calibrated probability. |
| 3 | Analytical slopes and interval averages from the locked configuration. location_terms.csv counts positions across the two primary test corpora once. Five numerical-guard cases are excluded from the slope denominator only. |
| 4 | all.csv, dual_operating.csv, native_controls.csv and lrr_bf16.csv. Independent competitor maximum per task, domain and metric, using task-level development cutoffs. |
| 5 | family_pairs.csv, pair_margin_hist.csv and edit_transitions.csv. Fixed L2 development signs across all four pairings. Percentile ranks use the midrank over all 8,000 documents. The histogram plots the within-family rank difference in bins of 5 percentage points. The paired rate gives ties half credit. In the transition counts, 1, 0 and -1 denote a win, a tie and a loss. |
| 6 | location_terms.csv aggregates each weighted token contribution divided by the original scored length, then averages across documents. Cumulative values preserve this denominator. Panels (c) and (d) show the machine-minus-human gap for edited HART pairs and EvoBench. Panel (e) uses full minus ablated AUROC. A gain from removing a term reverses that sign and the interval endpoints. contrasts.csv checks the endpoints. ablation_paired.csv and paired_extensions.csv supply paired intervals. |
| 7 | operating_comparison.csv retains all twelve development operating points per task. Panel (a) shows the recall leaders and NTS. For the L1 comparison in Section 5.5, filter to `task=H1` and `policy=DEV05`. Compute test FPR as `test_fp / (test_n - test_positive)` for all twelve configurations. The key `fast` denotes two-model Fast-DetectGPT and `fastsame` uses one model. falcon_negative.csv gives counts and Wilson intervals for the two external cohorts. The 5% criterion applies only to threshold selection on development data. low_fpr_profiles.csv separately records the empirical test ROC. The two protocols are not interchangeable. |
| 8 | length_comparison.csv groups natural lengths. capped_curves.csv scores the same long documents after prefix truncation and recomputes relative positions, keeping full-development directions. The two operations have different populations. matched_length.csv supplies a cross-check. |
| 9 | condition_comparison.csv includes twelve configurations and a separate numerical check. The first twelve groups partition both classes. Decoding and penalty settings reuse all 2,000 human negatives. |
| 10 | transfer_scores.csv contains recall, false-positive rate counts and AUROC for five measured single-model configurations. The difference is MoTaR AUROC minus the maximum of the other four measured rows in each task and language. A negative difference identifies a higher measured AUROC for TempTest on Arabic and Chinese L3 and Spanish and Chinese L1, or for NTS on French L1. The two-model scores reported in Table 29 are excluded from this calculation. |

Rates are fractions unless marked as percentages. The suffix `_pp` denotes percentage points. `code/aggregates.py` gives the reductions from aligned scores and token traces. The released aggregate files suffice to render the plots.
