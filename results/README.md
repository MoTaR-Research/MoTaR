# Aggregate results

Scores and rates are fractions. Columns that end in `_pp` are percentage points, and so are the interval columns `low`, `median` and `high` beside them. In `*_negative.csv` and `*_unique.csv`, `low` and `high` bound a rate and are fractions.

| Key | Meaning |
| --- | --- |
| `crc` | MoTaR. The key predates the method's current name and is kept so that files stay comparable |
| `r0` | NTS, released function and precision |
| `meanstd`, `eq7` | NTS in higher precision, with the released scale and with the joint scale |
| `signed` | Centered logit without reflection |
| `dual_only`, `no_mode`, `no_tail` | MoTaR without both terms, without the modal term, without the tail term |
| `fast`, `binoculars`, `irm`, `lrr_bf16` | External baselines |
| `R2`, `H3`, `H2`, `H1` | RAID and HART Levels 3, 2 and 1 |
| `G`, `G-edit`, `H`, `H-edit` | HART machine draft, edited machine draft, human draft, edited human draft |
| `E_all`, `X_ar`, `X_zh`, `X_fr`, `X_es` | EvoBench and HART news in four languages |
| `head` in `deciles.csv` | Mean modal term by tenth of the text |
| `penalty` in `contrasts.csv` | Mean modal term with the position weight |

Main files: `all.csv` (every score, task, domain and calibration policy), `base.csv` (primary paired intervals), `ablation_paired.csv`, `two_factor.csv`, `paired_hart.csv`, `subgroups.csv`, `evo*.csv`, `languages.csv`, `transfer_intervals.csv`, `upstream_*.csv` (check without shared RAID sources, separate from the primary comparison), `baseline_provenance.csv` (400 published values, the authors' logs and our first measurements), `extended_provenance.csv` (the same with the reruns of all baselines), `native_controls.csv` and `lrr_bf16.csv` (scores behind the reruns), `hart_histogram.csv` and `hart_quartiles.csv` (test scores of the four HART drafts, as counts in fixed bins of 0.01 and as quartiles, for Figure 5), `paired_extensions.csv` (ten post hoc, descriptive intervals: reflection, edited pairs by domain, and the two terms on EvoBench), `*_negative.csv` (human essays), `risk.csv` (thresholds and error rates).
