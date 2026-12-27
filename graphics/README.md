# Figure and table sources

`python build_all.py` reads `../results` and writes `../build/figures/*.pdf` and `../build/tables/*.tex`. It needs numpy, pandas, matplotlib and a local copy of Times New Roman (regular). The font file is not redistributed.

`style.py` draws at final print size, so 1 pt in a script is 1 pt on paper. On save it rejects any label that is not Times New Roman regular, lies outside 10 to 10.95 pt, contains mathtext, leaves the canvas or overlaps another label, and any axes title.

| Script | Data |
| --- | --- |
| `fig_example.py` | exact arithmetic for the two-text example |
| `fig_pipeline.py` | schematic |
| `fig_domains.py` | `all.csv`. NTS and MoTaR measured in the same domains |
| `fig_mechanism.py` | `deciles.csv`, `ablation_paired.csv`, `evo_mechanism.csv`, `paired_extensions.csv`. HART and EvoBench traces sit in separate panels with one legend |
| `fig_false_alarm.py` | `falcon_negative.csv` |
| `fig_length.py`, `fig_perturbation.py` | `subgroups.csv` |
| `fig_language.py` | `transfer_intervals.csv` |
| `tables.py` | all tables. Baselines come from `native_controls.csv`, `lrr_bf16.csv`, `dual_operating.csv` and `extended_provenance.csv` |
