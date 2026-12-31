# MoTaR: Detecting Machine-Generated Text with Mode-Tail Residuals

Anonymous code for the paper of the same title. Mode-Tail Residuals (MoTaR) scores a text from one forward pass of a frozen causal language model. It combines a two-branch centered logit with two rank residuals: the modal residual (use of the model's top token relative to expectation) and the tail residual (avoidance of the rare end of the vocabulary).

MoTaR fits no weights. Its constants were chosen on labeled development data, and thresholds need labeled calibration data.

## Rebuilding this version

The comparison covers formally published methods and the paper's own diagnostic controls. The tables and plots read the retained aggregate rows at their stored precision. Figure 2 follows one RAID development recipe. Its five displayed words, four plotted positions and document reductions are bundled with the drawing. All other empirical figures use aggregate files. The original timings were measured on a shared device in a larger interleaved run. A fresh run times only the methods shown here, so scheduling and absolute latency may differ.

### Reproduce the displays

Run these commands from the extracted root after the integrity checks, in a working copy. The scripts read the included plot inputs and write ten figures and 32 tables under `build/`. See the [figure guide](graphics/README.md) for the inputs and editable drawings. Use Times New Roman and the plotting dependencies in `graphics/`.

~~~bash
python -m pip install -r graphics/requirements.txt
python graphics/verify.py
python graphics/build_all.py
~~~

## Quick check

The checks run on CPU using the included files.

```bash
python -m pip install -r requirements-light.txt
export PYTHONPATH="$PWD/code"
python -m unittest discover -s code/tests   # 57 tests
python code/verify.py --files               # manifest and consistency of the aggregates
python code/reported.py                     # selected statements of the paper against the aggregates
```

The statement checker compares 460 values in 195 numerical checks with the aggregate results and published reference tables. It rejects blank or nonfinite records. The figure and table generators provide a separate check of the displayed results.

## Score one text

```python
from motar import score_logits
# logits: [n, vocabulary] tensor, row t predicts targets[t]. No padding, no special tokens.
score = score_logits(logits, targets)       # higher means stronger machine evidence
```

The score is not a probability. On EvoBench its modal term works against it, short texts are poorly covered, and thresholds set on RAID flag many TOEFL essays. Do not use it to judge individuals.

## Contents

| Path | Purpose |
| --- | --- |
| `code/motar.py` | The score, from logits or from stored per-position statistics |
| `code/detectors.py`, `dual.py`, `original_controls.py`, `likelihood.py` | NTS and the other published baselines |
| `code/extract.py`, `evaluate.py`, `suite.py`, `paired.py` | Extraction, calibration, evaluation, ablations and bootstrap |
| `code/diagnostics.py`, `cohorts.py`, `upstream.py`, `transfer_intervals.py`, `extension_intervals.py`, `histograms.py`, `profiles.py`, `aggregates.py`, `timing.py` | Secondary analyses |
| `code/verify.py`, `reported.py`, `replay_check.py` | Checks of the aggregates, of selected statements in the paper and of a fresh replay |
| `code/tests/` | Tests of the score, its identities and guards, ties, calibration, grouping, the baselines, the added intervals, the statement check, the score histograms and the drawing of Figure 2. None needs a model |
| `graphics/` | Sources of the ten figures and 32 tables. `graphics/pipeline/` holds Figure 2 as an editable draw.io file and as SVG |
| `protocols/` | Fixed configuration, development record, source revisions and checksums, published reference values |
| `results/` | Aggregate results only. See `results/README.md` |

`REPRODUCIBILITY.md` describes the full replay, which needs the public datasets and models.

## Not included

The release excludes complete documents, score arrays, trace caches, weights and third-party source code. Obtain those from their sources at the revisions in `protocols/assets.json` and follow their terms.
