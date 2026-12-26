# MoTaR: Detecting Machine-Generated Text with Mode-Tail Residuals

Anonymous code for the paper of the same title. Mode-Tail Residuals (MoTaR) scores a text from one forward pass of a frozen causal language model. It combines a two-branch centered logit with two rank residuals: the modal residual (use of the model's top token relative to expectation) and the tail residual (avoidance of the rare end of the vocabulary).

MoTaR fits no weights. Its constants were chosen on labeled development data, and thresholds need labeled calibration data.

## Quick check

No model, GPU or text is needed.

```bash
python -m pip install -r requirements-light.txt
export PYTHONPATH="$PWD/code"
python -m unittest discover -s code/tests   # 38 tests
python code/verify.py --files               # manifest and consistency of the aggregates
python code/reported.py                     # selected statements of the paper against the aggregates
```

`reported.py` holds a hand-selected list of 164 statements from the text and captions. It reads all 394 expected values, sample sizes included, from `results/` and `protocols/`, and it refuses blank or nonfinite records. It does not check table cells, plotted values, derivations, chosen settings or three counts without an aggregate record, which its header names. It does not read the paper itself, so a pass says nothing about later edits.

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
| `code/detectors.py`, `dual.py`, `original_controls.py`, `likelihood.py` | NTS, CPD and the other baselines |
| `code/extract.py`, `evaluate.py`, `suite.py`, `paired.py` | Extraction, calibration, evaluation, ablations and bootstrap |
| `code/diagnostics.py`, `cohorts.py`, `upstream.py`, `transfer_intervals.py`, `extension_intervals.py`, `timing.py` | Secondary analyses |
| `code/verify.py`, `reported.py`, `replay_check.py` | Checks of the aggregates, of selected statements in the paper and of a fresh replay |
| `code/tests/` | Tests of the score, its identities and guards, ties, calibration, grouping, the baselines, the added intervals and the statement check. None needs a model |
| `protocols/` | Fixed configuration, development record, source revisions and checksums, published reference values |
| `results/` | Aggregate results only. See `results/README.md` |

`REPRODUCIBILITY.md` describes the full replay, which needs the public datasets and models.

## Not included

The package holds no texts, no document scores, no model weights and no third-party code. Obtain those from their sources at the revisions in `protocols/assets.json` and follow their terms.

## Use of generative AI

OpenAI Codex contributed to the design, implementation, execution and analysis of the experiments and to the original code and documentation. Anthropic Claude reviewed the code and results, added the identity tests, the check of selected statements and the script for the added intervals, renamed the method, and revised this documentation.
