# Reproducing the results

`README.md` covers the checks that need no model. This file describes the full replay from public texts and models. Run every command from the package root. Each command uses a file in this package, or one that section 2 acquires. Keep corpora, weights, per-text scores and caches outside the package.

## 1. Environment

The measurements used Python 3.11.11, PyTorch 2.6.0 with CUDA 12.4, Transformers 4.53.3 and 24 GiB RTX 3090 GPUs. One such GPU suffices for the main extraction. The two-model baselines in `dual.py` need two.

```bash
python -m pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## 2. Inputs to acquire

`protocols/assets.json` lists the pinned revisions and the checksum of every file.

| Name | Source | Use |
| --- | --- | --- |
| `nts` | [NTS repository](https://github.com/Shixuan-Ma/NTS/tree/0ddf18ef50f352c9c996d9fe68c9895da34914ca) | Texts, labels, NTS and baseline functions |
| `essays` | [Liang et al. essays](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias/tree/1d05ed8242d4694a0ed7b73a79c52be8864470f9) | Human essays |
| `falcon` | [Falcon-7B](https://huggingface.co/tiiuae/falcon-7b/tree/ec89142b67d748a1865ea4451372db8313ada0d8) | Main language model |
| `instruct` | [Falcon-7B-Instruct](https://huggingface.co/tiiuae/falcon-7b-instruct/tree/8782b5c5d8c9290412416618f36a133653e85285) | Second model of the two-model baselines |
| `q05` | [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | Small language model |
| `raid` | [RAID corpus](https://huggingface.co/datasets/liamdugan/raid/tree/865cac74188466cb0c3b7574a10204007b57a459), `train.csv` (11.8 GB) | Source identifiers, section 7 only |

The pinned NTS revision has no licence file. Obtain each input from its source, follow its terms, and do not redistribute it with this package.

```bash
export WORK=/path/to/private/work ASSETS=/path/to/assets
mkdir -p "$WORK" "$ASSETS"
python - <<'PY'
from pathlib import Path
import json, os, subprocess
from huggingface_hub import hf_hub_download, snapshot_download

assets = Path(os.environ["ASSETS"])
index = json.loads(Path("protocols/assets.json").read_text())
for name, spec in index["repositories"].items():
    root = assets / name
    if not root.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", spec["repository"] + ".git", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "restore", "--source", spec["revision"], "--staged", "--worktree", "--", *spec["files"]], check=True)
for name, spec in index["models"].items():
    snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=list(spec["files"]), local_dir=assets / name)
# Needed for section 7 only.
hf_hub_download("liamdugan/raid", "train.csv", repo_type="dataset",
                revision="865cac74188466cb0c3b7574a10204007b57a459", local_dir=assets / "raid")
PY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python code/check_assets.py --nts "$ASSETS/nts" --essays "$ASSETS/essays" \
  --falcon "$ASSETS/falcon" --instruct "$ASSETS/instruct" --q05 "$ASSETS/q05"
```

`check_assets.py` stops at the first missing or changed file. `upstream.py` checks the digest of `train.csv` itself. The main extraction runs the model code archived with Falcon-7B. Read that code first, then allow it with `--allow-verified-falcon-code`. The library version of Falcon can give slightly different scores.

## 3. Primary comparison

```bash
python code/extract.py --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --output "$WORK/traces" --split R_dev R_test H_dev H_test E_all X_ar X_es X_fr X_zh
python code/evaluate.py --nts "$ASSETS/nts" --cache "$WORK/traces" --output "$WORK/primary" \
  --extra E_all X_ar X_es X_fr X_zh
python code/transfer_intervals.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --risk "$WORK/primary/risk.csv" --output "$WORK/transfer_intervals.csv"
python code/attribution.py --nts "$ASSETS/nts" --cache "$WORK/traces" --output "$WORK/effects" --evo
```

`R` is RAID, `H` is English HART, `E_all` is EvoBench and `X_*` are HART news in other languages. Texts are scored one at a time. To use several GPUs, start one process per GPU with the same output and `--workers K --worker j`. `evaluate.py` fits directions and thresholds on development data and never on test data.

Two NTS computations appear in the results. `r0` is the released function, which works in bfloat16. `meanstd` evaluates the same formula in higher precision. The count of 9,599 texts on the forward branch comes from the second.

## 4. Design data

```bash
python code/development.py prepare --nts "$ASSETS/nts" --cache "$WORK/traces" --destination "$WORK/design"
python code/development.py score --design "$WORK/design" --output "$WORK/design_scores.csv"
```

The first command keeps the three design folds and removes 47 development texts that match a test text in release identifier, full text or tokens. It does not remove texts that only share an upstream RAID source (section 7). The fixed configuration is in `protocols/comparison.json`, and `protocols/selection.json` records the size of each design round. All test results are public, so these data cannot serve as a blind test for a new method.

## 5. Secondary analyses

```bash
# Matched precision controls with Falcon-7B and the smaller evaluator
python code/extract.py --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --output "$WORK/falcon_precision" --stable-scale --split R_dev R_test H_dev H_test E_all
python code/evaluate.py --nts "$ASSETS/nts" --cache "$WORK/falcon_precision" --output "$WORK/falcon_precision_results" \
  --core-only --extra E_all
python code/extract.py --nts "$ASSETS/nts" --model "$ASSETS/q05" --proxy q05 --output "$WORK/q05_traces" \
  --stable-scale --split R_dev R_test H_dev H_test E_all
python code/evaluate.py --nts "$ASSETS/nts" --cache "$WORK/q05_traces" --output "$WORK/q05_result" \
  --reference-cache "$WORK/traces" --core-only --extra E_all

# Normalized text, position profiles, family ordering and surface matching
python code/extract.py --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code \
  --normalized --output "$WORK/flat"
python code/evaluate.py --nts "$ASSETS/nts" --cache "$WORK/flat" --output "$WORK/flat_result" \
  --reference-cache "$WORK/traces" --core-only
python code/diagnostics.py --nts "$ASSETS/nts" --model "$ASSETS/falcon" --cache "$WORK/traces" \
  --normalized-cache "$WORK/flat" --output "$WORK/diagnostics" --evo

# Human essays
python code/cohorts.py --nts "$ASSETS/nts" --cohorts "$ASSETS/essays" --model "$ASSETS/falcon" \
  --allow-verified-falcon-code --stable-scale --risk "$WORK/falcon_precision_results/risk.csv" --output "$WORK/negative_falcon.csv"
python code/cohorts.py --nts "$ASSETS/nts" --cohorts "$ASSETS/essays" --model "$ASSETS/q05" --proxy q05 \
  --stable-scale --risk "$WORK/q05_result/risk.csv" --output "$WORK/negative_q05.csv"

# Latency, with exactly one visible GPU
python code/timing.py --nts "$ASSETS/nts" --model "$ASSETS/falcon" --allow-verified-falcon-code --output "$WORK/latency"
```

## 6. The seven zero-shot baselines of the NTS paper

```bash
# Fast-DetectGPT and Binoculars (two GPUs)
python code/dual.py --nts "$ASSETS/nts" --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" --output "$WORK/dual" --evo
python code/dual_audit.py --nts "$ASSETS/nts" --cache "$WORK/traces" --dual "$WORK/dual" --output "$WORK/dual_audit"
# Entropy, LogPPL, Log-Rank, LRR and IRM (one GPU, two passes)
python code/original_controls.py --nts "$ASSETS/nts" --base "$ASSETS/falcon" --instruct "$ASSETS/instruct" \
  --output "$WORK/native_controls"
```

`results/baseline_provenance.csv` is the first ledger. It pairs 400 printed values (336 distinct) with the authors' logs and with our initial measurements, which used higher-precision moments and mid-ranks for some scores and did not include IRM. `results/extended_provenance.csv` keeps those columns and adds two more runs:

| Columns | Content | Agreement with logs | Agreement with print |
| --- | --- | --- | --- |
| `native_*` | Released functions. LRR divides released LogPPL by released log-rank | 323 of 336 | 287 of 336 |
| `replay_*` | The same, except that LRR averages log probabilities in bfloat16 | 336 of 336 | 292 of 336 |

The paper reports the `replay` values. The archived LRR code calls a function that the repository does not define, so both LRR versions are reconstructions. We chose the second after seeing that it matches the logs. Agreement does not identify the code that produced them. IRM is computed from two separate passes instead of two models in memory at once.

### RAID conditions, signed margins and input lengths

After sections 3 and 6, run the following command on the same input files and in their original row order. It needs no additional inference.

~~~bash
python code/profiles.py --nts "$ASSETS/nts" --cache "$WORK/traces" \
  --dual "$WORK/dual" --native "$WORK/native_controls" --output "$WORK/profiles"
~~~

The script pairs the Falcon scores with Fast-DetectGPT, Binoculars and IRM. It checks native token counts against the trace offsets. Each direction and cutoff is fitted once per task on development data, then kept fixed for every subgroup. The signed-margin scale is the population standard deviation of the development margins after label alignment. The average of three test means uses slopes 0.5, 2 and 5. It is a labeled diagnostic.

For each RAID attack both classes share the attack tag, including the lower-case label `none`. Decoding and repetition penalty are machine attributes. Those rows each reuse all 2,000 human texts. Run the command in section 10 to compare all three output tables with the stored aggregates.

### Published comparisons

The [NTS paper](https://aclanthology.org/2026.acl-long.1748/) reports these values under its benchmark protocols. They enter the displays as reported values, separate from local replay. Each file below is in `protocols/`.

| Reference file | NTS table | Use |
| --- | --- | --- |
| timing_reference.csv | 3 | A40 seconds and GB. The RTX 3090 rows use local latency measurements and GiB. |
| supervised_reference.csv | 4, 16, 17 | Supervised pooled metrics from 4 and domain AUROCs from 16 and 17. The last column preserves the RAID F1 printed in 16. |
| margin_reference.csv | 5 | RAID signed confidence. Measured values at the same slopes are in the results directory. |
| published_languages.csv | 11 | Per-language AUROCs. The radar chart computes an unweighted mean over five language values. |
| paraphraser_reference.csv | 12 | Results on the separate TempParaphraser attack. |
| threshold_reference.csv | 13 | Thresholds fitted per generator and domain. The transfer experiment instead fixes one RAID threshold per detector. |
| temperature_reference.csv | 14 | Nine temperature pairs on Gemini Writing. |
| surrogate_reference.csv | 15 | NTS on six scoring models. Paired comparisons use Falcon-7B and Qwen2.5-0.5B. |

Two RAID F1 entries differ between the summary and detailed supervised tables. RADAR is 0.77 in the summary and 0.78 in the detailed table. Ghostbuster is 0.76 and 0.75, respectively. The supervised table uses the summary consistently for pooled values. The published TS-RF domain scores are transcribed from the paper. Supervised results never enter the paired comparisons.

## 7. Shared RAID sources

```bash
python code/upstream.py --nts "$ASSETS/nts" --cache "$WORK/traces" --train "$ASSETS/raid/train.csv" --output "$WORK/upstream"
```

This check followed the primary comparison. A RAID identifier names one transformed text. The corpus file links each text to its source document and shows that the development and test splits share 892 sources (1,034 development and 1,045 test texts). The script removes them, refits the thresholds and leaves the score unchanged. The mean AUROC gain over NTS is then 4.49 points. The check cannot undo design exposure, because 629 design texts came from shared sources.

## 8. Added paired intervals

```bash
python code/extension_intervals.py --nts "$ASSETS/nts" --cache "$WORK/traces" --output "$WORK/paired_extensions.csv"
```

This repeats the ten rows of `results/paired_extensions.csv` from the traces of section 3, without running a model, and prints the largest difference from the stored file. It uses the draws of the analyses that it extends:

| Rows | Difference | Draws |
| --- | --- | --- |
| `reflection_*` | AUROC of NTS in higher precision (`meanstd`) minus the same statistic without reflection (`signed`), averaged over the four tasks or for Level 2 | `paired.bootstrap`, seed 776041 |
| `edited_draft_*` | Share of families that rank the edited machine draft above the edited human draft, MoTaR minus NTS, for all families and by domain | Families, as in `diagnostics.py`, seed 8762, restarted for each domain |
| `Evo_AUROC_*` | AUROC of MoTaR minus NTS, and minus MoTaR without the modal or the tail term. A negative value means that the term hurts | Groups, as in `transfer_intervals.py`, seed 776043 |

Values are percentage points. Each interval holds the 2.5 and 97.5 percentiles of 4,096 paired draws, with the difference taken inside each draw. These rows were computed after all other results, from stored scores. They are descriptive, separate from the primary comparison, and not adjusted for multiplicity. The domain rows concern the change between two scores, not a test against 50%.

The stored file was computed first, directly from the original scores. The script was then run on the complete original Falcon-7B traces of the five splits (26,400 texts), repacked into the shard format of `extract.py`, with no new model run. All ten rows matched the stored file to within 1.2e-14 percentage points. It was also checked against the routines above on synthetic data. `reported.py` confirms that the ten points and sample sizes follow from the other aggregate files, and that the two pooled intervals equal the earlier ones.

## 9. Score histograms of the HART drafts

```bash
python code/histograms.py --nts "$ASSETS/nts" --cache "$WORK/traces" --output "$WORK/histograms"
```

This counts the NTS and MoTaR test scores of the 8,000 HART texts by draft and prints the largest difference from the stored marginal histograms. Figure 5 uses within-family paired ranks. See `family_data` in `code/aggregates.py` and the [figure guide](graphics/README.md) for the difference. The bins are fixed: width 0.01 from -0.30 to 0.70, closed on the left, so a score on an edge opens its bin. A score outside them stops the script, so none can be cut off. Only counts and quartiles are stored. The stored counts were made from the complete original scores after the test evaluation. The script was added later. Run on all 16,000 original scores, it gives the same counts. `code/tests/test_displays.py` checks that the stored counts are consistent with the stored AUROC of Level 2 and of the six draft pairs for both scores.

`protocols/published_languages.csv` holds the 60 AUROC values that Ma et al. (2026) print in their Table 11, for four detectors, three levels and five languages. The 45 values of Fast-DetectGPT, Binoculars and IRM enter the language table of our appendix as reported results. The 15 NTS values serve as a check. All 15 of our reruns lie within half a printed unit of them. One differs in the displayed digits: English Level 1 is 0.7265 in our run, which our table shows as 0.727 and the NTS paper prints as 0.726. Table 29 separates the NTS and MoTaR replays from the three published baselines. Figure 10 compares five locally measured single-model scores at their English thresholds. The AUROC differences in this figure use only those five scores.

## 10. Compare a replay with the stored results

```bash
python code/replay_check.py --primary "$WORK/primary" --effects "$WORK/effects" --diagnostics "$WORK/diagnostics" \
  --dual "$WORK/dual_audit" --profiles "$WORK/profiles" --transfer-intervals "$WORK/transfer_intervals.csv"
```

The comparison assumes the hardware and versions above. `upstream.py` and `extension_intervals.py` compare their own output with the stored files.
