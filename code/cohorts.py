"""Aggregate false-positive audit on the two unmodified public human essay sets."""

import argparse
from pathlib import Path
import json
import sys
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from operating import wilson
from detectors import encode, score_one


def entries(root):
    parent = Path(root) / "Data_and_Results" / "Human_Data"
    for folder, label, n in [
        ("TOEFL_real_91", "TOEFL", 91),
        ("HewlettStudentEssay_real_88", "Hewlett", 88),
    ]:
        documents = [
            x["document"] for x in json.loads((parent / folder / "data.json").read_text())
        ]
        if len(documents) != n:
            raise ValueError(folder)
        yield label, documents


def aggregate(z, label, cuts):
    rows = []
    for r in cuts.itertuples():
        if r.method not in z:
            continue
        n = len(z)
        fp = int(((z[r.method] - r.cut) * r.sign >= 0).sum())
        low, high = wilson(fp, n)
        rows.append(
            dict(
                task=r.task,
                method=r.method,
                policy=r.operation,
                cohort=label,
                fp=fp,
                n=n,
                fpr=fp / n,
                low=low,
                high=high,
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nts", "cohorts", "model", "risk", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--proxy", choices=["falcon", "q05"], default="falcon")
    p.add_argument("--allow-verified-falcon-code", action="store_true")
    p.add_argument("--cpd", action="store_true")
    a = p.parse_args()
    if a.proxy == "falcon" and not a.allow_verified_falcon_code:
        raise ValueError("verify the local Falcon files first")
    if not a.model.is_dir():
        raise FileNotFoundError(a.model)
    sys.path.append(str(a.nts.resolve()))
    rules = pd.read_csv(a.risk, float_precision="round_trip")
    context = json.loads((a.risk.parent / "conditions.json").read_text())
    if context["proxy"] != a.proxy or context["normalized"] or context["cpd"] != a.cpd:
        raise ValueError("calibration and detector options differ")
    cfg = rules[(rules.part == "dev") & (rules.task.isin(["R2", "H1"]))]
    if not len(cfg) or cfg.duplicated(["method", "task", "operation"]).any():
        raise ValueError("incomplete or repeated calibration")
    names = {"r0", "meanstd", "eq7", "crc"}
    if a.cpd:
        names.add("cpd")
    required = {(m, t, o) for m in names for t in ["R2", "H1"] for o in ["F1", "DEV05"]}
    if set(zip(cfg.method, cfg.task, cfg.operation)) != required:
        raise ValueError("incomplete threshold coverage")
    tok = AutoTokenizer.from_pretrained(
        str(a.model), local_files_only=True, trust_remote_code=False
    )
    m, info = AutoModelForCausalLM.from_pretrained(
        str(a.model),
        local_files_only=True,
        trust_remote_code=a.proxy == "falcon",
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(info)
    m = m.requires_grad_(False).eval().cuda()
    report = []
    for label, texts in entries(a.cohorts):
        z = pd.DataFrame([score_one(m, encode(tok, x), cpd=a.cpd) for x in texts])
        report.extend(aggregate(z, label, cfg))
        first = ~pd.Series(texts).duplicated().values
        if not first.all():
            report.extend(aggregate(z.loc[first], label + "-distinct", cfg))
    pd.DataFrame(report).to_csv(a.output, mode="x", index=False)


if __name__ == "__main__":
    main()
