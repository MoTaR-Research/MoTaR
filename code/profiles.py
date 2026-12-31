"""Aggregate the five fixed scores by RAID condition and by signed margin.

Given the primary and two-model traces, no model runs and no test-set
calibration are required. The label-aligned margin uses Ma et al. (2026),
Eqs. 9-11. This is a descriptive statistic on labeled test sets.
"""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from thresholds import fit, metrics

DETECTORS = ("crc", "r0", "binoculars", "fast", "irm")
SLOPES = (0.5, 2., 5.)
CONDS = ("attack", "decoding", "repetition_penalty")


def selected(y, scores):
    y, s = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("expected paired labels and scores")
    if not np.isfinite(s).all() or not (0 in y and 1 in y):
        raise ValueError("need finite scores in both classes")
    used = y >= 0
    return y[used].astype(np.int64), s[used]


def margin_profile(y_dev, dev, y_test, test):
    yd, sd = selected(y_dev, dev)
    yt, st = selected(y_test, test)
    sign, cut = fit(yd, sd)
    ed = (2 * yd - 1) * sign * (sd - cut)
    scale = np.std(ed, ddof=0)
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("invalid development margin scale")
    z = (2 * yt - 1) * sign * (st - cut) / scale
    # tanh is 2 * expit - 1, with no exponential overflow.
    mean = np.tanh(np.outer(z, SLOPES) / 2).mean(axis=0)
    return dict(n_dev=len(yd), sign=sign, cut=cut, sigma=scale,
                k05=mean[0], k2=mean[1], k5=mean[2], average=mean.mean(),
                **metrics(yt, st, (sign, cut)))


def slices(notes, y):
    """No human document has a decoder. Use the same human pool for every decoder stratum."""
    y = np.asarray(y)
    if y.shape != (len(notes),) or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("RAID samples must be fully labeled")
    if any(not isinstance(t, str) for t in notes):
        raise ValueError("missing RAID condition")
    for key in CONDS:
        items = [re.findall(r"(?:^|,)\s*" + key + r"\(([^()]+)\)", t) for t in notes]
        if any(len(u) != 1 for u in items):
            raise ValueError("malformed condition " + key)
        tags = np.array([u[0] for u in items])
        if key == "attack" and "None" in tags:
            raise ValueError("missing perturbation, expected lower-case none for clean examples")
        if key != "attack" and not np.array_equal(tags == "None", y == 0):
            raise ValueError("unexpected decoding tag on human record")
        for label in sorted(set(tags) - {"None"}):
            mask = (tags == label) if key == "attack" else ((tags == label) | (y == 0))
            if len(np.unique(y[mask])) != 2:
                raise ValueError("a subgroup lacks a class")
            yield key, label, mask


def summarize(pred, labels, notes):
    groups, margins = [], []
    masks = list(slices(notes, labels["R_test"]["R2"]))
    for task in ("R2", "H3", "H2", "H1"):
        dev, test = (task[0] + "_" + p for p in ("dev", "test"))
        yd, yt = (np.asarray(labels[k][task]) for k in (dev, test))
        for method in DETECTORS:
            sd, st = (np.asarray(pred[k][method], dtype=float) for k in (dev, test))
            row = margin_profile(yd, sd, yt, st)
            margins.append(dict(method=method, task=task, **row))
            if task == "R2":
                for key, name, mask in masks:
                    result = metrics(yt[mask], st[mask], (row["sign"], row["cut"]))
                    groups.append(dict(method=method, factor=key, group=name, **result))
    return {"raid_conditions": pd.DataFrame(groups), "signed_margins": pd.DataFrame(margins)}


def lengths(records, split):
    """Test lengths before tokenization. Chinese uses characters other than whitespace."""
    if not records or any(not isinstance(t.get("generation"), str) or not t.get("domain") for t in records):
        raise ValueError("missing text or domain")
    rows = []
    for domain in sorted({r["domain"] for r in records}):
        strings = [r["generation"] for r in records if r["domain"] == domain]
        zh = split == "X_zh"
        size = [len("".join(t.split())) if zh else len(t.split()) for t in strings]
        if not size or min(size) < 1:
            raise ValueError("missing text")
        rows.append(dict(split=split, domain=domain, n=len(size),
                         units="chars" if zh else "words", total=sum(size),
                         median=float(np.median(size))))
    return rows


def main():
    p = argparse.ArgumentParser()
    for key in ["nts", "cache", "dual", "native", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    opts = p.parse_args()
    from evaluate import combine
    from benchmark import SPLITS, TASKS, rows, target
    pred, labels, extent = {}, {}, []
    for part in SPLITS:
        sample = rows(opts.nts, part)
        labels[part] = {t: target(t, sample) for t in TASKS if t[0] == part[0]}
        base, _, ids, settings = combine(opts.cache, part, len(sample), False)
        if settings[:2] != ("falcon", False):
            raise ValueError("expected unmodified Falcon inputs")
        a, b = [np.load(opts.native / f"{j}_{part}.npy", allow_pickle=False) for j in (0, 1)]
        if a.shape != (len(sample), 5) or b.shape != (len(sample), 2):
            raise ValueError("bad native control matrix")
        for x in (a, b):
            if not np.isfinite(x).all():
                raise ValueError("nonfinite native control")
            np.testing.assert_array_equal(x[:, 1], np.diff(ids[1]) - 1)
        both = pd.read_csv(opts.dual / (part + ".csv"), float_precision="round_trip")
        if list(both) != ["fast", "binoculars"] or len(both) != len(sample):
            raise ValueError("unexpected dual controls")
        pred[part] = {k: base[k].to_numpy() for k in ("crc", "r0")}
        pred[part].update({k: both[k].to_numpy() for k in ("fast", "binoculars")})
        pred[part]["irm"] = b[:, 0] - a[:, 0]
        extent.extend(lengths(sample, part))
    for part in ["X_ar", "X_es", "X_fr", "X_zh", "E_all"]:
        extent.extend(lengths(rows(opts.nts, part), part))
    out = summarize(pred, labels, [r["note"] for r in rows(opts.nts, "R_test")])
    out["input_lengths"] = pd.DataFrame(extent)
    opts.output.mkdir(parents=True, exist_ok=False)
    for name, frame in out.items():
        frame.to_csv(opts.output / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
