"""Paired transfer intervals. Frozen English thresholds and the same groups for both methods."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import rows, target, component_ids, clean, TASKS
from evaluate import combine
from grouped import bootstrap_groups, prep, curves
from thresholds import metrics


def compare(data, cache, thresholds, split, seed):
    ds = rows(data, split)
    score, _, (ids, offset), ctx = combine(cache, split, len(ds), False)
    if ctx[:2] != ("falcon", False):
        raise ValueError("requires original Falcon extraction")
    evo = split == "E_all"
    source = [clean(r["original"]) for r in ds] if evo else [r["id"].split("/")[-1] for r in ds]
    text = [clean(r["generation"]) for r in ds]
    keys = [tuple(ids[a:b].tolist()) for a, b in zip(offset, offset[1:])]
    group = component_ids([source, text, keys])
    domain = np.array([r["domain"] for r in ds])
    jobs = ["R2"] if evo else TASKS[1:]
    expr = []
    point = []
    for task in jobs:
        y = np.array([r["label"] for r in ds]) if evo else target(task, ds)
        for method in ["crc", "r0"]:
            r = thresholds.loc[method, task]
            rule = int(r.sign), float(r.cut)
            z = score[method].values
            expr.append(prep(y, z, rule))
            m = metrics(y, z, rule)
            point.append([m["auc"], m["f1"]])
    center = np.reshape(point, (len(jobs), 2, 2))
    draws = []
    rng = np.random.default_rng(seed)
    for part in range(64):
        wt = bootstrap_groups(group, domain, 64, rng)
        values = np.stack([curves(wt, q) for q in expr], axis=1)
        draws.append(values.reshape(64, len(jobs), 2, 2))
    d = np.concatenate(draws)
    return jobs, center[:, 0] - center[:, 1], d[:, :, 0, :] - d[:, :, 1, :], len(set(group))


def summary(tag, tasks, point, dist, clusters):
    lines = []
    for k, name in enumerate(tasks):
        for j, var in enumerate(["auc", "f1"]):
            lo, hi = np.quantile(dist[:, k, j] * 100, [0.025, 0.975])
            lines.append(
                dict(
                    split=tag,
                    task=name,
                    metric=var,
                    groups=clusters,
                    delta_pp=100 * point[k, j],
                    low=lo,
                    high=hi,
                    draws=len(dist),
                )
            )
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["nts", "cache", "risk", "output"]:
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    rules = pd.read_csv(a.risk, float_precision="round_trip")
    cuts = rules[(rules.operation == "F1") & (rules.part == "dev")].set_index(["method", "task"])
    evidence = []
    ps = []
    bs = []
    total = 0
    for j, view in enumerate(["E_all", "X_ar", "X_es", "X_fr", "X_zh"]):
        seed = 776043 if j == 0 else 776110 + j
        tasks, point, delta, n = compare(a.nts, a.cache, cuts, view, seed)
        evidence.extend(summary(view, tasks, point, delta, n))
        if j:
            ps.append(point)
            bs.append(delta)
            total += n
        print(view, n, flush=True)
    p0 = np.mean(ps, axis=(0, 1), keepdims=False)[None, :]
    d0 = np.mean(bs, axis=(0, 2))[:, None, :]
    evidence.extend(summary("news_nonEnglish", ["macro"], p0, d0, total))
    out = pd.DataFrame(evidence)
    print(out.tail(2))
    out.to_csv(a.output, mode="x", index=False)


if __name__ == "__main__":
    main()
