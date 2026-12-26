"""Replay the development-only score, including three-way cross-fitted F1.
Use prepare once to isolate the data. score opens no benchmark files outside that copy.
"""

from pathlib import Path
import argparse
import time
import json
import numpy as np
import pandas as pd
from benchmark import partition, rows, SPLITS, TASKS, target
from motar import FIELDS, score_many
from extract import BLOCK, KEYS, NAMES, part_path
from evaluate import validate_shard
from thresholds import fit, metrics


def prepare(nts, cache, destination):
    # Only identity features are needed from test. Score inputs are read for development only.
    ids = {}
    for part in SPLITS:
        tokens = []
        n = []
        count = len(rows(nts, part))
        for a in range(0, count, BLOCK):
            with np.load(part_path(cache, part, a), allow_pickle=False) as q:
                meta = json.loads(str(q["metadata"]))
                assert (
                    meta["split"] == part and meta["proxy"] == "falcon" and not meta["normalized"]
                )
                tokens.append(q["ids"])
                n.extend(np.diff(q["offset"]))
        assert len(n) == count
        ids[part] = np.concatenate(tokens), np.r_[0, np.cumsum(n)]
    index = partition(nts, ids)
    destination.mkdir(parents=True, exist_ok=False)
    for c in "RH":
        key = c + "_dev"
        x = index[key]
        use = x.base_fold.isin([0, 1, 2]).values
        assert not x.base_excluded.values[use].any()
        assert use.sum() == {"R": 2393, "H": 4696}[c]
        design = []
        ctl = []
        lens = []
        for a in range(0, len(x), BLOCK):
            b = min(len(x), a + BLOCK)
            _, off, t, ref, _, _ = validate_shard(part_path(cache, key, a), a, b)
            sizes = np.diff(off) - 1
            mask = use[a:b]
            design.append(t[np.repeat(mask, sizes)][:, [KEYS.index(k) for k in FIELDS]])
            ctl.append(ref[mask])
            lens.extend(sizes[mask])
        meta = rows(nts, key)
        labels = {t: target(t, meta)[use] for t in TASKS if t[0] == c}
        base = np.concatenate(ctl)
        np.savez(
            destination / (c + ".npz"),
            domain=x.domain.values[use].astype(str),
            fold=x.base_fold.values[use],
            off=np.r_[0, np.cumsum(lens)],
            r0=base[:, NAMES.index("r0")],
            eq7=base[:, NAMES.index("eq7")],
            features=np.concatenate(design),
            **labels,
        )


def score(cache, method=score_many):
    reports = []
    for c in "RH":
        a = dict(np.load(cache / (c + ".npz"), allow_pickle=False))
        block = np.ascontiguousarray(a["features"].T)
        block.setflags(write=False)
        features = {k: block[j] for j, k in enumerate(FIELDS)}
        tic = time.perf_counter()
        result = method(features, a["off"])
        elapsed = time.perf_counter() - tic
        print(c, len(result), "documents, %.3f s scoring" % elapsed)
        fold = a["fold"]
        if not np.isfinite(result).all() or result.shape != fold.shape:
            raise ValueError("invalid detector")
        for t in TASKS:
            if t[0] != c:
                continue
            y = a[t]
            good = y >= 0
            for label, values in [("candidate", result), ("r0", a["r0"]), ("eq7", a["eq7"])]:
                decision = np.zeros(len(y), bool)
                for k in (0, 1, 2):
                    tr = fold != k
                    sign, cut = fit(y[tr], values[tr])
                    decision[~tr] = (values[~tr] - cut) * sign >= 0
                # One global orientation, fixed to larger-is-more-machine for the three registered scores.
                for domain in ["ALL"] + sorted(set(a["domain"])):
                    use = good if domain == "ALL" else good & (a["domain"] == domain)
                    auc = metrics(y[use], values[use], (1, 0.0))["auc"]
                    f1 = metrics(y[use], decision[use].astype(float), (1, 0.5))["f1"]
                    reports.append(
                        dict(task=t, domain=domain, method=label, n=use.sum(), auc=auc, f1=f1)
                    )
    return pd.DataFrame(reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="mode", required=True)
    z = s.add_parser("prepare")
    for a in ["nts", "cache", "destination"]:
        z.add_argument("--" + a, required=True, type=Path)
    z = s.add_parser("score")
    for a in ["design", "output"]:
        z.add_argument("--" + a, required=True, type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.nts, args.cache, args.destination)
    else:
        t = score(args.design)
        print(t[t.domain == "ALL"].groupby("method")[["auc", "f1"]].mean().round(6))
        t.to_csv(args.output, index=False, mode="x")
