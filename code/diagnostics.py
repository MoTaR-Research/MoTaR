"""Recreate the position, editing-pair, and surface-form analyses from a private trace cache."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from benchmark import SPLITS, rows, target, TASKS, partition, clean
from evaluate import combine, part_path, validate_shard
from extract import BLOCK, KEYS
from balance import pairs
from surface import model, form_features, flatten
from thresholds import fit, metrics


def versions(records):
    result = []
    for d in records:
        source = d["content_source"] == "human"
        changes = len(d["process_records"])
        codes = {(True, 0): "H", (True, 1): "H-edit", (False, 1): "G", (False, 2): "G-edit"}
        result.append(codes[source, changes])
    return np.asarray(result)


def compare_versions(records, scores):
    v = versions(records)
    df = pd.DataFrame(
        dict(
            family=[r["id"].split("/")[-1] for r in records],
            kind=v,
            i=np.arange(len(v)),
            domain=[r["domain"] for r in records],
        )
    )
    assert (pd.crosstab(df.family, v) == 1).values.all()
    pos = df.pivot(index="family", columns="kind", values="i")
    domains = df.groupby("family").domain.first()
    ordering = [
        ("H", "G"),
        ("H-edit", "G"),
        ("H", "G-edit"),
        ("H-edit", "G-edit"),
        ("H", "H-edit"),
        ("G-edit", "G"),
    ]
    out = []
    for tag in ["ALL"] + sorted(set(domains)):
        q = pos if tag == "ALL" else pos.loc[domains == tag]
        for lo, hi in ordering:
            u = q[lo].values
            w = q[hi].values
            delta = scores.iloc[w].to_numpy() - scores.iloc[u].to_numpy()
            concord = (delta > 0) + 0.5 * (delta == 0)
            for j, key in enumerate(scores):
                r = dict(
                    domain=tag,
                    lower=lo,
                    higher=hi,
                    method=key,
                    n=len(q),
                    ties=(delta[:, j] == 0).sum(),
                    concordance=concord[:, j].mean(),
                    margin=delta[:, j].mean(),
                )
                z = scores[key].to_numpy()
                r["pooled"] = metrics(
                    np.r_[np.zeros(len(q)), np.ones(len(q))], np.r_[z[u], z[w]], (1, 0.0)
                )["auc"]
                if tag == "ALL":
                    diff = 100 * (concord[:, j] - concord[:, scores.columns.get_loc("r0")])
                    rng = np.random.default_rng(8762)
                    draws = [
                        diff[rng.integers(0, len(q), size=(64, len(q)))].mean(1)
                        for _ in range(64)
                    ]
                    r["gain_concordance_pp"] = diff.mean()
                    r["low_pp"], r["high_pp"] = np.quantile(np.concatenate(draws), [0.025, 0.975])
                out.append(r)
    return pd.DataFrame(out)


def position_profiles(cache, split, records):
    """Mean by document, then class. Columns with no tokens within a row are excluded for that bin."""
    chunks = []
    for a in range(0, len(records), BLOCK):
        _, off, x, _, _, _ = validate_shard(
            part_path(cache, split, a), a, min(a + BLOCK, len(records))
        )
        off = off - np.arange(len(off))
        n = np.diff(off)

        def col(name):
            return x[:, KEYS.index(name)].astype(float)

        q = np.clip(col("top1") * col("max_tie"), 0, 1)
        h = (col("rank_min") == 1) - q
        b = -col("mu") / np.maximum(1 - q, 1.0e-5) / (1 + np.maximum(0, col("entropy")))
        t = (np.arange(len(b)) - np.repeat(off[:-1], n) + 0.5) / np.repeat(n, n)
        idx = (10 * t).astype(int)
        portion = []
        for r in range(10):
            mask = idx == r
            count = np.add.reduceat(mask.astype(int), off[:-1])
            value = np.add.reduceat(mask * b * h, off[:-1])
            portion.append(np.divide(value, count, out=np.full(len(n), np.nan), where=count > 0))
        chunks.append(np.stack(portion, axis=1))
    view = np.concatenate(chunks)
    if split == "E_all":
        kind = "Evo"
        label = np.array([r["label"] for r in records])
    else:
        kind = "H2"
        label = target(kind, records)
    out = []
    for flag in [0, 1]:
        for j in range(10):
            u = view[label == flag, j]
            out.append(
                dict(
                    task=kind,
                    domain="ALL",
                    label=flag,
                    decile=j + 1,
                    n=np.isfinite(u).sum(),
                    head=np.nanmean(u),
                )
            )
    return pd.DataFrame(out)


def form_matrix(tk, encoded):
    ids, off = encoded
    return np.stack(
        [
            form_features(
                tk.decode(
                    ids[a:b].tolist(),
                    clean_up_tokenization_spaces=False,
                    skip_special_tokens=False,
                )
            )
            for a, b in zip(off, off[1:])
        ]
    )


def controls(root, proxy, data, meta, tok, pred, folded=False):
    matrix = {s: form_matrix(proxy, enc) for s, enc in tok.items()}
    stats = []
    paired = []
    for c in "RH":
        dev, test = c + "_dev", c + "_test"
        a, b = data[dev], data[test]
        md = meta[dev]
        mt = meta[test]
        newtext = [clean(flatten(e["generation"])) for e in b]
        keys = set(newtext)
        prefix = {
            tuple(proxy(flatten(e["generation"]), truncation=True, max_length=512)["input_ids"])
            for e in b
        }
        shared = np.array(
            [
                clean(flatten(e["generation"])) in keys
                or tuple(
                    proxy(flatten(e["generation"]), truncation=True, max_length=512)["input_ids"]
                )
                in prefix
                for e in a
            ]
        )
        rejected = md.base_excluded.values | shared
        use = ~md.base.isin(set(md.base[rejected])).values
        for t in TASKS:
            if t[0] != c:
                continue
            yd = target(t, a)
            yt = target(t, b)
            valid = use & (yd >= 0)
            classifier = model().fit(matrix[dev][valid], yd[valid])
            if classifier[-1].n_iter_[0] >= 2000:
                raise RuntimeError("probe convergence")
            choice = fit(yd[valid], classifier.decision_function(matrix[dev][valid]))
            surface = classifier.decision_function(matrix[test])
            row = metrics(yt, surface, choice)
            stats.append(
                dict(
                    task=t,
                    view="flat" if folded else "raw",
                    domain="ALL",
                    calibration_n=valid.sum(),
                    threshold=choice[1],
                    **row,
                )
            )
            tool = dict(surface=surface, **{k: pred[test][k].values for k in pred[test]})
            for width in [None, 0.25, 0.5, 1.0]:
                for leng in [None, 0.2]:
                    for purge in ("none", "base", "strict"):
                        keep = None if purge == "none" else ~mt[purge + "_excluded"].values
                        tab = pairs(
                            yt,
                            mt.domain.values,
                            surface,
                            np.diff(tok[test][1]) - 1,
                            tool,
                            width,
                            leng,
                            keep=keep,
                        )
                        for r in tab:
                            paired.append(
                                dict(
                                    task=t,
                                    view="flat" if folded else "raw",
                                    purge=purge,
                                    width=width or -1,
                                    log_length=leng or -1,
                                    **r,
                                )
                            )
    return pd.DataFrame(stats), pd.DataFrame(paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("nts", "cache", "model", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--normalized-cache", type=Path)
    p.add_argument("--evo", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    data = {s: rows(a.nts, s) for s in SPLITS}
    pred = {}
    encoding = {}
    modes = set()
    for s in SPLITS:
        z, _, encoding[s], opts = combine(a.cache, s, len(data[s]), False)
        modes.add(opts[:2])
        pred[s] = z[["crc", "r0", "meanstd", "eq7"]]
    assert modes == {("falcon", False)}
    meta = partition(a.nts, encoding)
    compare_versions(data["H_test"], pred["H_test"]).to_csv(
        a.output / "paired_hart.csv", index=False
    )
    pr = [position_profiles(a.cache, "H_test", data["H_test"])]
    if a.evo:
        pr.append(position_profiles(a.cache, "E_all", rows(a.nts, "E_all")))
    pd.concat(pr).to_csv(a.output / "position.csv", index=False)
    proxy = AutoTokenizer.from_pretrained(
        str(a.model), local_files_only=True, trust_remote_code=False
    )
    for view in ["raw", "flat"] if a.normalized_cache else ["raw"]:
        if view == "flat":
            for s in SPLITS:
                z, _, encoding[s], opts = combine(a.normalized_cache, s, len(data[s]), False)
                assert opts[:2] == ("falcon", True)
                pred[s] = z[["crc", "r0", "meanstd", "eq7"]]
        u, v = controls(a.cache, proxy, data, meta, encoding, pred, view == "flat")
        u.to_csv(a.output / ("capped_test_" + view + ".csv"), index=False)
        v.to_csv(a.output / ("conditioned_" + view + ".csv"), index=False)
        print(view, len(v), flush=True)


if __name__ == "__main__":
    main()
