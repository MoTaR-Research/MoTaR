"""Reductions on aligned scores and token traces. No device or input paths are required to draw the paper.
The live project stores traces privately. Figure 2 has a separate data file for one development example.
"""

import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from motar import FIELDS, score_many, rank_residual, DELTA
from thresholds import fit, metrics
from operating import low_false_positive

CONDS = ("attack", "decoding", "repetition_penalty")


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


# Aggregate paired changes. All four drafts of a family use the same
# HART Level 2 development direction throughout.


def family_data(ds, scores, signs):
    code = {(True, 0): "H", (True, 1): "H-edit", (False, 1): "G", (False, 2): "G-edit"}
    a = pd.DataFrame(
        [
            dict(
                family=r["id"].split("/")[-1],
                kind=code[r["content_source"] == "human", len(r["process_records"])],
                domain=r["domain"],
                pos=i,
            )
            for i, r in enumerate(ds)
        ]
    )
    assert a.groupby("family").domain.nunique().eq(1).all()
    index = a.pivot(index="family", columns="kind", values="pos")
    assert index.shape == (2000, 4) and not index.isna().any().any()
    domain = a.groupby("family").domain.first()
    rates = []
    binrows = []
    transitions = []
    pairs = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
    edges = np.arange(-100, 101, 5)
    for k, score in scores.items():
        x = signs[k] * np.asarray(score)
        r = 100 * (rankdata(x, method="average") - 0.5) / len(x)
        for tag, group in [("ALL", index)] + [
            (z, index[domain == z]) for z in sorted(domain.unique())
        ]:
            n = len(group)
            order = []
            for lo, hi in pairs:
                u = group[lo].values
                v = group[hi].values
                gap = r[v] - r[u]
                np.testing.assert_array_equal(np.sign(gap), np.sign(x[v] - x[u]))
                concordance = ((gap > 0) + 0.5 * (gap == 0)).mean()
                order.append(np.sign(gap))
                rates.append(
                    dict(
                        method=k,
                        domain=tag,
                        lower=lo,
                        higher=hi,
                        n=n,
                        wins=int((gap > 0).sum()),
                        ties=int((gap == 0).sum()),
                        concordance=concordance,
                        median=np.median(gap),
                    )
                )
                if tag == "ALL":
                    counts, _ = np.histogram(gap, edges)
                    assert counts.sum() == n
                    binrows.extend(
                        dict(method=k, lower=lo, higher=hi, left=L, right=U, count=count)
                        for L, U, count in zip(edges[:-1], edges[1:], counts)
                    )
            for aa in (-1, 0, 1):
                for bb in (-1, 0, 1):
                    transitions.append(
                        dict(
                            method=k,
                            domain=tag,
                            original=aa,
                            edited=bb,
                            count=int(((order[0] == aa) & (order[-1] == bb)).sum()),
                        )
                    )
    return dict(
        family_pairs=pd.DataFrame(rates),
        pair_margin_hist=pd.DataFrame(binrows),
        edit_transitions=pd.DataFrame(transitions),
    )


def grouped_scores(dat, labels, rules, lens, notes):
    ln = []
    ra = []
    for task in ("R2", "H3", "H2", "H1"):
        tr = task[0] + "_test"
        y = labels[tr][task]
        n = lens[tr]
        assert n.min() >= 1 and n.max() == 511
        for k, x in dat[tr].items():
            for l, h in [(1, 127), (128, 255), (256, 510), (511, 511)]:
                u = (n >= l) & (n <= h) & (y >= 0)
                ln.append(
                    dict(task=task, method=k, low=l, high=h, **metrics(y[u], x[u], rules[task, k]))
                )
    for kind, name, u in slices(notes, labels["R_test"]["R2"]):
        for k, x in dat["R_test"].items():
            ra.append(
                dict(
                    method=k,
                    factor=kind,
                    group=name,
                    **metrics(labels["R_test"]["R2"][u], x[u], rules["R2", k]),
                )
            )
    return dict(length_comparison=pd.DataFrame(ln), condition_comparison=pd.DataFrame(ra))


# Per-token reductions. Retain aggregates only.
def one_shard(off, features, caps=()):
    n = np.diff(off)
    k = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(k)) - off[k] + 0.5) / n[k]

    def avg(q):
        return np.add.reduceat(q, off[:-1]) / n

    def col(key):
        return features[key].astype(float)

    q = np.minimum(1, col("top1") * col("max_tie"))
    h = (col("rank_min") == 1).astype(float) - q
    H = np.maximum(0, col("entropy"))
    b = -col("mu") / np.maximum(1 - q, 1e-5) / (1 + H)
    modal = b * h
    w = 3 * t * t
    phi = rank_residual(col("upper_mass"), col("point_mass"))
    tail_energy = H**2
    denom = avg(tail_energy)
    assert np.all(denom > 0)
    weighted_phi = tail_energy * phi / denom[k]
    detail = score_many(features, off, details=True)
    np.testing.assert_allclose(avg(weighted_phi), detail["support"], rtol=0, atol=1.0e-10)
    U = np.minimum(col("upper_mass"), 1)
    right = np.minimum(U + col("point_mass"), 1)
    mid = (U + right) * 0.5
    point = 9 ** (-1.0 / 8.0)
    # The forward response is conditional on a fixed prefix. Exclude collapsed
    # support and the numerical guard region from the theoretical sign count.
    valid = ((1 - q) >= 1e-5) & (col("mu") < 0)
    neg = (1 - 1.5 * t * t / (1 + H) < 0) & valid
    decile = np.minimum(9, (10 * t).astype(int))
    idx = 10 * k + decile

    def bins(x):
        return np.bincount(idx, weights=x, minlength=len(n) * 10).reshape(-1, 10)

    count = bins(np.ones_like(t))
    det = {
        "n": count,
        "bh": bins(modal) / n[:, None],
        "penalty": bins(w * modal) / n[:, None],
        "tail": bins(weighted_phi) / n[:, None],
        "raw": bins(col("z") - col("mu")) / n[:, None],
        "valid": bins(valid),
        "flip": bins(neg),
        "neg": bins(phi < 0),
        "cross": bins((U < point) & (right > point)),
        "changed": bins((mid > point) != (phi < 0)),
    }
    scores = dict(
        crc=detail["score"],
        penalty=avg(w * modal),
        support=detail["support"],
        soft=detail["mixture"],
        temp07=avg(col("logp") - col("lowlogp")),
        fastsame=avg(col("z") - col("mu")) * np.sqrt(n / avg(col("var"))),
    )
    for m in caps:
        mask = (np.arange(len(k)) - off[k]) < m
        nn = np.minimum(n, m)
        oo = np.r_[0, np.cumsum(nn)]

        def reduced(name):
            return np.add.reduceat(col(name)[mask], oo[:-1]) / nn

        scores["cap%d_crc" % m] = score_many({name: features[name][mask] for name in FIELDS}, oo)
        scores["cap%d_fastsame" % m] = (reduced("z") - reduced("mu")) * np.sqrt(nn / reduced("var"))
        scores["cap%d_temp07" % m] = reduced("logp") - reduced("lowlogp")
        scores["cap%d_meanstd" % m] = (
            abs(reduced("lowlogp") - reduced("hilogp")) - reduced("edelta")
        ) / (DELTA * np.add.reduceat(np.sqrt(col("var")[mask]), oo[:-1]) / nn)
    return scores, det


def group_diagnostics(split, labels, dec):
    assert len(labels) == len(dec["n"])
    people = np.asarray(labels)
    result = []
    for group in sorted(set(people)):
        keep = people == group
        for j in range(10):
            row = dict(split=split, category=group, decile=j + 1, n=int(keep.sum()))
            for key, a in dec.items():
                if key in ("n", "valid", "flip", "neg", "cross", "changed"):
                    row["total" if key == "n" else key] = int(a[keep, j].sum())
                else:
                    row[key] = a[keep, j].mean()
            result.append(row)
    return result


def aggregate_caps(task, score, y, n, masters):
    records = []
    sel = (n >= 256) & (y >= 0)
    for m in (64, 128, 256):
        for k in ["crc", "fastsame", "temp07", "meanstd"]:
            s = score[f"cap{m}_{k}"][sel]
            sign = masters[task, k][0]
            val = metrics(y[sel], s, (sign, 0.0))
            records.append(
                dict(
                    task=task,
                    positions=m,
                    method=k,
                    n=val["n"],
                    positive=val["positive"],
                    direction=sign,
                    auc=val["auc"],
                )
            )
    return records


def panel(data, labels):
    out = []
    for task in ["R2", "H3", "H2", "H1"]:
        d, t = [task[0] + "_" + k for k in ("dev", "test")]
        yd, yt = labels[d][task], labels[t][task]
        for k in [
            "entropy_native",
            "logp_native",
            "rank_native",
            "lrr_bf16",
            "irm",
            "fast",
            "binoculars",
            "temp07",
            "fastsame",
            "r0",
            "eq7",
            "crc",
        ]:
            sd, st = data[d][k], data[t][k]
            rule = fit(yd, sd)
            for pol, conf in [("F1", rule), ("DEV05", low_false_positive(yd, sd, rule[0]))]:
                row = {"task": task, "method": k, "policy": pol, "sign": conf[0], "cut": conf[1]}
                for split, y, s in [("dev", yd, sd), ("test", yt, st)]:
                    m = metrics(y, s, conf)
                    row.update(
                        {
                            split + "_" + name: m[name]
                            for name in ["n", "positive", "tp", "fp", "auc", "f1"]
                        }
                    )
                    if split == "dev" and pol == "DEV05":
                        assert m["fp"] * 20 <= m["n"] - m["positive"]
                out.append(row)
    return pd.DataFrame(out)


# At fixed x percent allowance on the empirical ROC, select the last
# complete score block that fits. No selected score cutoff is returned.
def counts_at_budget(y, x, sign):
    mask = y >= 0
    z = x[mask] * sign
    a = y[mask].astype(int)
    assert set(a) == {0, 1}
    npos, nneg = int(a.sum()), int((1 - a).sum())
    u, idx = np.unique(z, return_inverse=True)
    dtp = np.bincount(idx, weights=a)[::-1].astype(int)
    dfp = np.bincount(idx, weights=1 - a)[::-1].astype(int)
    tp = np.r_[0, np.cumsum(dtp)]
    fp = np.r_[0, np.cumsum(dfp)]
    # Aggregate fractions 0, 0.25%, ..., 7%.
    budgets = np.arange(29)
    limits = budgets * nneg // 400
    j = np.searchsorted(fp, limits, side="right") - 1
    assert np.all(fp[j] <= limits) and np.all(fp[j + 1] > limits)
    return [
        (b * 0.25, int(l), int(tp[i]), int(fp[i]), npos, nneg)
        for b, l, i in zip(budgets, limits, j)
    ]
