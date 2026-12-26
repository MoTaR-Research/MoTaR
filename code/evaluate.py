"""Replay the benchmark from the cached single-document traces.
All fitted signs and thresholds come from the corresponding development labels.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from benchmark import SPLITS, TASKS, rows, partition, target, clean
from extract import KEYS, NAMES, part_path, BLOCK
from operating import low_false_positive
from suite import core, suite, FOCUS, BASE
from thresholds import fit, metrics
from paired import bootstrap
from winrule import judge

PROTOCOL = Path(__file__).resolve().parent.parent / "protocols"


def validate_shard(file, start, end):
    with np.load(file, allow_pickle=False) as b:
        meta = json.loads(str(b["metadata"]))
        step = end - start
        assert int(b["start"]) == start and meta["count"] == step
        assert list(b["fields"]) == list(KEYS) and list(b["names"]) == list(NAMES)
        ids = b["ids"]
        offset = b["offset"]
        assert offset.shape == (step + 1,) and offset[0] == 0 and offset[-1] == len(ids)
        tokens = np.diff(offset)
        assert ((tokens >= 2) & (tokens <= 512)).all()
        x = b["features"]
        ref = b["base"]
        extra = b["extra"]
        assert x.shape == (len(ids) - step, len(KEYS))
        assert ref.shape == (step, len(NAMES)) and extra.shape == (step, int(meta["cpd"]))
        if not all(np.isfinite(v).all() for v in (x, ref, extra)):
            raise FloatingPointError(file)
        return ids, offset, x, ref, extra, meta


def local_information(feature, step):
    """Independent countercheck for a sensitivity control. Each sum starts at zero."""
    from motar import Config, FIELDS, score_many

    conf = Config(clock="information")
    z = []
    for a, b in zip(step, step[1:]):
        v = {k: feature[k][a:b] for k in FIELDS}
        z.append(score_many(v, np.array([0, b - a]), conf)[0])
    return np.asarray(z)


def combine(cache, split, count, detailed=True):
    tables = []
    ids = []
    lengths = []
    options = set()
    details = []
    pending = []
    for a in range(0, count, BLOCK):
        b = min(count, a + BLOCK)
        p = part_path(cache, split, a)
        tok, off, x, v, extra, md = validate_shard(p, a, b)
        if md["split"] != split:
            raise ValueError("split mismatch")
        options.add((md["proxy"], md["normalized"], md["cpd"]))
        ids.append(tok)
        lengths.append(np.diff(off))
        pending.append((x, v, extra, np.diff(off) - 1))
        # Exact historical summation order for the optional information clock.
        # The primary uses the local position and is invariant to packing.
        if len(pending) < 12 and b < count:
            continue
        x = np.concatenate([q[0] for q in pending])
        v = np.concatenate([q[1] for q in pending])
        extra = np.concatenate([q[2] for q in pending])
        sizes = np.concatenate([q[3] for q in pending])
        pending.clear()
        feature = {key: x[:, i] for i, key in enumerate(KEYS)}
        controls = pd.DataFrame(v, columns=NAMES)
        controls["tokens"] = sizes
        step = np.r_[0, sizes.cumsum()]
        z, detail = (suite if detailed else core)(feature, step, controls)
        if detailed:
            z["information_reset"] = local_information(feature, step)
        if md["cpd"]:
            z["cpd"] = extra[:, 0]
        tables.append(pd.DataFrame(z))
        details.append(pd.DataFrame(detail))
    pred = pd.concat(tables, ignore_index=True)
    if len(pred) != count or not np.isfinite(pred.values).all() or len(options) != 1:
        raise ValueError("incompatible windows, missing, or nonfinite data")
    return (
        pred,
        pd.concat(details, ignore_index=True),
        (np.concatenate(ids), np.r_[0, np.cumsum(np.concatenate(lengths))]),
        options.pop(),
    )


def fixed_rows(name, task, y, x, dom, conf, policy="full", check=False):
    for d in ["ALL", *sorted(set(dom))]:
        m = y >= 0 if d == "ALL" else (y >= 0) & (dom == d)
        if not m.any():
            continue
        v = metrics(y[m], x[m], conf)
        sign, cut = conf
        if check:
            from sklearn.metrics import roc_auc_score, f1_score

            pred = (x[m] - cut) * sign >= 0
            np.testing.assert_allclose(
                [roc_auc_score(y[m], x[m] * sign), f1_score(y[m], pred)],
                [v["auc"], v["f1"]],
                rtol=0,
                atol=1.0e-13,
            )
        yield dict(
            method=name,
            policy=policy,
            task=task,
            domain=d,
            sign=sign,
            threshold=cut,
            **v,
            fpr=v["fp"] / (v["n"] - v["positive"]),
        )


def evaluate(data, pred, meta):
    result = []
    cuts = {}
    info = {}
    include = list(FOCUS) + (["cpd"] if "cpd" in pred["R_dev"] else [])
    arms = {k: {} for k in include}
    risk = []
    for c in "RH":
        a, b = c + "_dev", c + "_test"
        jobs = [t for t in TASKS if t.startswith(c)]
        md, mt = meta[a], meta[b]
        dev = rows(data, a)
        test = rows(data, b)
        assert md.id.tolist() == [r["id"] for r in dev] and mt.id.tolist() == [
            r["id"] for r in test
        ]
        ydev = {t: target(t, dev) for t in jobs}
        ytest = {t: target(t, test) for t in jobs}
        assert set(pred[a]) == set(pred[b])
        dom = mt.domain.values
        info[c] = {"y": ytest, "base": mt.base.values, "strict": mt.strict.values, "domain": dom}
        for name in pred[a]:
            yd, yt = pred[a][name].values, pred[b][name].values
            for t in jobs:
                y, z = ydev[t], ytest[t]
                cfg = fit(y, yd)
                cuts[name, t] = cfg
                result.extend(fixed_rows(name, t, z, yt, dom, cfg, check=name in include))
                if name not in include:
                    continue
                arms[name][t] = {"score": yt, "config": cfg}
                for scheme, key in [("purge", "base_excluded"), ("title", "strict_excluded")]:
                    use = ~md[key].values
                    take = ~mt[key].values
                    cut = fit(y[use], yd[use])
                    result.extend(fixed_rows(name, t, z, yt, dom, cut, scheme + "_dev"))
                    result.extend(
                        fixed_rows(name, t, z[take], yt[take], dom[take], cut, scheme + "_both")
                    )
                m = md.base_fold.isin([0, 1, 2]).values
                result.extend(fixed_rows(name, t, z, yt, dom, fit(y[m], yd[m]), "design"))
                result.extend(fixed_rows(name, t, z, yt, dom, cuts[name, "R2"], "rtransfer"))
                for pol, co in [("F1", cfg), ("DEV05", low_false_positive(y, yd, cfg[0]))]:
                    for part, labels, x in [("dev", y, yd), ("test", z, yt)]:
                        s = metrics(labels, x, co)
                        risk.append(
                            dict(
                                method=name,
                                operation=pol,
                                task=t,
                                part=part,
                                sign=co[0],
                                cut=co[1],
                                n=s["n"],
                                pos=s["positive"],
                                neg=s["n"] - s["positive"],
                                tp=s["tp"],
                                fp=s["fp"],
                                fpr=s["fp"] / (s["n"] - s["positive"]),
                                recall=s["tp"] / s["positive"],
                                f1=s["f1"],
                            )
                        )
    return pd.DataFrame(result), info, arms, cuts, pd.DataFrame(risk)


def align(ref, results):
    out = ref.copy()
    for method, name in [("crc", "candidate"), *[(k, k) for k in BASE]]:
        d = results[(results.method == method) & (results.policy == "full")].set_index(
            ["task", "domain"]
        )
        if not d.index.is_unique:
            raise ValueError("ambiguous row")
        out[name] = [float(d.loc[(r.task, r.domain), r.metric]) for r in out.itertuples()]
    out["half_unit"] = np.where(out.metric == "auc", 0.0005, 0.005)
    out["passjoint"] = out.candidate > np.maximum(out.r0, out.reference + out.half_unit) + 1.0e-12
    out["passeq7"] = out.candidate > out.eq7 + 1.0e-12
    out["gain_pp"] = (out.candidate - out.r0) * 100
    return out


def normalized_purge(data, enc, meta, pred):
    """Recalibrate after excluding any original group also shared under normalization."""
    from surface import flatten

    result = []
    for c in "RH":
        train, test = c + "_dev", c + "_test"

        def keys(k):
            ids, o = enc[k]
            return [tuple(ids[a:b]) for a, b in zip(o, o[1:])]

        v, u = rows(data, train), rows(data, test)
        support = set(keys(test))
        text = set(clean(flatten(r["generation"])) for r in u)
        overlap = np.array(
            [
                k in support or clean(flatten(r["generation"])) in text
                for k, r in zip(keys(train), v)
            ]
        )
        m = meta[train]
        exclude = set(m.base[m.base_excluded | overlap])
        eligible = ~m.base.isin(exclude).values
        for task in (t for t in TASKS if t.startswith(c)):
            yd = target(task, v)
            yt = target(task, u)
            for method in FOCUS:
                rule = fit(yd[eligible], pred[train][method].values[eligible])
                result.extend(
                    fixed_rows(
                        method,
                        task,
                        yt,
                        pred[test][method].values,
                        meta[test].domain.values,
                        rule,
                        "flat_purged",
                        check=True,
                    )
                )
    return pd.DataFrame(result)


def do_report(data, cache, out, detailed=True, uncertainty=True, extra=(), reference_cache=None):
    if not __debug__:
        raise RuntimeError("use Python without -O")
    out.mkdir(parents=True, exist_ok=False)
    pred = {}
    encoding = {}
    options = set()
    for k in SPLITS:
        pred[k], _, encoding[k], cfg = combine(cache, k, len(rows(data, k)), detailed)
        print(k, pred[k].shape, flush=True)
        options.add(cfg)
    if len(options) != 1:
        raise ValueError("different proxies or preprocessing by split")
    mode = next(iter(options))
    raw = {}
    observed_encoding = encoding.copy()
    if reference_cache:
        for k in SPLITS:
            raw[k], _, encoding[k], original = combine(reference_cache, k, len(pred[k]), False)
            if original[:2] != ("falcon", False):
                raise ValueError("reference group cache should use original Falcon inputs")
    meta = partition(data, encoding)
    df, info, arms, cuts, risk = evaluate(data, pred, meta)
    if mode[1] and reference_cache:
        transferred = []
        fixed = {}
        for task in TASKS:
            c = task[0]
            dev, test = c + "_dev", c + "_test"
            yd = target(task, rows(data, dev))
            yt = target(task, rows(data, test))
            for method in FOCUS:
                rule = fit(yd, raw[dev][method].values)
                transferred.extend(
                    fixed_rows(
                        method,
                        task,
                        yt,
                        pred[test][method].values,
                        meta[test].domain.values,
                        rule,
                        "raw_dev",
                        check=True,
                    )
                )
                fixed.setdefault(method, {})[task] = dict(
                    score=pred[test][method].values, config=rule
                )
        pd.DataFrame(transferred).to_csv(out / "transferred_thresholds.csv", index=False)
        recal = df[(df.policy == "full") & df.method.isin(FOCUS)].assign(policy="flat_dev")
        purged = normalized_purge(data, observed_encoding, meta, pred)
        pd.concat([pd.DataFrame(transferred), recal, purged], ignore_index=True).to_csv(
            out / "flat_scores.csv", index=False
        )
        if uncertainty:
            sd, _ = bootstrap(info, fixed, "crc", seed=776041, iterations=4096, kind="base")
            sd.to_csv(out / "transfer_intervals.csv", index=False)
    (out / "conditions.json").write_text(
        json.dumps(
            dict(
                proxy=mode[0],
                normalized=mode[1],
                cpd=mode[2],
                groups="original" if reference_cache else "current",
            ),
            indent=2,
        )
    )
    df.to_csv(out / "all.csv", index=False)
    risk.to_csv(out / "risk.csv", index=False)
    full = df[(df.domain == "ALL") & (df.policy == "full")]
    summary = full.groupby("method", sort=False)[["auc", "f1", "tpr05", "fpr"]].mean()
    summary.to_csv(out / "pooled.csv")
    print(summary.loc[list(FOCUS)].round(8), flush=True)
    if mode[:2] == ("falcon", False):
        main = align(pd.read_csv(PROTOCOL / "published.csv"), df)
        app = align(pd.read_csv(PROTOCOL / "appendix_f1.csv"), df)
        both = pd.concat([main, app], ignore_index=True)
        reproduced = (both.r0 - both.reference).abs() <= both.half_unit + 1.0e-12
        print("Reference within half of the printed unit", int(reproduced.sum()), "of", len(both))
        ok, detail = judge(main)
        main.to_csv(out / "table25.csv", index=False)
        both.to_csv(out / "table42.csv", index=False)
        detail.to_csv(out / "decision.csv", index=False)
        print("comparison met", ok, flush=True)
    if uncertainty:
        for kind in ["base", "strict"]:
            stats, _ = bootstrap(info, arms, "crc", seed=776041, iterations=4096, kind=kind)
            stats.to_csv(out / f"{kind}.csv", index=False)
    report = []
    for split in extra:
        ds = rows(data, split)
        p, _, _, opts = combine(cache, split, len(ds), False)
        if opts[:2] != mode[:2]:
            raise ValueError("different proxy for transfer")
        tasks = ["R2"] if split == "E_all" else list(TASKS[1:])
        for t in tasks:
            y = np.array([x["label"] for x in ds]) if split == "E_all" else target(t, ds)
            for method in arms:
                if method not in p:
                    raise ValueError("missing arm for transfer")
                z = p[method].values
                for subgroup in ["domain", "model_domain"] if split == "E_all" else ["domain"]:
                    groups = np.array(
                        [
                            x["domain"]
                            if subgroup == "domain"
                            else x["domain"] + "/" + x["model"]
                            for x in ds
                        ]
                    )
                    for item in fixed_rows(method, t, y, z, groups, cuts[method, t], check=True):
                        if subgroup != "domain" and item["domain"] == "ALL":
                            continue
                        report.append(dict(split=split, **item))
    if report:
        pd.DataFrame(report).to_csv(out / "transfer.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nts", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="A new results directory")
    p.add_argument(
        "--reference-cache",
        type=Path,
        help="Use original Falcon group identities and, for normalized input, the unmodified development cuts",
    )
    p.add_argument("--core-only", action="store_true")
    p.add_argument("--skip-intervals", action="store_true")
    p.add_argument(
        "--extra", nargs="+", choices=["E_all", "X_ar", "X_es", "X_fr", "X_zh"], default=[]
    )
    a = p.parse_args()
    do_report(
        a.nts,
        a.cache,
        a.output,
        not a.core_only,
        not a.skip_intervals,
        a.extra,
        a.reference_cache,
    )
