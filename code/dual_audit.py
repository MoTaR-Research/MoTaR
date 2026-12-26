"""Replay the native two-model controls, including bootstrap and held thresholds.

The individual scores come from dual.py. Source groups and MoTaR are always obtained
from the original four-split Falcon trace archive. No refitting on test.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import rows, target, SPLITS, TASKS, partition
from evaluate import combine, fixed_rows
from thresholds import fit, metrics
from operating import low_false_positive
from paired import bootstrap

NAMES = ["fast", "binoculars"]


def controls(data, cache, prepared):
    pred = {}
    encoded = {}
    for split in SPLITS:
        s = prepared[split]
        n = len(rows(data, split))
        if list(s) != NAMES or s.shape != (n, 2) or not np.isfinite(s.values).all():
            raise ValueError("unexpected controls")
        base, _, encoded[split], ctx = combine(cache, split, n, False)
        if ctx[:2] != ("falcon", False):
            raise ValueError("expected original traces")
        pred[split] = s.copy()
        pred[split]["crc"] = base.crc.values
    md = partition(data, encoded)
    arms = {k: {} for k in NAMES + ["crc"]}
    info = {}
    table = []
    ops = []
    cuts = []
    for c in "RH":
        p, q = [f"{c}_{part}" for part in ("dev", "test")]
        r, t = rows(data, p), rows(data, q)
        keys = [u for u in TASKS if u[0] == c]
        test = {u: target(u, t) for u in keys}
        info[c] = dict(y=test, base=md[q].base.values, domain=md[q].domain.values)
        for u in keys:
            y = target(u, r)
            for method in arms:
                a, b = pred[p][method].values, pred[q][method].values
                rule = fit(y, a)
                arms[method][u] = dict(score=b, config=rule)
                if method == "crc":
                    continue
                cuts.append(
                    dict(
                        method=method,
                        task=u,
                        fit="full",
                        sign=rule[0],
                        cut=rule[1],
                        dev_n=int((y >= 0).sum()),
                    )
                )
                table.extend(
                    fixed_rows(method, u, test[u], b, info[c]["domain"], rule, check=True)
                )
                for policy, cut in [("F1", rule), ("DEV05", low_false_positive(y, a, rule[0]))]:
                    for part, z, x in [("dev", y, a), ("test", test[u], b)]:
                        result = metrics(z, x, cut)
                        total = result["n"]
                        pos = result["positive"]
                        fp = result["fp"]
                        tp = result["tp"]
                        ops.append(
                            dict(
                                method=method,
                                task=u,
                                operation=policy,
                                part=part,
                                sign=cut[0],
                                cut=cut[1],
                                n=total,
                                pos=pos,
                                neg=total - pos,
                                fp=fp,
                                tp=tp,
                                fpr=fp / (total - pos),
                                recall=tp / pos,
                                f1=result["f1"],
                            )
                        )
    paired, _ = bootstrap(info, arms, "crc", iterations=4096, kind="base", seed=776041)
    results = dict(
        operating=pd.DataFrame(table),
        cfg=pd.DataFrame(cuts),
        fpr=pd.DataFrame(ops),
        paired=paired,
    )
    if "E_all" in prepared:
        ds = rows(data, "E_all")
        truth = np.array([r["label"] for r in ds])
        dom = np.array([r["domain"] for r in ds])
        generator = np.array([r["model"] for r in ds])
        if len(prepared["E_all"]) != len(ds) or list(prepared["E_all"]) != NAMES:
            raise ValueError("invalid external input")
        ext = []
        for k in NAMES:
            z = prepared["E_all"][k].values
            conf = arms[k]["R2"]["config"]
            for domain in ["ALL", *sorted(set(dom))]:
                for name in ["ALL"] + (
                    [] if domain == "ALL" else sorted(set(generator[dom == domain]))
                ):
                    mask = ((dom == domain) | (domain == "ALL")) & (
                        (generator == name) | (name == "ALL")
                    )
                    v = metrics(truth[mask], z[mask], conf)
                    ext.append(
                        dict(
                            split="E_all",
                            calibration="R2",
                            method=k,
                            domain=domain,
                            model=name,
                            sign=conf[0],
                            cut=conf[1],
                            **v,
                            fpr=v["fp"] / (v["n"] - v["positive"]),
                        )
                    )
        results["evo"] = pd.DataFrame(ext)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["nts", "cache", "dual", "output"]:
        p.add_argument("--" + arg, type=Path, required=True)
    v = p.parse_args()
    a = list(SPLITS)
    if (v.dual / "E_all.csv").is_file():
        a.append("E_all")
    prepared = {k: pd.read_csv(v.dual / (k + ".csv"), float_precision="round_trip") for k in a}
    z = controls(v.nts, v.cache, prepared)
    v.output.mkdir(exist_ok=False, parents=True)
    for name, t in z.items():
        t.to_csv(v.output / ("dual_" + name + ".csv"), index=False)
        print("recount", name, len(t))


if __name__ == "__main__":
    main()
