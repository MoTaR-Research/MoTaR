"""Recompute ablations, interactions, benchmark weighting and EvoBench controls from raw traces."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import rows, partition, TASKS, SPLITS
from evaluate import combine, evaluate
from paired import bootstrap
from thresholds import metrics

ARMS = (
    "crc",
    "r0",
    "eq7",
    "meanstd",
    "no_tail",
    "no_mode",
    "uniform",
    "reverse",
    "hard",
    "dual_only",
    "no_offset",
    "no_ridge",
    "unscaled",
    "uniform_tail",
    "unit",
    "hard09",
    "order1",
    "nts_support",
    "weight_nts",
    "signed",
    "positive",
    "negative",
    "support_only",
    "length",
    "pit_mid",
)
EFFECTS = {
    "base_change": {"dual_only": 1, "r0": -1},
    "mode": {"no_tail": 0.5, "dual_only": -0.5, "crc": 0.5, "no_mode": -0.5},
    "tail": {"no_mode": 0.5, "dual_only": -0.5, "crc": 0.5, "no_tail": -0.5},
    "interaction": {"crc": 1, "no_tail": -1, "no_mode": -1, "dual_only": 1},
}


def summarize(stats):
    names = [str(x) for x in stats["order"]]
    if tuple(stats["tasks"]) != tuple(TASKS):
        raise ValueError("task order changed")
    draws = stats["draws"]
    point = stats["point"]
    if draws.shape[1:] != point.shape or point.shape != (len(names), 4, 2):
        raise ValueError("expected [draw,method,task,metric]")
    effects = []
    for effect, coeff in EFFECTS.items():
        delta = sum(coef * point[names.index(name)].mean(0) for name, coef in coeff.items())
        sample = sum(coef * draws[:, names.index(name)].mean(1) for name, coef in coeff.items())
        for j, measure in enumerate(("auc", "f1")):
            lower, upper = np.quantile(100 * sample[:, j], [0.025, 0.975])
            effects.append(
                dict(
                    effect=effect, measure=measure, delta_pp=100 * delta[j], low=lower, high=upper
                )
            )
    # Two equal-weight allocations must sum to the change over the base.
    e = pd.DataFrame(effects)
    expected = (point[names.index("crc")] - point[names.index("r0")]).mean(0)
    np.testing.assert_allclose(
        e[e.effect != "interaction"].groupby("measure").delta_pp.sum().loc[["auc", "f1"]],
        100 * expected,
        rtol=0,
        atol=1e-12,
    )
    weighting = []
    for kind, w in [
        ("task", np.full(4, 1 / 4)),
        ("corpus", np.array([0.5, 1 / 6, 1 / 6, 1 / 6])),
    ]:
        for ref in ("r0", "eq7", "meanstd"):
            delta = 100 * (w @ (point[names.index("crc")] - point[names.index(ref)]))
            sample = 100 * (w @ (draws[:, names.index("crc")] - draws[:, names.index(ref)]))
            for j, k in enumerate(("auc", "f1")):
                lower, upper = np.quantile(sample[:, j], [0.025, 0.975])
                weighting.append(
                    dict(
                        reference=ref,
                        endpoint=k,
                        weighting=kind,
                        gap_pp=delta[j],
                        low=lower,
                        high=upper,
                    )
                )
    return e, pd.DataFrame(weighting)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "cache", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--evo", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    scores, encoding = {}, {}
    for split in SPLITS:
        scores[split], _, encoding[split], ctx = combine(
            args.cache, split, len(rows(args.nts, split)), True
        )
        if ctx != ("falcon", False, False):
            raise ValueError("original Falcon traces required")
        print(split, len(scores[split]), flush=True)
    md = partition(args.nts, encoding)
    _, info, _, cuts, _ = evaluate(args.nts, scores, md)
    arms = {
        m: {t: dict(score=scores[t[0] + "_test"][m].values, config=cuts[m, t]) for t in TASKS}
        for m in ARMS
    }
    u, b = bootstrap(info, arms, "crc", iterations=4096, kind="base", seed=776041)
    u.to_csv(args.output / "ablation_paired.csv", index=False)
    e, w = summarize(b)
    e.to_csv(args.output / "two_factor.csv", index=False)
    w.to_csv(args.output / "weighting.csv", index=False)
    if args.evo:
        md = pd.DataFrame(rows(args.nts, "E_all"))
        evo, _, _, ctx = combine(args.cache, "E_all", len(md), True)
        if ctx != ("falcon", False, False):
            raise ValueError("original Falcon traces required")
        y = md.label.values
        result = []
        for k in ARMS:
            for domain in ("ALL", "xsum", "writing"):
                mask = (md.domain.values == domain) if domain != "ALL" else np.ones(len(md), bool)
                result.append(
                    dict(
                        domain=domain,
                        method=k,
                        **metrics(y[mask], evo[k].values[mask], cuts[k, "R2"]),
                    )
                )
        pd.DataFrame(result).to_csv(args.output / "evo_mechanism.csv", index=False)
    print(e.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
