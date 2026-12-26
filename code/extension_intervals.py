"""Repeat the post hoc intervals of results/paired_extensions.csv from a trace cache. No model runs.

Each comparison reuses the draws of the analysis that it extends, and takes the difference inside
each draw:
  reflection    paired.bootstrap, NTS in higher precision (meanstd) minus the same statistic without
                reflection (signed). Only the reflection differs.
  edited pairs  the family draws of diagnostics.compare_versions, repeated within each domain.
                Change in the share of families that rank G-edit above H-edit, MoTaR minus NTS.
  EvoBench      the group draws of transfer_intervals.compare, MoTaR minus NTS and minus MoTaR
                without the modal or the tail term. A term that hurts has a negative value.
All values are in percentage points.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from benchmark import SPLITS, TASKS, clean, component_ids, partition, rows
from evaluate import combine, evaluate
from grouped import bootstrap_groups, curves, prep
from paired import bootstrap
from thresholds import metrics

STORED = Path(__file__).resolve().parents[1] / "results" / "paired_extensions.csv"


def entry(contrast, delta, low, high, draws, n, unit, seed):
    return dict(
        contrast=contrast, delta_pp=delta, lower_pp=low, upper_pp=high, draws=draws, n=n, unit=unit, seed=seed
    )


def reflection(info, scores, cuts, seed=776041, iterations=4096):
    """The draws depend on the groups and the seed, not on which scores are compared."""
    arms = {
        m: {t: dict(score=scores[t[0] + "_test"][m].values, config=cuts[m, t]) for t in TASKS}
        for m in ("meanstd", "signed")
    }
    table, _ = bootstrap(info, arms, "meanstd", seed=seed, iterations=iterations, kind="base")
    table = table[table.statistic == "auc"].set_index("task")
    size = {"macro": sum(len(info[c]["domain"]) for c in "RH"), "H2": len(info["H"]["domain"])}
    return [
        entry(
            f"reflection_stable_minus_signed_{t}",
            *table.loc[t, ["delta_pp", "low", "high"]],
            iterations,
            size[t],
            "texts, paired release clusters",
            seed,
        )
        for t in ("macro", "H2")
    ]


def edited_pairs(family, domain, kind, new, old, seed=8762, blocks=64, size=64):
    """One row for all families and one per domain, in ascending order of family."""
    frame = pd.DataFrame(dict(family=family, domain=domain, kind=kind, row=np.arange(len(kind))))
    place = frame.pivot(index="family", columns="kind", values="row")
    home = frame.groupby("family").domain.first().reindex(place.index).values
    machine, human = place["G-edit"].values, place["H-edit"].values

    def ordered(score):
        gap = np.asarray(score)[machine] - np.asarray(score)[human]
        return (gap > 0) + 0.5 * (gap == 0)

    change = 100 * (ordered(new) - ordered(old))
    out = []
    for name in ["ALL", *(d for d in ("arxiv", "writing", "news", "essay") if d in set(home))]:
        part = change if name == "ALL" else change[home == name]
        rng = np.random.default_rng(seed)
        draws = np.concatenate(
            [part[rng.integers(0, len(part), size=(size, len(part)))].mean(1) for _ in range(blocks)]
        )
        low, high = np.quantile(draws, [0.025, 0.975])
        out.append(
            entry(
                f"edited_draft_crc_minus_r0_{name}",
                part.mean(), low, high, len(draws), len(part), "matched families", seed,
            )
        )
    return out


def evobench(label, domain, group, scores, cuts, seed=776043, blocks=64, size=64):
    """All four scores share the weights of every draw. Only the direction of a rule affects AUROC."""
    arms = ("crc", "r0", "no_mode", "no_tail")
    packed = {m: prep(label, scores[m].values, cuts[m]) for m in arms}
    point = {m: metrics(label, scores[m].values, cuts[m])["auc"] for m in arms}
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in arms}
    for _ in range(blocks):
        weight = bootstrap_groups(group, domain, size, rng)
        for m in arms:
            draws[m].append(curves(weight, packed[m])[:, 0])
    draws = {m: np.concatenate(v) for m, v in draws.items()}
    out = []
    for m in arms[1:]:
        low, high = np.quantile(100 * (draws["crc"] - draws[m]), [0.025, 0.975])
        out.append(
            entry(
                f"Evo_AUROC_crc_minus_{m}",
                100 * (point["crc"] - point[m]), low, high, len(draws[m]), len(set(group)),
                "original-text and input groups", seed,
            )
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nts", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="Falcon-7B traces of section 3")
    p.add_argument("--output", type=Path, required=True, help="A new CSV file")
    a = p.parse_args()
    from diagnostics import versions

    scores, tokens = {}, {}
    for split in (*SPLITS, "E_all"):
        records = rows(a.nts, split)
        scores[split], _, tokens[split], context = combine(a.cache, split, len(records), True)
        if context != ("falcon", False, False):
            raise ValueError("original Falcon traces required")
        print(split, len(records), flush=True)
    test = rows(a.nts, "H_test")
    evo = rows(a.nts, "E_all")
    ids, offset = tokens.pop("E_all")
    meta = partition(a.nts, tokens)
    _, info, _, cuts, _ = evaluate(a.nts, {s: scores[s] for s in SPLITS}, meta)

    out = reflection(info, scores, cuts)
    out += edited_pairs(
        [r["id"].split("/")[-1] for r in test],
        [r["domain"] for r in test],
        versions(test),
        scores["H_test"]["crc"].values,
        scores["H_test"]["r0"].values,
    )
    group = component_ids(
        [
            [clean(r["original"]) for r in evo],
            [clean(r["generation"]) for r in evo],
            [tuple(ids[i:j].tolist()) for i, j in zip(offset, offset[1:])],
        ]
    )
    out += evobench(
        np.array([r["label"] for r in evo]),
        np.array([r["domain"] for r in evo]),
        group,
        scores["E_all"],
        {m: cuts[m, "R2"] for m in ("crc", "r0", "no_mode", "no_tail")},
    )
    fresh = pd.DataFrame(out)
    fresh.to_csv(a.output, mode="x", index=False)
    stored = pd.read_csv(STORED, float_precision="round_trip").set_index("contrast")
    fresh = fresh.set_index("contrast").loc[stored.index]
    columns = ["delta_pp", "lower_pp", "upper_pp"]
    print(fresh[columns].round(3).to_string())
    print("largest difference from the stored file, in pp:", np.abs(fresh[columns] - stored[columns]).max().max())


if __name__ == "__main__":
    main()
