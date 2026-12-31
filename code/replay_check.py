"""Reconcile a fresh raw-input replay against the aggregate tables, without row-order assumptions."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FROZEN = Path(__file__).resolve().parents[1] / "results"


def read(root, name):
    return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")


def match(name, original, fresh, fields, values=None):
    keys = fields.split()
    if (
        len(original) != len(fresh)
        or original.duplicated(keys).any()
        or fresh.duplicated(keys).any()
    ):
        raise ValueError(f"{name} rows or keys")
    a = original.set_index(keys).sort_index()
    b = fresh.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    cols = values.split() if values else list(a.columns.intersection(b.columns))
    if not cols:
        raise ValueError(f"{name} no matching columns")
    mx = 0.0
    for col in cols:
        u, v = a[col].values, b[col].values
        if u.dtype.kind in "fiu":
            np.testing.assert_allclose(
                u, v, rtol=0, atol=1e-12, equal_nan=True, err_msg=name + "." + col
            )
            ok = np.isfinite(u)
            if ok.any():
                mx = max(mx, float(np.max(np.abs(u[ok] - v[ok]))))
        else:
            np.testing.assert_array_equal(u, v, err_msg=name + "." + col)
    print(f"{name:<20} {len(a):>4} rows   {len(cols):>2} columns   max abs {mx:.3g}")


def compare_profiles(folder):
    for name, keys in {
        "input_lengths": "split domain",
        "signed_margins": "method task",
        "raid_conditions": "method factor group",
    }.items():
        original, fresh = read(FROZEN, name), read(folder, name)
        if set(original) != set(fresh):
            raise ValueError(name + " columns")
        match(name, original, fresh, keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=Path, required=True)
    for name in ("effects", "diagnostics", "dual", "profiles", "transfer-intervals"):
        p.add_argument("--" + name, type=Path)
    opt = p.parse_args()
    for name, keys in {
        "all": "method policy task domain",
        "risk": "operation method part task",
        "table25": "task domain metric",
        "decision": "target",
        "base": "method reference task statistic",
        "strict": "method reference task statistic",
    }.items():
        y = read(opt.primary, name)
        if name == "all":
            reset = y[y.method == "information_reset"]
            if len(reset) != 24:
                raise ValueError(
                    "full score suite required, including the additional per-text clock"
                )
            y = y[y.method != "information_reset"]
        match(name, read(FROZEN, name), y, keys)
    if (opt.primary / "transfer.csv").exists():
        y = read(opt.primary, "transfer")
        for split in y.split.unique():
            if split == "E_all":
                tbl = read(FROZEN, "evo")
                tbl["domain"] = [
                    r.domain if r.model == "ALL" else r.domain + "/" + r.model
                    for r in tbl.itertuples()
                ]
            else:
                tbl = read(FROZEN, "languages")
                tbl = tbl[tbl.split == split]
            tbl = tbl.rename(columns={"calibration": "task", "cut": "threshold"})
            selection = y[y.split == split]
            if split != "E_all":
                if set(selection.domain) != {"news", "ALL"}:
                    raise ValueError("unexpected news coverage")
                match(
                    split + "_groups",
                    selection[selection.domain == "news"],
                    selection[selection.domain == "ALL"],
                    "method task",
                    "n positive tp fp auc f1 fpr",
                )
                selection = selection[selection.domain == "ALL"]
            match(
                split,
                tbl,
                selection,
                "method domain task",
                "n positive tp fp sign threshold auc f1 tpr05 fpr",
            )
    if opt.profiles:
        compare_profiles(opt.profiles)
    if opt.transfer_intervals:
        u = pd.read_csv(opt.transfer_intervals, float_precision="round_trip")
        match("transfer_intervals", read(FROZEN, "transfer_intervals"), u, "split task metric")
    if opt.effects:
        for name, keys in {
            "two_factor": "effect measure",
            "weighting": "reference endpoint weighting",
            "ablation_paired": "reference task statistic",
            "evo_mechanism": "domain method",
        }.items():
            match(name, read(FROZEN, name), read(opt.effects, name), keys)
    if opt.dual:
        for name, keys in {
            "dual_operating": "method task domain",
            "dual_evo": "method domain model",
            "dual_cfg": "method task",
            "dual_paired": "reference task statistic",
            "dual_fpr": "method operation task part",
        }.items():
            match(name, read(FROZEN, name), read(opt.dual, name), keys)
    if opt.diagnostics:
        check = {
            "paired_hart": "domain higher lower method",
            "position": "task domain label decile",
        }
        for tag in ["raw", "flat"]:
            if tag == "flat" and not (opt.diagnostics / "conditioned_flat.csv").exists():
                continue
            check["conditioned_" + tag] = "task view purge width log_length method domain"
            check["capped_test_" + tag] = "task domain"
        for name, key in check.items():
            fresh = read(opt.diagnostics, name)
            base = read(FROZEN, name if name != "position" else "deciles")
            if name == "position":
                base = base[(base.domain == "ALL") & base.task.isin(fresh.task.unique())]
                fresh["label"] = fresh.label.astype(str)
                base = base.assign(label=base.label.astype(str))
            elif name.startswith("capped_test_"):
                base = base[(base.part == "test") & (base.domain == "ALL")]
            match(name, base, fresh, key)


if __name__ == "__main__":
    main()
