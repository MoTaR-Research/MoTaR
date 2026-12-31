"""Consistency audit of the aggregate results. No weights or texts are needed."""

from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
from winrule import judge
from benchmark import TASKS

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results"


def get(name):
    return pd.read_csv(D / (name + ".csv"), float_precision="round_trip")


def close(a, b, tol=1.0e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol, equal_nan=False)


def counts(d):
    for k in ("tp", "fp", "positive", "n", "auc", "f1"):
        assert np.isfinite(d[k]).all(), k
    assert d.positive.between(1, d.n - 1).all()
    assert d.fp.between(0, d.n - d.positive).all() and d.tp.between(0, d.positive).all()
    assert d.auc.between(0, 1).all()
    close(2 * d.tp / (d.tp + d.fp + d.positive), d.f1)
    if "fpr" in d:
        close(d.fp / (d.n - d.positive), d.fpr)


def verify_provenance():
    q = get("baseline_provenance")
    assert len(q) == 400 and set(q.paper_table) == {1, 2, 9, 10}
    assert set(q.paper_method) == {
        "NTS",
        "Entropy",
        "LogPPL",
        "Log-Rank",
        "LRR",
        "IRM",
        "Fast-DetectGPT",
        "Binoculars",
    }
    assert q.paper_matches_log.eq(q.printed.eq(q.author_log)).all()
    assert q.distinct_entry.eq(q.domain.ne("ALL") | q.paper_table.le(2)).all()
    d = q[q.distinct_entry]
    assert len(d) == 336 and d.groupby("paper_method").size().eq(42).all()
    assert not d.duplicated(["paper_method", "task", "domain", "metric"]).any()
    historical = q.paper_method.eq("IRM")
    assert historical.eq(q.measured.isna()).all()
    assert historical.eq(q.procedure.eq("historical_only")).all()
    assert (
        q.loc[historical, ["measured_in_print_interval", "measured_in_log_interval"]]
        .isna()
        .all()
        .all()
    )
    u = pd.concat([get("all"), get("dual_operating")]).query("policy=='full'")
    u = u.set_index(["method", "task", "domain"]).sort_index()
    for rec in q.loc[~historical].itertuples():
        ref = u.loc[rec.score_key, rec.task, rec.domain]
        close(ref[rec.metric], rec.measured)
        assert rec.n == ref.n and rec.positives == ref.positive
        eps = (0.0005 if rec.metric == "auc" else 0.005) + 1.0e-12
        assert (
            abs(rec.measured - rec.printed) <= eps
        ) == rec.measured_in_print_interval
        assert (
            abs(rec.measured - rec.author_log) <= eps
        ) == rec.measured_in_log_interval
    nts = d[d.paper_method == "NTS"].set_index(["task", "domain", "metric"])
    published = get("table42").set_index(["task", "domain", "metric"])
    close(nts.printed, published.reference.reindex(nts.index))
    close(nts.measured, published.r0.reindex(nts.index))
    assert nts.paper_matches_log.all()
    from original_controls import replay_ledger, LABELS, NAMES
    extra = get("native_controls")
    assert len(extra) == 120
    assert set(zip(extra.method,extra.paper_method))==set(zip(LABELS,NAMES))
    counts(extra)
    assert extra.groupby(["method","task"])[["sign","cut"]].nunique().eq(1).all().all()
    assert not extra.duplicated(["method","task","domain"]).any()
    for _,g in extra.groupby(["method","task"]):
        for k in ("n","positive","fp","tp"):
            assert g.loc[g.domain=="ALL",k].item()==g.loc[g.domain!="ALL",k].sum()
    w = get("extended_provenance")
    alt=get('lrr_bf16')
    counts(alt)
    assert len(alt)==24 and alt.method.eq('lrr_bf16').all()
    pd.testing.assert_frame_equal(replay_ledger(q,extra,alt),w, check_exact=True)
    assert w.loc[w.distinct_entry, 'replay_matches_log'].sum()==336
    assert w.loc[w.distinct_entry, 'replay_matches_print'].sum()==292
    assert not w.native_value.isna().any()
    assert w.loc[w.paper_method=="LRR","native_procedure"].eq("explicit_ratio").all()
    print("PASS source ledger with 400 displayed fields, 336 distinct comparisons, all 7 external zero-shot controls")


def verify_secondary():
    verify_provenance()
    import json
    from dataclasses import asdict
    from operating import wilson
    from motar import Config

    plan = json.loads((ROOT / "protocols/comparison.json").read_text())
    history = json.loads((ROOT / "protocols/selection.json").read_text())
    assert plan["config"] == history["primary_configuration"] == asdict(Config())
    assert sum(history["development_table_rows"].values()) == 2718
    assert plan["tasks"] == list(TASKS)
    primary = get("all").query("policy=='full' and domain=='ALL'")
    for name, n in [("q05", 4), ("dual", 2), ("falcon", 4), ("flat", 4)]:
        flat = name == "flat"
        suffix = "_scores" if flat else "_operating"
        if not (D / (name + suffix + ".csv")).is_file():
            raise ValueError("missing " + name)
        q = get(name + suffix)
        pol = "raw_dev" if flat else "full"
        x = q[q.policy == pol]
        assert len(x) == 24 * n and not x.duplicated(["method", "task", "domain"]).any()
        counts(x)
        y = x.query("domain=='ALL'").set_index(["method", "task"]).sort_index()
        z = x.query("domain!='ALL'").groupby(["method", "task"])
        for k in ("n", "positive", "tp", "fp"):
            close(y[k], z[k].sum())
        s = get(name + ("_macro" if flat else "_summary"))
        s = s[s.policy == pol].set_index("method").sort_index()
        for k in ["auc", "f1", "fpr", "tpr05"]:
            close(s[k], y.groupby("method")[k].mean())
        close(
            s.domain_auc,
            x[~x.domain.isin(["ALL", "essay"])].groupby("method").auc.mean(),
        )
        if name == "dual":
            y = pd.concat(
                (y, primary.query("method=='crc'").set_index(["method", "task"]))
            ).sort_index()
        r = get(name + "_paired")
        assert len(r) == 10 * (n - (name != "dual"))
        for row in r.itertuples():
            metric = row.statistic

            def score(method):
                if row.task == "macro":
                    return y.loc[method][metric].mean()
                return y.loc[(method, row.task), metric]

            close(row.new, score("crc"))
            close(row.old, score(row.reference))
            close(row.delta_pp, 100 * (row.new - row.old))
            assert row.low <= row.median <= row.high and row.draws == 4096
        if flat:
            assert set(q.policy) == {"raw_dev", "flat_dev", "flat_purged"}
            counts(q)
            continue
        risk = get(name + "_fpr")
        assert (
            len(risk) == 16 * n
            and not risk.duplicated(["task", "method", "operation", "part"]).any()
        )
        close(risk.tp / risk.pos, risk.recall)
        close(risk.fp / risk.neg, risk.fpr)
        close(2 * risk.tp / (risk.tp + risk.fp + risk.pos), risk.f1)
        assert risk.query("part=='dev' and operation=='DEV05'").fpr.le(0.05).all()
        assert (risk.groupby(["method", "operation", "task"]).cut.nunique() == 1).all()
        cfg = get(name + "_cfg").set_index(["method", "task"])
        for rec in x.itertuples():
            ref = cfg.loc[rec.method, rec.task]
            close((ref.sign, ref.cut), (rec.sign, rec.threshold))
        evo = get(name + "_evo")
        counts(evo)
        for rec in evo.itertuples():
            ref = cfg.loc[rec.method, "R2"]
            close((ref.sign, ref.cut), (rec.sign, rec.cut))
        if name == "dual":
            continue
        for suffix, sz in [("_negative", 32), ("_unique", 16)]:
            tab = get(name + suffix)
            assert len(tab) == sz
            close(tab.fp / tab.n, tab.fpr)
            for rec in tab.itertuples():
                assert (
                    rec.n
                    == {"TOEFL": 91, "Hewlett": 88, "TOEFL-distinct": 90}[rec.cohort]
                )
                close(wilson(rec.fp, rec.n), [rec.low, rec.high])
    x = get("transfer_intervals")
    assert len(x) == 28 and x.draws.eq(4096).all()
    assert x.low.le(x.high).all()
    expected_clusters = {"E_all": 1132, "X_fr": 499, "X_ar": 500, "X_es": 500,
                         "X_zh": 500, "news_nonEnglish": 1999}
    assert set(x.split) == set(expected_clusters)
    assert x.groups.eq(x.split.map(expected_clusters)).all()
    assert not x.duplicated(["split", "task", "metric"]).any()
    lang = get("languages").set_index(["split", "calibration", "method"]).sort_index()
    for k in ["auc", "f1"]:
        d = x[(x.metric == k) & x.split.str.startswith("X_")]
        for rec in d.itertuples():
            lag = lang.loc[rec.split, rec.task]
            close(rec.delta_pp, 100 * (lag.loc["crc", k] - lag.loc["r0", k]))
        mean = x[(x.metric == k) & x.task.eq("macro")].iloc[0]
        close(mean.delta_pp, d.delta_pp.mean())
        assert mean.groups == 1999
        evo = x[(x.split == "E_all") & (x.metric == k)].iloc[0]
        rc = get("evo_paired").query("reference=='r0'").set_index("measure").loc[k]
        close([evo.delta_pp, evo.low, evo.high], [rc.gain_pp, rc.low, rc.high])
    if not (D / "timing_summary.csv").exists():
        raise ValueError("missing runtime observations")
    else:
        t = get("timing_summary")
        assert (
            set(t.method) == {"crc", "r0"}
            and t.n_texts.eq(144).all()
            and t.n_runs.eq(288).all()
        )
        close(t.forward_calls, np.full(len(t),288))
        assert (
            t.peak_mib.le(t.reserved_mib).all()
            and t.median_ms.gt(0).all()
            and t.median_ms.le(t.p95_ms).all()
        )
    print(
        "PASS frozen configuration, references, transfer, negative cohorts and controls"
    )


def verify_results():
    df = get("all")
    counts(df)
    assert len(df) == 2412
    assert not df.duplicated(["task", "domain", "method", "policy"]).any()
    assert set(df.task) == set(TASKS)
    grouped = df.groupby(["method", "policy", "task"])
    assert (
        grouped.threshold.nunique().eq(1).all() and grouped.sign.nunique().eq(1).all()
    )
    pooled = df[df.domain == "ALL"].set_index(["method", "policy", "task"]).sort_index()
    bydomain = (
        df[df.domain != "ALL"]
        .groupby(["method", "policy", "task"])[["n", "tp", "fp", "positive"]]
        .sum()
    )
    for name in bydomain:
        close(pooled[name], bydomain[name])
    means = get("summary").set_index(["method", "policy"]).sort_index()
    for k in ["auc", "f1", "tpr05", "fpr"]:
        close(means[k], pooled.groupby(["method", "policy"])[k].mean())
    sub = df[~df.domain.isin(["ALL", "essay"])].groupby(["method", "policy"]).auc
    close(means.domain_auc, sub.mean())
    close(means.n_domains, sub.size())
    primary = df[df.policy == "full"].set_index(["method", "task", "domain"])
    paper = get("display")
    all42 = get("table42")
    assert len(paper) == len(all42) == 42 and paper.literal_match.all()
    assert not paper.duplicated(["task", "domain", "metric"]).any()
    keys = ["task", "domain", "metric"]
    reference = pd.concat(
        [
            pd.read_csv(ROOT / "protocols" / (k + ".csv"))
            for k in ["published", "appendix_f1"]
        ]
    )
    assert len(reference) == 42
    assert (
        len(reference.merge(paper, on=keys + ["reference"], validate="one_to_one"))
        == 42
    )
    for r in all42.itertuples():
        close(primary.loc[("crc", r.task, r.domain), r.metric], r.value)
        close(primary.loc[("r0", r.task, r.domain), r.metric], r.r0)
        h = 0.0005 if r.metric == "auc" else 0.005
        assert abs(r.r0 - r.reference) <= h + 1.0e-12
        assert (r.value > max(r.r0, r.reference + h) + 1e-12) == r.strict_win
    t = get("table25")
    for r in t.itertuples():
        for k, tag in [
            ("r0", "r0"),
            ("crc", "candidate"),
            ("eq7", "eq7"),
            ("meanstd", "meanstd"),
        ]:
            close(primary.loc[(k, r.task, r.domain), r.metric], getattr(r, tag))
    ok, detail = judge(t)
    assert ok
    pd.testing.assert_frame_equal(detail, get("decision"), rtol=0, atol=1.0e-12)
    assert get("roles")["items"].sum() == 11953
    hist = get("hart_support")
    assert (hist.groupby(["task", "version"]).n.sum() == 2000).all()
    for task, m in hist.groupby("task"):
        row = primary.loc["crc", task, "ALL"]
        assert (
            m[m["mask"] >= 0].n.sum() == row.n
            and m[m["mask"] == 1].n.sum() == row.positive
        )
    for which in ["base", "strict", "ablation_paired"]:
        records = get(which)
        assert records.draws.eq(4096).all()
        assert records.low.le(records.high).all()
        for r in records.itertuples():
            if r.task == "macro":
                new = means.loc[("crc", "full"), r.statistic]
                old = means.loc[(r.reference, "full"), r.statistic]
            else:
                new = primary.loc[("crc", r.task, "ALL"), r.statistic]
                old = primary.loc[(r.reference, r.task, "ALL"), r.statistic]
            close(r.new, new)
            close(r.old, old)
            close(r.delta_pp, 100 * (new - old))
        assert (
            records.query(
                "task=='macro' and statistic=='auc' and reference in ['r0','eq7']"
            )
            .low.gt(0)
            .all()
        )
    for name in ["evo", "languages", "q05_evo", "q05_operating"]:
        counts(get(name))
    v = get("paired_hart")
    for _, g in v.groupby(["method", "lower", "higher"]):
        a = g[g.domain == "ALL"]
        b = g[g.domain != "ALL"]
        assert a.n.item() == b.n.sum() == 2000 and b.n.eq(500).all()
        close(a.concordance.item(), np.average(b.concordance, weights=b.n))
    for name in ["conditioned_raw", "conditioned_flat"]:
        if not (D / (name + ".csv")).exists():
            continue
        d = get(name)
        ok = d.pairs > 0
        close((d.above[ok] + 0.5 * d.ties[ok]) / d.pairs[ok], d.concordance[ok])
        groups = d.groupby(["view", "task", "domain", "width", "log_length", "purge"])
        assert (groups.pairs.nunique() == 1).all()
        assert d.pairs.le(d.possible).all()
    for name in ["base", "strict"]:
        x = (
            get(name)
            .query("task=='macro' and reference=='r0' and statistic=='auc'")
            .iloc[0]
        )
        print(
            f"{name}: paired macro AUROC {x.delta_pp:+.5f} pp [{x.low:.5f},{x.high:.5f}]"
        )
    print(
        "PASS count identities, provenance of 42 reference cells, thresholds, aggregates and intervals"
    )
    print(detail.to_string(index=False))


def verify_profiles():
    """Check new slices against held thresholds, pooled counts and prior strata."""
    from profiles import DETECTORS

    m, g = get("signed_margins"), get("raid_conditions")
    counts(m)
    counts(g)
    assert len(m) == 20 and len(g) == 80
    assert not g.duplicated(["method", "factor", "group"]).any()
    assert not m.duplicated(["method", "task"]).any()
    assert set(m.method) == set(g.method) == set(DETECTORS)
    assert set(m.task) == set(TASKS)
    assert np.isfinite(m.select_dtypes("number")).all().all()
    assert np.isfinite(g.select_dtypes("number")).all().all()
    assert m.sigma.gt(0).all() and m.sign.abs().eq(1).all() and m.n_dev.eq(m.n).all()
    assert m[["k05", "k2", "k5"]].abs().le(1).all().all()
    close((m.k05 + m.k2 + m.k5) / 3, m.average)
    merged = pd.concat([get("all").query("policy == 'full'"), get("dual_operating"),
                        get("native_controls")], ignore_index=True)
    baseline = merged[merged.method.isin(DETECTORS) & (merged.domain == "ALL")]
    base = baseline.set_index(["method", "task"], verify_integrity=True)
    prev = get("subgroups").query("split == 'perturbation'").set_index(["method", "subgroup"])
    for row in m.itertuples():
        b = base.loc[(row.method, row.task)]
        for k in ("sign", "tp", "fp", "n", "positive", "auc", "f1"):
            close(getattr(row, k), b[k])
        close(row.cut, b.cut if row.method == "irm" else b.threshold)
        if row.task != "R2":
            continue
        q = g[g.method == row.method]
        assert set(q.factor) == {"attack", "decoding", "repetition_penalty"}
        a = q[q.factor == "attack"]
        assert len(a) == 12 and set(a.group) == set(prev.index.get_level_values("subgroup"))
        for k in ("n", "positive", "tp", "fp"):
            assert a[k].sum() == getattr(row, k)
        for item in a.itertuples():
            if row.method in ("crc", "r0"):
                t = prev.loc[(row.method, item.group)]
                for k in ("tp", "fp", "n", "auc", "f1"):
                    close(getattr(item, k), t[k])
                assert item.positive == t.pos
        for factor, tags in [("decoding", {"greedy", "sampling"}), ("repetition_penalty", {"yes", "no"})]:
            d = q[q.factor == factor]
            assert set(d.group) == tags
            assert (d.n - d.positive).eq(row.n - row.positive).all() and d.fp.eq(row.fp).all()
            assert d.positive.sum() == row.positive and d.tp.sum() == row.tp
    for k in ("n", "positive"):
        assert g.groupby(["factor", "group"])[k].nunique().eq(1).all()
    lengths = get("input_lengths")
    assert len(lengths) == 30 and not lengths.duplicated(["split", "domain"]).any()
    assert lengths["n"].gt(0).all() and lengths.total.ge(lengths["n"]).all()
    assert lengths["median"].between(1, lengths.total).all()
    assert lengths.units.eq("chars").equals(lengths.split.eq("X_zh"))
    assert lengths.units.eq("words").equals(lengths.split.ne("X_zh"))
    assert lengths.groupby("split").n.sum().to_dict() == {
        "R_dev": 4000, "R_test": 4000, "H_dev": 8000, "H_test": 8000,
        "X_zh": 2000, "X_fr": 2000, "X_ar": 2000, "X_es": 2000, "E_all": 2400}
    print("PASS 20 signed-margin profiles, 80 condition rows and 30 input groups")


def verify_files():
    idx = ROOT / "SHA256SUMS.txt"
    expected = {}
    for entry in idx.read_text().splitlines():
        digest, rel = entry.split("  ", 1)
        p = ROOT / rel
        if (
            p.is_symlink()
            or not p.resolve().is_relative_to(ROOT.resolve())
            or rel in expected
        ):
            raise ValueError(rel)
        expected[rel] = digest
    for name, digest in expected.items():
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
    print("PASS", len(expected), "manifest entries")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please use Python without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--files", action="store_true")
    args = p.parse_args()
    if args.files:
        verify_files()
    verify_results()
    verify_secondary()
    verify_profiles()
