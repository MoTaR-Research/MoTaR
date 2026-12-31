"""Check a curated list of statements in the paper against the aggregate records.

Usage: python code/reported.py [-v]

Each entry identifies the comparison, a short description and the values to verify. Every
value, sample sizes included, is read from results/ or protocols/ when the script runs. A statement
passes if it prints exactly as many numbers as there are values, and each number lies within half a
unit of its last printed digit. Blank, infinite and non-numeric records are refused.

The list was selected by hand. It does not cover table cells, plotted values, the arithmetic of the
derivations, chosen settings (temperatures, weights, tolerances, token limits, versions, two seeds,
the success rule), inequalities such as "more than 9 pp", most spelled-out counts, or three counts
without an aggregate record: 629 design texts from 583 shared sources, 2,332 distinct EvoBench
inputs, and 500 HART news families per language. The script reads neither the PDF nor its source,
so it cannot notice a later edit.
"""

import json
import math
import re
import sys
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["R2", "H3", "H2", "H1"]
HART = TASKS[1:]
WORDS = dict(none=0, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12)
LABELS = r"GPT-3|L[123]\b|F1\b|95%|\bfolds? \d(?: to \d)?"


def records(name, where=None, columns=None, root=ROOT / "results"):
    """Read one table. Selected rows must exist, and their numbers must be finite."""
    table = pd.read_csv(root / f"{name}.csv", float_precision="round_trip")
    if where:
        table = table.query(where)
    if table.empty:
        raise ValueError(f"{name}: no rows for {where}")
    for key in columns or table.select_dtypes("number").columns:
        if not np.isfinite(table[key].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}.{key}: blank or nonfinite record")
    return table


def number(value):
    """One finite real number. Text, blanks, booleans and tables are refused."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"not a number: {value!r}")
    if not math.isfinite(value):
        raise ValueError("nonfinite value")
    return float(value)


def same(values):
    """The single value that several records share."""
    values = set(values)
    if len(values) != 1:
        raise ValueError(f"records disagree: {sorted(values)}")
    return number(values.pop())


def printed(statement):
    """All numbers in a statement, after removing names such as L2, F1 and GPT-3."""
    text = re.sub(LABELS, " ", statement)
    text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: str(WORDS[m.group()]), text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text)


def problems(claims):
    """Describe every entry whose printed numbers do not follow from its records."""
    found = []
    for place, statement, values in claims:
        try:
            shown, values = printed(statement), [number(v) for v in values]
        except (TypeError, ValueError) as error:
            found.append(f"INVALID  {place} | {statement} | {error}")
            continue
        if len(shown) != len(values):
            found.append(f"COUNT    {place} | {statement} | {len(shown)} printed, {len(values)} recorded")
            continue
        for text, value in zip(shown, values):
            digits = len(text.partition(".")[2])
            if abs(value - float(text)) > 0.5 * 10**-digits + 1e-9:
                found.append(f"MISMATCH {place} | {statement} | {text} against {value}")
    return found


def interval(table, *key):
    """Point and 95% bounds, in percentage points."""
    r = table.loc[key]
    return [r[k] for k in ("delta_pp", "low", "high")]


def paired(name):
    return records(name).set_index(["reference", "task", "statistic"])


def extension_problems(scores, evo):
    """The added intervals must agree with stored points, sample sizes and earlier intervals."""
    x = records("paired_extensions").set_index("contrast")
    hart = records("paired_hart", "higher=='G-edit' and lower=='H-edit'", ["concordance", "n"])
    share = hart.pivot(index="domain", columns="method", values="concordance")
    size = hart.groupby("domain").n.agg(same)
    texts = records("labels", "part=='test' and domain=='ALL'").set_index("task")
    corpora = records("corpora", "part=='test'").set_index("corpus").n
    gain = scores.loc["meanstd"] - scores.loc["signed"]
    want = {
        "reflection_stable_minus_signed_macro": (gain.mean(skipna=False), corpora.sum()),
        "reflection_stable_minus_signed_H2": (gain["H2"], texts.positive["H2"] + texts.negative["H2"]),
    }
    for d in share.index:
        want["edited_draft_crc_minus_r0_" + d] = (share.crc[d] - share.r0[d], size[d])
    old = records("evo_paired").set_index(["reference", "measure"])
    for m in ("r0", "no_mode", "no_tail"):
        want["Evo_AUROC_crc_minus_" + m] = (evo["crc"] - evo[m], old.groups["r0", "auc"])
    found = [] if set(want) == set(x.index) else ["EXTENSION rows changed"]
    for key, (delta, n) in want.items():
        r = x.loc[key]
        if abs(r.delta_pp - 100 * delta) > 1e-9 or r.n != n or not r.lower_pp <= r.delta_pp <= r.upper_pp:
            found.append(f"EXTENSION {key}")
    pooled = records(
        "paired_hart", "domain=='ALL' and method=='crc' and higher=='G-edit' and lower=='H-edit'"
    ).iloc[0]
    for key, low, high in [
        ("edited_draft_crc_minus_r0_ALL", pooled.low_pp, pooled.high_pp),
        ("Evo_AUROC_crc_minus_r0", old.low["r0", "auc"], old.high["r0", "auc"]),
    ]:
        if max(abs(x.lower_pp[key] - low), abs(x.upper_pp[key] - high)) > 1e-9:
            found.append(f"EXTENSION {key} differs from the earlier interval")
    return found


def collect():
    """Return the list of statements and any disagreement in the added intervals."""
    full = records("all", "policy=='full'")
    cell = full.set_index(["method", "task", "domain"]).sort_index()
    pool = {
        k: full[full.domain == "ALL"].pivot(index="method", columns="task", values=k)
        for k in ("auc", "f1", "fpr")
    }
    mean = {k: v.mean(axis=1, skipna=False) for k, v in pool.items()}
    auc, f1, fpr = mean["auc"], mean["f1"], mean["fpr"]
    evo = records("evo_mechanism", "domain=='ALL'").set_index("method").auc
    added = extension_problems(pool["auc"], evo)
    out = []

    def say(place, statement, *values):
        out.append((place, statement, values))

    # Records
    base, strict, abl, flat, small = map(
        paired, ["base", "strict", "ablation_paired", "flat_paired", "q05_paired"]
    )
    x = records("paired_extensions").set_index("contrast")
    ext = lambda key: [x.loc[key, k] for k in ("delta_pp", "lower_pp", "upper_pp")]
    draws = same([*base.draws, *strict.draws, *abl.draws, *x.draws])
    evo_gain = records("evo_paired").set_index(["reference", "measure"])
    evo_interval = lambda m: [evo_gain.loc[("r0", m), k] for k in ("gain_pp", "low", "high")]
    evo_all = records("evo", "domain=='ALL'").set_index("method")
    evo_part = records("evo", "domain!='ALL' and model!='ALL'")
    evo_auc = evo_part.pivot(index=["domain", "model"], columns="method", values="auc")
    evo_falcon = records("falcon_evo", "domain=='ALL'").set_index("method")
    evo_dual = records("dual_evo", "domain=='ALL'").set_index("method")
    pairs = records("paired_hart", "domain=='ALL' and method=='crc'").set_index(["higher", "lower"])
    pairs_nts = records("paired_hart", "domain=='ALL' and method=='r0'").set_index(["higher", "lower"])
    domain_pairs = records(
        "paired_hart", "domain!='ALL' and higher=='G-edit' and lower=='H-edit'", ["n", "concordance"]
    ).set_index(["domain", "method"])
    edited = ("G-edit", "H-edit")
    gain_pairs = lambda k: [pairs.loc[k, c] for c in ("gain_concordance_pp", "low_pp", "high_pp")]
    two = records("two_factor").set_index(["effect", "measure"])
    weight = records("weighting").set_index(["reference", "endpoint", "weighting"])
    subgroup = lambda s: records("subgroups", f"split=='{s}'")
    branch = subgroup("branch").pivot(index=["subgroup", "task"], columns="method", values="auc")
    branch = 100 * (branch.crc - branch.r0)
    length = subgroup("length").pivot(index=["task", "subgroup"], columns="method", values="auc")
    length_n = subgroup("length").groupby(["task", "subgroup"]).n.agg(same)
    shortest = min(length_n.index.levels[1], key=lambda s: int(s.split("..")[0]))
    longest = max(length_n.index.levels[1], key=lambda s: int(s.split("..")[0]))
    perturbed = subgroup("perturbation").pivot(index="subgroup", columns="method", values="auc")
    perturbed = 100 * (perturbed.crc - perturbed.r0)
    perturbed_n = subgroup("perturbation").groupby("subgroup")[["n", "pos"]].agg(same)
    source = subgroup("generator").pivot(index=["task", "subgroup"], columns="method", values="auc")
    source = 100 * (source.crc - source.r0)
    modal = records("contrasts", "domain=='ALL'")
    modal = {t: modal[modal.task == t].set_index("label").penalty for t in ("version", "Evo")}
    decile = records("deciles", "domain=='ALL'")
    trace_n = lambda split, label: same(decile[(decile.split == split) & (decile.label.astype(str) == label)].n)
    transfer = records("transfer_intervals").set_index(["split", "task", "metric"])
    language = records("languages").set_index(["split", "calibration", "method"])
    language_auc = language.auc.unstack("method")
    essays = records("falcon_negative", "task=='R2'").set_index(["method", "policy", "cohort"])
    unique_essays = records("falcon_unique", "task=='R2'").set_index(["method", "policy", "cohort"])
    risk = records("risk", "part=='test'").set_index(["method", "operation", "task"])
    rates = 100 * risk.groupby(["method", "operation"])[["fpr", "recall"]].mean()
    prefix = records("matched_length", "condition=='same_long'")
    prefix_n = prefix.groupby("task").n.agg(same)
    prefix = prefix.pivot(index=["subgroup", "task"], columns="method", values="auc")
    prefix = prefix.groupby("subgroup").mean()
    cuts = sorted(int(k) for k in prefix.index)
    prefix_gain = 100 * (prefix.crc - prefix.meanstd)
    timing = records("timing_summary").set_index("method")
    norm = records("normalization").set_index("split")
    summary = records("summary").set_index(["method", "policy"])
    probe = records("capped_test_raw", "domain=='ALL'").set_index(["part", "task"])
    probe_flat = records("capped_test_flat", "domain=='ALL' and part=='test'").set_index("task")
    features = records("capped_coef_raw").groupby("task").name.nunique()
    match = "purge=='none' and domain=='ALL' and width==.5 and log_length==-1"
    matched = records("conditioned_raw", match).set_index(["task", "method"])
    matched_flat = records("conditioned_flat", match).set_index(["task", "method"]).concordance
    order_gain = 100 * (matched.concordance.unstack().crc - matched.concordance.unstack().r0)
    q05 = records("q05_summary").set_index("method")
    q05_evo = records("q05_evo", "domain=='ALL'").set_index("method").auc
    held = records("holds")
    held = held.assign(gain=100 * (held.new - held.R0))
    held_mean = held[held.cell.str.endswith("ALL_auc")].groupby("stage").gain.mean()
    held = held.set_index(["cell", "stage"]).gain
    flat_mean = records("flat_macro", "policy=='raw_dev'").set_index("method")
    by_domain = full[full.domain != "ALL"].pivot(index=["task", "domain"], columns="method", values="auc")
    domain_gain = 100 * (by_domain.crc - by_domain.r0)
    f1_change = lambda d: 100 * (cell.f1["crc", "H1", d] - cell.f1["r0", "H1", d])
    upstream = records("upstream_intervals").set_index(["grouping", "policy", "task", "statistic"])
    linked = records("upstream_groups", "grouping=='source'").set_index("split")
    unshared = records(
        "upstream_scores", "grouping=='source' and policy=='excluded' and task=='R2' and domain=='ALL'"
    ).set_index("method")
    ledger = records("extended_provenance", columns=["printed", "author_log", "replay_value"])
    entries = ledger[ledger.distinct_entry]
    others = entries[entries.paper_method != "NTS"]
    half = records("table25").groupby("metric").half_unit.agg(same)
    best = others.groupby(["task", "domain", "metric"]).printed.max()
    wins = sum(cell.loc[("crc", t, d), m] > v + half[m] for (t, d, m), v in best.items())
    method_entries = entries.groupby("paper_method").size()
    fast = entries[(entries.paper_method == "Fast-DetectGPT") & (entries.task == "H2") & (entries.metric == "auc")]
    fast = fast.set_index("domain").printed
    irm = entries[(entries.paper_method == "IRM") & (entries.metric == "f1")].set_index(["task", "domain"]).printed
    corpora = records("corpora").set_index(["corpus", "part"])
    labels = records("labels", "part=='test' and domain=='ALL'").set_index("task")
    label_n = labels.positive + labels.negative
    support = records("hart_support").set_index(["task", "version", "mask"]).n
    overlap = records("overlap").set_index(["key", "unit"])
    roles = records("roles").set_index(["corpus", "phase"]).loc[:, "items"]
    ties = records("ties").set_index("split").loc[["R_test", "H_test"]]
    changed = records("form_input")
    gates = records("decision")
    news = records("display", "task=='H1' and domain=='news' and metric=='auc'").iloc[0]
    rounds = json.loads((ROOT / "protocols" / "selection.json").read_text())["development_table_rows"]
    n_test = norm.n.R_test + norm.n.H_test
    forward = norm.nonnegative.R_test + norm.nonnegative.H_test

    # Abstract and introduction
    say("Abstract", "from 0.831 to 0.877", auc.r0, auc.crc)
    say("Abstract", "stays at 4.5 points", upstream.delta_pp["source", "excluded", "macro", "auc"])
    say("Abstract", "68.5% of families, up from 60.4%",
        100 * pairs.concordance[edited], 100 * pairs_nts.concordance[edited])
    say("Abstract", "AUROC of 0.943 for NTS and 0.927 for MoTaR", evo.r0, evo.crc)
    say("Abstract", "flags 49 of 91", essays.fp["crc", "F1", "TOEFL"], essays.n["crc", "F1", "TOEFL"])
    say("Section 1", "holds 80% of our", 100 * forward / n_test)
    say("Section 1", "mean AUROC of 0.759, against 0.831 for NTS", auc.signed, auc.r0)
    say("Section 1", "7.3-point", 100 * (auc.r0 - auc.signed))
    say("Section 1", "4.55 percentage points (pp), with a paired 95% interval of [4.04, 5.05]",
        *interval(base, "r0", "macro", "auc"))

    # Method
    say("Section 3", "holds for 9,599 of the 12,000 test texts (79.99%)", forward, n_test, 100 * forward / n_test)
    say("Section 3", "at most 0.0033 on any", max(norm.meanstd_max.R_test, norm.meanstd_max.H_test))

    # Setup
    say("Section 4", "Each domain pools 500 texts on RAID, 1,000 on L3 and L1, and 2,000 on L2",
        *[same(cell.n["crc"].drop("ALL", level="domain")[list(t)]) for t in (["R2"], ["H3", "H1"], ["H2"])])
    say("Section 4", "contributes 4,000 English test texts from eight domains and eleven generators",
        corpora.n["R", "test"], len(by_domain.loc["R2"]), len(source.loc["R2"]))
    say("Section 4", "only 162 of its 2,000 machine", perturbed_n.pos["none"], perturbed_n.pos.sum())
    say("Section 4", "contributes 2,000 test families from four domains",
        corpora.families["H", "test"], len(by_domain.loc["H2"]))
    say("Section 4", "labels all 8,000 texts and the other two label 4,000 each",
        label_n.H2, same([label_n.H3, label_n.H1]))
    say("Section 4", "we removed 47 RAID texts", overlap.overlapping_rows["base", "R_dev"])
    say("Section 4", "chosen on 7,089 texts over 13 adaptive rounds, the last with 99 configurations",
        roles.R["design"] + roles.H["design"], len(rounds), rounds[max(rounds)])
    say("Section 4", "groups of 2,422 and 2,442 texts",
        *[roles.R[k] + roles.H[k] for k in ("select", "confirm")])
    say("Section 4", "reproduces all 42 values", entries[entries.paper_method == "NTS"].replay_matches_print.sum())
    say("Section 4", "from 4,096 paired bootstrap draws", draws)

    # Results
    drafts = records("hart_histogram").groupby(["method", "label"])["count"].sum()
    say("HART composition", "four HART drafts (2,000 texts each)", drafts.index.unique("label").size, same(drafts))
    say("HART composition", "L3 and L1 each include 4,000 of the 8,000 texts", same([label_n.H3, label_n.H1]), label_n.H2)
    say("Section 5", "four HART drafts (2,000 texts each) and for EvoBench (1,200 machine and 1,200 human texts)",
        len(modal["version"]), same(trace_n("H_test", k) for k in modal["version"].index),
        trace_n("E_all", "1"), trace_n("E_all", "0"))
    say("Section 5", "from 0.831 for NTS to 0.877", auc.r0, auc.crc)
    say("Section 5", "paired gain is 4.55 pp [4.04, 5.05]", *interval(base, "r0", "macro", "auc"))
    say("Section 5", "F1 gains 4.04 pp [3.47, 4.61]", *interval(base, "r0", "macro", "f1"))
    say("Section 5", "at 6.60 pp [5.93, 7.31]", *interval(base, "r0", "H2", "auc"))
    say("Section 5", "4.48 pp [3.99, 4.98]",
        *[weight.loc[("r0", "auc", "corpus"), k] for k in ("gap_pp", "low", "high")])
    say("Section 5", "changes it by 0.03 pp",
        base.delta_pp["r0", "macro", "auc"] - base.delta_pp["eq7", "macro", "auc"])
    say("Section 5", "by 1.1 to 7.1 pp", domain_gain.min(), domain_gain.max())
    say("Section 5", "Writing -0.4 pp, News -0.7 pp", f1_change("writing"), f1_change("news"))
    say("Section 5", "splits share 892 sources", same(linked.shared))
    say("Section 5", "their 1,034 development and 1,045 test texts", linked.overlap.R_dev, linked.overlap.R_test)
    say("Section 5", "is then 4.49 pp [3.99, 5.01], and in mean F1 3.96 pp [3.39, 4.52]",
        *interval(upstream, "source", "excluded", "macro", "auc"),
        *interval(upstream, "source", "excluded", "macro", "f1"))
    dual = paired("dual_paired")
    say("Section 5", "4.71 pp [3.64, 5.81]", *interval(dual, "binoculars", "H3", "auc"))
    say("Section 5", "1.85 pp [0.79, 2.93]", *interval(dual, "binoculars", "H3", "f1"))
    say("Section 5", "423 ms for MoTaR and 418 ms for NTS", *timing.median_ms[["crc","r0"]])
    say("Section 5", "among 2,000 HART families", same(pairs.n))
    say("Section 5", "Each domain has 500 families", same(domain_pairs.n))
    say("Section 5", "every text, reaches 0.759", auc.signed)
    say("Section 5", "gains 7.26 pp [6.60, 7.96]", *ext("reflection_stable_minus_signed_macro"))
    say("Section 5", "and 11.99 pp [10.98, 12.99] on L2", *ext("reflection_stable_minus_signed_H2"))
    say("Section 5", "soft maximum add 0.98 pp", two.delta_pp["base_change", "auc"])
    say("Section 5", "adds 2.19 pp and the tail term 1.39 pp", two.delta_pp["mode", "auc"], two.delta_pp["tail", "auc"])
    say("Section 5", "costs 1.75 pp [1.44, 2.05]", *interval(abl, "no_mode", "macro", "auc"))
    say("Section 5", "costs 0.95 pp [0.71, 1.19]", *interval(abl, "no_tail", "macro", "auc"))
    say("Section 5", "adds 1.96 pp on RAID and 1.71 pp on L3",
        abl.delta_pp["no_tail", "R2", "auc"], abl.delta_pp["no_tail", "H3", "auc"])
    without = [abl.delta_pp["no_mode", t, "auc"] for t in TASKS]
    say("Section 5", "between 0.62 and 3.31 pp on the four tasks", min(without), max(without), len(without))
    say("Appendix C", "by itself reaches 0.813, and adding it to NTS reaches 0.848, which is 2.84 pp [2.46, 3.23]",
        auc.support_only, auc.nts_support, *interval(abl, "nts_support", "macro", "auc"))
    say("Appendix C", "mean AUROC to 0.791", auc.weight_nts)
    say("Appendix C", "is 11.7 pp on RAID, 14.7 on L3, 8.8 on L2 and 7.6 on L1", *[branch["negative", t] for t in TASKS])
    say("Appendix C", "it is 2.6, 3.5, 5.3 and 1.6 pp", *[branch["nonnegative", t] for t in TASKS])
    say("Section 5", "is 0.015 for unedited and -0.036 for edited machine drafts, and -0.004 and 0.007",
        *modal["version"][["G", "G-edit", "H", "H-edit"]])
    say("Section 5", "in 68.45% of families, against 60.40% for NTS, a gain of 8.05 pp [6.20, 10.05]",
        100 * pairs.concordance[edited], 100 * pairs_nts.concordance[edited], *gain_pairs(edited))
    say("Section 5", "orders only 46.8% of essay families", 100 * domain_pairs.concordance["essay", "crc"])
    say("Section 5", "is -1.35 pp [-3.30, 0.60]", *gain_pairs(("H-edit", "H")))
    say("Appendix D", "Its eight files pair human texts with unedited output of four generators",
        len(evo_auc), len(evo_auc.index.unique("model")))
    say("Section 5", "weighted mean of 0.053 against -0.005", modal["Evo"]["1"], modal["Evo"]["0"])
    say("Section 5", "reaches 0.927 AUROC, below NTS at 0.943 (-1.59 pp [-2.27, -0.96]) "
        "and Binoculars at 0.969",
        evo.crc, evo.r0, *evo_interval("auc"), evo_dual.auc.binoculars)
    # The archive uses full minus ablated. For the gain on removal, reverse the interval.
    full_minus_ablated, lo, hi = ext("Evo_AUROC_crc_minus_no_mode")
    say("Section 5", "Removing the modal term raises AUROC by 1.73 pp [1.26, 2.32]",
        -full_minus_ablated, -hi, -lo)
    say("Section 5", "Removing the tail term lowers it by 1.55 pp [1.01, 2.10]", *ext("Evo_AUROC_crc_minus_no_tail"))
    say("Table 26", "logistic regression on 15 formatting features", same(features))
    say("Section 5", "reaches 0.959 AUROC on L1", probe.auc["test", "H1"])
    say("Section 5", "orders 3.4 to 5.0 pp more", order_gain[["R2", "H3", "H2"]].min(), order_gain[["R2", "H3", "H2"]].max())
    say("Section 5", "only 2.6% of pairs match, and NTS orders 0.9 pp more",
        100 * matched.retention["H1", "crc"], -order_gain["H1"])
    say("Section 5", "mean AUROC gain is 4.64 pp [4.13, 5.15]", *interval(flat, "r0", "macro", "auc"))
    say("Appendix C", "On the 9,127 texts with at least 256 scored positions, the gain is 0.31 pp when both scores "
        "read 64 positions, 0.85 pp at 128 and 3.32 pp at 256",
        prefix_n.R2 + prefix_n.H2, cuts[-1], prefix_gain[cuts[0]], cuts[0],
        prefix_gain[cuts[1]], cuts[1], prefix_gain[cuts[2]], cuts[2])
    short = records("subgroups", "split=='length' and task=='H1'").query("subgroup==@shortest")
    say("Appendix C", "On the 110 L1 texts with fewer than 128 positions (53 positive and 57 negative), "
        "the AUROC is 0.462 for MoTaR and 0.513 for NTS",
        length_n["H1", shortest], int(shortest.split("..")[1]) + 1, same(short.pos), same(short.neg),
        length.crc["H1", shortest], length.r0["H1", shortest])
    say("Section 5", "Among the twelve perturbation groups in RAID, the AUROC of MoTaR is higher than that of NTS in ten",
        len(perturbed), int((perturbed > 0).sum()))
    say("Section 5", "homoglyphs (-1.7 pp) and zero-width spaces (-0.2 pp)", perturbed.homoglyph, perturbed.zero_width_space)
    say("Section 5", "gains 1.43 pp [0.75, 2.09]", *interval(transfer, "news_nonEnglish", "macro", "auc"))
    lost = interval(transfer, "news_nonEnglish", "macro", "f1")
    say("Section 5", "loses 1.19 pp [-1.94, -0.45]", -lost[0], *lost[1:])
    say("Section 5", "The 91 TOEFL and 88 US school essays",
        same(essays.n.xs("TOEFL", level="cohort")), same(essays.n.xs("Hewlett", level="cohort")))
    say("Section 5", "rate is 30.9% for NTS and 21.8% for MoTaR, but on L3 it is 18.9% and 20.3%",
        100 * fpr.r0, 100 * fpr.crc, 100 * pool["fpr"].H3.r0, 100 * pool["fpr"].H3.crc)
    say("Section 5", "recall is 52.6% for NTS and 58.7% for MoTaR, at test rates of 5.0% and 5.1%",
        rates.recall["r0", "DEV05"], rates.recall["crc", "DEV05"], rates.fpr["r0", "DEV05"], rates.fpr["crc", "DEV05"])
    say("Section 5", "58.85% of positives and MoTaR 58.40%", 100 * risk.recall["r0", "DEV05", "H3"], 100 * risk.recall["crc", "DEV05", "H3"])
    say("Section 5", "flags 49 of 91 TOEFL essays and 1 of 88 US",
        *[essays.loc[("crc", "F1", c), k] for c in ("TOEFL", "Hewlett") for k in ("fp", "n")])
    say("Section 5", "still flags 14 TOEFL essays, against 9 for NTS",
        *[essays.fp[m, "DEV05", "TOEFL"] for m in ("crc", "r0")])
    say("Section 6", "from 0.831 to 0.877", auc.r0, auc.crc)

    # Appendix A
    say("Appendix A", "1.064 for RAID and 1.052 for HART", norm.mean_ratio.R_test, norm.mean_ratio.H_test)
    say("Appendix A", "count of 9,599 forward texts (3,143 on RAID and 6,456 on HART)",
        forward, norm.nonnegative.R_test, norm.nonnegative.H_test)
    say("Appendix A", "most 0.0033 on RAID and 0.0030 on HART", norm.meanstd_max.R_test, norm.meanstd_max.H_test)
    say("Appendix A", "mean AUROC is 0.8313 for both", same([round(auc.r0, 4), round(auc.meanstd, 4)]))
    say("Appendix A", "active at 5 of the 4,406,987 scored test positions", ties.floor.sum(), ties.n.sum())
    say("Appendix A", "366,420 of 4,406,987 observed tokens", ties.ties.sum(), ties.n.sum())
    say("Appendix A", "mean AUROC from 0.876795 to 0.876803. Both round to 0.8768",
        auc.crc, auc.no_ties_mid, same([round(auc.crc, 4), round(auc.no_ties_mid, 4)]))

    # Appendix B
    say("Appendix B", "affects 1,035 RAID and 2,233 HART test texts",
        corpora.truncated["R", "test"], corpora.truncated["H", "test"])
    say("Appendix B", "L3 positives are the 2,000 M texts, and the negatives are 664 H, 636 H-edit and 700 M-edit",
        support["H3", "G", 1], support["H3", "H", 0], support["H3", "H-edit", 0], support["H3", "G-edit", 0])
    say("Appendix B", "L1 negatives are the 2,000 H texts, and the positives are 676 M, 668 H-edit and 656 M-edit",
        support["H1", "H", 0], support["H1", "G", 1], support["H1", "H-edit", 1], support["H1", "G-edit", 1])
    say("Appendix B", "gives 3,985 RAID and 1,999 HART groups in development and 3,979 and 2,000 in test",
        *[overlap.num_groups["base", k] for k in ("R_dev", "H_dev", "R_test", "H_test")])
    say("Appendix B", "Under this rule 47 RAID development texts and 44 test texts",
        overlap.overlapping_rows["base", "R_dev"], overlap.overlapping_rows["base", "R_test"])
    say("Appendix B", "mean AUROCs at 0.877 for MoTaR and 0.831 for NTS",
        summary.auc["crc", "purge_both"], summary.auc["r0", "purge_both"])
    say("Appendix B", "matched all 8,000 RAID texts", linked.n.sum())
    say("Appendix B", "come from 3,479 sources and the test texts from 3,460, and 892 sources",
        linked.groups.R_dev, linked.groups.R_test, same(linked.shared))
    say("Appendix B", "supply 1,034 development and 1,045", linked.overlap.R_dev, linked.overlap.R_test)
    say("Appendix B", "remaining 2,966 RAID development texts", linked.n.R_dev - linked.overlap.R_dev)
    say("Appendix B", "remaining 2,955 RAID test texts the AUROC is 0.903 for MoTaR and 0.862 for NTS, and F1 is 0.819 and 0.786",
        same(unshared.n), unshared.auc.crc, unshared.auc.r0, unshared.f1.crc, unshared.f1.r0)
    say("Appendix B", "its own 4,096 draws", same(upstream.draws))
    say("Appendix B", "interval of [4.045, 5.051] pp for the primary gain, against [4.042, 5.051]",
        *interval(upstream, "source", "full", "macro", "auc")[1:], *interval(base, "r0", "macro", "auc")[1:])
    say("Appendix B", "groups gives [4.01, 5.05]", *interval(strict, "r0", "macro", "auc")[1:])
    say("Appendix B", "discards 1,068 RAID and 2,000 HART test texts",
        overlap.overlapping_rows["strict", "R_test"], overlap.overlapping_rows["strict", "H_test"])
    say("Appendix B", "a gain of 4.20 pp", 100 * (summary.auc["crc", "title_both"] - summary.auc["r0", "title_both"]))
    say("Appendix B", "removing the 47 matching texts", overlap.overlapping_rows["base", "R_dev"])
    say("Appendix B", "(2,393 RAID and 4,696 HART texts) served design, fold 3 (782 and 1,640) selection, "
        "and fold 4 (778 and 1,664)", *[roles[c, k] for k in ("design", "select", "confirm") for c in "RH"])
    say("Appendix B", "ran in 13 rounds whose logs hold 2,718 result rows", len(rounds), sum(rounds.values()))
    say("Appendix B", "last round held 99 configurations", rounds[max(rounds)])
    say("Appendix B", "by 3.96 pp on fold 3", held_mean.selection)
    say("Appendix B", "Wikipedia (-1.97 pp) and poetry (-1.28 pp)", held["R2_wiki_auc", "selection"], held["R2_poetry_auc", "selection"])
    say("Appendix B", "5.36 pp on fold 4", held_mean.confirmation)
    say("Appendix B", "improved all 25 entries", same(gates.n25))
    say("Appendix B", "primary draws use seed 776041", x.seed["reflection_stable_minus_signed_macro"])
    say("Appendix B", "HART families (seed 8762)", x.seed["edited_draft_crc_minus_r0_ALL"])
    say("Appendix B", "1,132 groups that share a source or an input (seed 776043)",
        evo_gain.groups["r0", "auc"], x.seed["Evo_AUROC_crc_minus_r0"])

    # Appendix C
    say("Table 9", "NTS run is 0.7265", news.r0)
    say("Table 9", "their evaluation code rounds to 0.726", news.printed)
    say("Appendix C", "Among the 20 domain F1 values", len(by_domain))
    say("Appendix C", "evaluate eight zero-shot detectors", len(method_entries))
    say("Appendix C", "print 400 values for them, or 336 distinct entries", len(ledger), len(entries))
    say("Appendix C", "how many of its 42 distinct entries", same(method_entries))
    say("Appendix C", "released log-rank matches 29 of 42",
        entries[entries.paper_method == "LRR"].native_matches_log.sum(), method_entries.LRR)
    say("Appendix C", "release does, matches all 42", entries[entries.paper_method == "LRR"].replay_matches_log.sum())
    say("Appendix C", "logs in 336 of 336 entries and with the printed tables in 292",
        entries.replay_matches_log.sum(), len(entries), entries.replay_matches_print.sum())
    say("Appendix C", "for arXiv and News (0.688 and 0.717)", fast.arxiv, fast.news)
    say("Appendix C", "exceeds the best printed value of the seven baselines in 41 of 42",
        others.paper_method.nunique(), wins, len(best))
    say("Appendix C", "IRM is printed at 0.70", irm["H1", "news"])
    say("Appendix C", "=2.19 pp [1.81, 2.56], and the tail share is 1.39 pp [1.13, 1.64]",
        *interval(two, "mode", "auc"), *interval(two, "tail", "auc"))
    say("Appendix C", "is -0.87 pp [-1.09, -0.65]", *interval(two, "interaction", "auc"))
    say("Appendix C", "gives 0.8771", auc.ridge_half)
    say("Appendix C", "gives 0.8770", auc.information)
    say("Appendix C", "above the locked 0.8768", auc.crc)
    say("Appendix C", "except tail order 1, which gives 0.8688, a drop of 0.80 pp", 1, auc.order1, 100 * (auc.crc - auc.order1))
    say("Appendix C", "from 4.25% on L3 to 5.70% on L1", 100 * risk.fpr["crc", "DEV05", "H3"], 100 * risk.fpr["crc", "DEV05", "H1"])
    say("Appendix C", "mean F1 of 0.788 for MoTaR and 0.748 for NTS", summary.f1["crc", "rtransfer"], summary.f1["r0", "rtransfer"])
    say("Appendix C", "in 15 of the 16 groups", int((length.crc > length.r0).sum()), len(length))
    say("Appendix C", "shortest L1 group, with 110 texts", length_n["H1", shortest])
    say("Appendix C", "allows at most 511 positions", int(longest))
    say("Appendix C", "On the 2,807 RAID and 6,320 HART texts with at least 256 positions, MoTaR reaches 0.687, 0.790 and "
        "0.865 at 64, 128 and 256 positions, against 0.684, 0.781 and 0.832",
        prefix_n.R2, prefix_n.H2, cuts[-1], *prefix.crc[cuts], *cuts, *prefix.meanstd[cuts])
    say("Appendix C", "(296 to 370 texts each)", perturbed_n.n.min(), perturbed_n.n.max())
    say("Appendix C", "in ten of twelve groups and reaches 10.3 pp for synonym",
        int((perturbed > 0).sum()), len(perturbed), perturbed.synonym)
    synonym = records("subgroups", "split=='perturbation' and subgroup=='synonym'").set_index("method")
    say("Section 5", "synonym replacement, where its AUROC of 0.704", synonym.auc.crc)
    say("Appendix C", "from 0.600 to 0.704 on 352 texts", synonym.auc.r0, synonym.auc.crc, same(synonym.n))
    say("Appendix C", "-1.7 pp for homoglyphs and -0.2 pp for zero-width spaces", perturbed.homoglyph, perturbed.zero_width_space)
    say("Appendix C", "on nine of eleven RAID generators and on all six generators of L2",
        int((source["R2"] > 0).sum()), len(source["R2"]), int((source["H2"] > 0).sum()))
    say("Appendix C", "Cohere Chat (-1.2 pp) and GPT-3 (-0.01 pp)", source["R2", "cohere-chat"], source["R2", "gpt3"])

    # Appendix D, then computation (Appendix B.5)
    say("Appendix D", "The 2,400 EvoBench texts", same(evo_all.n))
    say("Appendix D", "NTS in AUROC for seven of eight generator", int((evo_auc.crc < evo_auc.r0).sum()), len(evo_auc))
    say("Appendix D", "detects 77 fewer machine texts than NTS (1,036 against 1,113 of 1,200)",
        evo_all.tp.r0 - evo_all.tp.crc, evo_all.tp.crc, evo_all.tp.r0, same(evo_all.positive))
    say("Appendix D", "raises 80 fewer false alarms (190 against 270 of 1,200, or 15.8% against 22.5%)",
        evo_all.fp.r0 - evo_all.fp.crc, evo_all.fp.crc, evo_all.fp.r0, same(evo_all.n - evo_all.positive),
        100 * evo_falcon.fpr.crc, 100 * evo_falcon.fpr.r0)
    say("Appendix D", "The pooled F1 difference is -0.77 pp [-2.06, 0.48]", *evo_interval("f1"))
    say("Table 22", "contributes 150 human and 150 machine texts",
        same(evo_part.n - evo_part.positive), same(evo_part.positive))
    say("Appendix D", "(3,928 for RAID) and cut like the detector inputs. Its 15 features", probe.calibration_n["test", "R2"], same(features))
    say("Appendix D", "draw on 961 positive and 1,595 negative", matched.pos_used["H1", "crc"], matched.neg_used["H1", "crc"])
    say("Appendix D", "probe reaches 0.625", same(probe.auc["Evo"]))
    say("Appendix D", "changes 21,263 of the 24,000 inputs. The probe loses 19 pp on RAID",
        changed.different_prefix.sum(), changed.documents.sum(), 100 * (probe.auc["test", "R2"] - probe_flat.auc.R2))
    say("Appendix D", "F1 is 0.805 for MoTaR and 0.764", flat_mean.f1.crc, flat_mean.f1.r0)
    say("Appendix D", "orders 0.742 correctly and NTS 0.746, against 0.726 and 0.735 before", matched_flat["H1", "crc"], matched_flat["H1", "r0"],
        matched.concordance["H1", "crc"], matched.concordance["H1", "r0"])
    say("Appendix D", "families and 2,000 texts", same(language.n.xs("H2", level="calibration")))
    say("Appendix D", "higher AUROC in nine of twelve cells", int((language_auc.crc > language_auc.r0).sum()), len(language_auc))
    printed_news = pd.read_csv(ROOT / "protocols" / "published_languages.csv").set_index(["detector", "level", "language"]).auroc
    say("Appendix D", "On French L1 its 0.728 is also below the published values of Fast-DetectGPT (0.750) and Binoculars (0.747)",
        language_auc.crc["X_fr", "H1"], printed_news["Fast-DetectGPT", 1, "fr"], printed_news["Binoculars", 1, "fr"])
    say("Appendix D", "falls from 0.408 to 0.281", language.f1["X_ar", "H3", "r0"], language.f1["X_ar", "H3", "crc"])
    say("Appendix D", "falls to 0.641 for NTS and 0.730 for MoTaR", q05.auc.r0, q05.auc.crc)
    say("Appendix D", "The gain is 8.90 pp [8.09, 9.74]", *interval(small, "r0", "macro", "auc"))
    say("Appendix D", "(0.614 versus 0.570 AUROC)", q05_evo.crc,q05_evo.r0)
    ef = records("q05_evo", "domain=='ALL'").set_index("method").f1
    say("Appendix D", "(0.587 versus 0.606)",ef.crc, ef.r0)
    say("Appendix D", "flags 60.7%", 100 * q05.fpr.crc)
    say("Appendix D", "flags 49 and 14 of 90", *[unique_essays.fp["crc", k, "TOEFL-distinct"] for k in ("F1", "DEV05")],
        same(unique_essays.n.xs("TOEFL-distinct", level="cohort")))
    say("Appendix B", "72 development texts per corpus (median 352 positions)",
        same(timing.n_texts) / corpora.index.unique("corpus").size, same(timing.median_length))
    say("Appendix B", "Across 288 timings per score", same(timing.n_runs))
    say("Appendix B", "541 ms for NTS and 542 ms for MoTaR", *timing.p95_ms[["r0", "crc"]])
    say("Appendix B", "13.4 and 13.1 GiB", *timing.peak_mib[["r0", "crc"]] / 1024)

    # The published rows and new reductions have different sources, even when they round alike.
    def published(name):
        return records(name + "_reference", root=ROOT / "protocols")

    limits = published("threshold").set_index("method").loc["NTS"].drop("sd")
    forest = published("supervised").set_index("method").loc["TS-RF"]
    gains = records("signed_margins").set_index(["task", "method"])
    original = published("margin").set_index("method").average
    condition = records("raid_conditions").set_index(["factor", "group", "method"]).auc
    say("Appendix C", "forest reaches 0.928 on RAID and 0.924 on HART L2, compared with 0.899 and 0.860",
        forest.raid_auc, forest.hart_auc, pool["auc"].R2.crc, pool["auc"].H2.crc)
    say("Appendix C", "probe falls from 0.826 to 0.637", probe.auc["test", "R2"], probe_flat.auc.R2)
    say("Appendix C", "three-slope means of 0.344 and 0.340 for NTS",
        gains.average["R2", "r0"], original.r0)
    say("Appendix C", "Our MoTaR mean is 0.387", gains.average["R2", "crc"])
    say("Appendix C", "the means for Binoculars and MoTaR are 0.278 and 0.313",
        gains.average["H1", "binoculars"], gains.average["H1", "crc"])
    say("Appendix C", "Binoculars and Fast-DetectGPT reach 0.822 and 0.826",
        condition["attack", "synonym", "binoculars"], condition["attack", "synonym", "fast"])
    say("Appendix C", "MoTaR gains 3.3 pp on greedy decoding and 5.4 pp on sampling",
        *[100 * (condition["decoding", g, "crc"] - condition["decoding", g, "r0"])
          for g in ("greedy", "sampling")])
    say("Appendix C", "Binoculars leads MoTaR 0.929 to 0.906. With the penalty, the order reverses, 0.607 to 0.887",
        *[condition["repetition_penalty", g, m] for g in ("no", "yes") for m in ("binoculars", "crc")])
    say("Appendix C", "On RAID paraphrases MoTaR reaches 0.797 and NTS 0.756",
        condition["attack", "paraphrase", "crc"], condition["attack", "paraphrase", "r0"])
    attack = published("paraphraser").set_index("method").loc["r0"]
    say("Appendix C", "published NTS score is 0.800 overall, 0.679 on poetry and 0.837 on recipes",
        attack.pooled, attack.poetry, attack.recipes)
    say("Appendix D", "Fast-DetectGPT reaches 0.968 and Binoculars 0.969",
        evo_dual.auc.fast, evo_dual.auc.binoculars)
    say("Appendix D", "range from 0.041 to 0.092", limits.min(), limits.max())
    say("Appendix D", "RAID thresholds of 0.05781 for NTS and 0.03137 for MoTaR",
        gains.cut["R2", "r0"], gains.cut["R2", "crc"])
    gem = "domain=='writing' and model=='gemini-1.5-flash-latest'"
    fal = records("falcon_evo", gem).set_index("method")
    small_gem = records("q05_evo", gem).set_index("method")
    say("Appendix D", "higher F1, 0.913 against 0.897", fal.f1.crc, fal.f1.r0)
    chat = records("falcon_evo", "domain=='xsum' and model=='chatgpt-4o-latest'").set_index("method")
    say("Appendix D", "The change in F1 there is -6.00 pp", 100 * (chat.f1.crc - chat.f1.r0))
    temp = published("temperature")
    best = temp.loc[temp.auroc.idxmax()]
    say("Appendix D", "range from 0.963 to 0.982, with the maximum at (0.75,1.35)",
        temp.auroc.min(), best.auroc, best.low, best.high)
    proxy = published("surrogate").set_index("model").auroc
    say("Appendix D", "matches the reported 0.980", same([
        round(fal.auc.r0, 3), proxy["Falcon 7B"], temp.query("low == .70 and high == 1.4").auroc.item()]))
    say("Appendix D", "Across six models on Gemini Writing, NTS spans 0.731 to 0.980",
        len(proxy), proxy.min(), proxy.max())
    say("Appendix D", "on the same 300 texts, AUROC falls to 0.506 for NTS and 0.571 for MoTaR",
        same([*small_gem.n, *fal.n]), small_gem.auc.r0, small_gem.auc.crc)
    say("Appendix D", "AUROC +1.91 pp, F1 +0.18 pp", transfer.delta_pp["X_zh", "H1", "auc"],
        transfer.delta_pp["X_zh", "H1", "f1"])
    say("Appendix D", "Mean F1 rises from 0.667 to 0.697", q05.f1.r0, q05.f1.crc)
    say("Appendix D", "MoTaR flags four fewer essays than NTS with Falcon. Under the cap it flags five more",
        essays.fp["r0", "F1", "TOEFL"] - essays.fp["crc", "F1", "TOEFL"],
        essays.fp["crc", "DEV05", "TOEFL"] - essays.fp["r0", "DEV05", "TOEFL"])
    say("Table 22", "We resample 1,132 source groups", same(transfer.loc["E_all"].groups))
    say("Table 30", "499 bootstrap groups for French and 500 for each other language",
        same(transfer.loc["X_fr"].groups),
        same(transfer.loc[["X_ar", "X_es", "X_zh"]].groups))
    return out, added


def main():
    claims, bad = collect()
    bad = bad + problems(claims)
    if "-v" in sys.argv[1:]:
        for place, statement, _ in claims:
            print(place, "|", statement)
    print(*bad, sep="\n", end="\n" if bad else "")
    total = sum(len(values) for _, _, values in claims)
    print(f"{len(claims)} selected statements, {total} values, {len(bad)} problems")
    return len(bad)


if __name__ == "__main__":
    sys.exit(bool(main()))
