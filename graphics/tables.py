"""Write every LaTeX table from the released aggregates."""
from pathlib import Path
import os
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MOTAR_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("MOTAR_TABLES", HERE.parent / "build" / "tables"))
OUT.mkdir(parents=True, exist_ok=True)
T = ["R2", "H3", "H2", "H1"]
TASK = {"R2": "RAID", "H3": "HART L3", "H2": "HART L2", "H1": "HART L1"}


def g(name):
    return pd.read_csv(DATA / f"{name}.csv")


def f(x, k=3):
    return f"{x:.{k}f}"


def half_up(x, k=1):
    """Exact decimal rounding for values that are multiples of 0.05."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(round(float(x), 8))).quantize(Decimal(1).scaleb(-k), ROUND_HALF_UP))


def pp(x, k=1):
    s = f"{x:+.{k}f}"
    return s.replace("-", "$-$").replace("+", "$+$") if float(s) else f(0, k)


def ci(lo, hi, k=1):
    return "[" + f"{lo:.{k}f}, {hi:.{k}f}".replace("-", "$-$") + "]"


def r(*c):
    return " & ".join(map(str, c)) + r" \\"


def write(name, cols, lines, sep="2.5pt"):
    body = [r"\centering\tablefont\setlength{\tabcolsep}{%s}" % sep,
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}%s@{}}" % cols, r"\toprule", *lines, r"\bottomrule", r"\end{tabular*}"]
    (OUT / f"{name}.tex").write_text("\n".join(body) + "\n")


def mc(n, s, a="c"):
    return r"\multicolumn{%d}{%s}{%s}" % (n, a, s)


MID = r"\midrule"


def head(n, text):
    """Name of a block of rows, across the table."""
    return mc(n, r"\emph{%s}" % text, "@{}l") + r" \\"


ALL = pd.concat([g("all").query("policy=='full'"), g("dual_operating").query("policy=='full'"),
                 g("native_controls"), g("lrr_bf16")])
X = ALL.set_index(["method", "task", "domain"]).sort_index()
P = ALL[ALL.domain == "ALL"].set_index(["method", "task"])
LED = g("extended_provenance"); LED = LED[LED.distinct_entry]

# --- main comparison -------------------------------------------------------------------------
rows = [("entropy_native", r"Entropy \citep{gehrmann2019gltr}"), ("logp_native", r"LogPPL \citep{ma2026nts}"), ("rank_native", r"Log-Rank \citep{mitchell2023detect}"),
        ("lrr_bf16", r"LRR$^\ddagger$ \citep{su2023detectllm}"), ("irm", r"IRM$^\dagger$ \citep{liu2025irm}"), ("fast", r"Fast-DetectGPT$^\dagger$ \citep{bao2024fast}"),
        ("binoculars", r"Binoculars$^\dagger$ \citep{hans2024bino}"), ("temp07", r"TempTest \citep{kempton2025temp}"), ("fastsame", r"Fast-DetectGPT, one model"),
        ("r0", r"NTS \citep{ma2026nts}"), ("eq7", r"NTS, joint scale"), ("crc", r"MoTaR (ours)")]
vals = {m: [P.loc[(m, t), k] for t in T for k in ("auc", "f1")] for m, _ in rows}
for m in vals:
    vals[m] += [sum(vals[m][0:8:2]) / 4, sum(vals[m][1:8:2]) / 4]
best = [max(v[i] for v in vals.values()) for i in range(10)]
L = [r("", *[mc(2, TASK.get(t, t)) for t in T + ["Mean"]]),
     "".join(r"\cmidrule(lr){%d-%d}" % (i, i + 1) for i in range(2, 11, 2)), r("Detector", *["AUC", "F1"] * 5)]
BLOCK = {"entropy_native": r"Zero-shot baselines of \citet{ma2026nts}, rerun", "temp07": "Further one-model controls", "r0": "Temperature sensitivity, rerun"}
for m, lab in rows:
    if m in BLOCK or m == "crc":
        L.append(MID)
    if m in BLOCK:
        L.append(head(11, BLOCK[m]))
    L.append(r(lab, *[(r"\textbf{%s}" if v == b else "%s") % f(v) for v, b in zip(vals[m], best)]))
gain = [100 * (a - b) for a, b in zip(vals["crc"], vals["r0"])]
L.append(r("Gain over NTS (pp)", *[pp(v, 2) for v in gain]))
GUTTER = r"@{\extracolsep{\fill}}r@{\extracolsep{0pt}\hspace{3pt}}r"          # tight inside a task, open between tasks
write("main", "l" + GUTTER * 5, L, "0pt")

# --- construction ----------------------------------------------------------------------------
E = g("evo_mechanism").query("domain=='ALL'").set_index("method").auc
L = [r("Score", "RAID", "L3", "L2", "L1", "Mean", "Evo"), MID]
for m, lab in [("signed", "Logit only"), ("r0", "NTS"), ("dual_only", "Merged"), ("no_mode", "~with tail"), ("no_tail", "~with mode"), ("crc", "~with both")]:
    if m == "dual_only":
        L.append(MID)
    a = [P.loc[(m, t), "auc"] for t in T]
    L.append(r(lab, *[f(v) for v in a], f(sum(a) / 4), f(E[m])))
write("construction", r"lrrrrr@{\hspace{6pt}}r", L, "0pt")

# --- within-family ordering ------------------------------------------------------------------
H = g("paired_hart").set_index(["domain", "higher", "lower", "method"])
PX = g("paired_extensions").set_index("contrast")
N = {"G": "M", "G-edit": "M-edit", "H": "H", "H-edit": "H-edit"}
L = [r("Expected order", "NTS", "MoTaR", "Gain", r"95\% interval"), MID, head(5, "Machine draft above human draft")]
for i, (a, b) in enumerate([("G", "H"), ("G", "H-edit"), ("G-edit", "H"), ("G-edit", "H-edit"), ("G", "G-edit"), ("H-edit", "H")]):
    if i == 4:
        L += [MID, head(5, "Same drafter")]
    q, o = H.loc[("ALL", a, b, "crc")], H.loc[("ALL", a, b, "r0")]
    L.append(r(f"~~{N[a]} $>$ {N[b]}", *[f(half_up(100 * v.concordance), 1) for v in (o, q)], pp(half_up(q.gain_concordance_pp)), ci(half_up(q.low_pp), half_up(q.high_pp))))
L += [MID, head(5, r"M-edit $>$ H-edit, by domain")]
for d, lab in [("arxiv", "arXiv"), ("writing", "Writing"), ("news", "News"), ("essay", "Essay")]:
    q, o = H.loc[(d, "G-edit", "H-edit", "crc")], H.loc[(d, "G-edit", "H-edit", "r0")]; e = PX.loc["edited_draft_crc_minus_r0_" + d]
    assert abs(e.delta_pp - 100 * (q.concordance - o.concordance)) < 1e-9
    L.append(r("~~" + lab, f(100 * o.concordance, 1), f(100 * q.concordance, 1), pp(e.delta_pp), ci(e.lower_pp, e.upper_pp)))
write("ordering", "lrrrr", L, "0pt")

# --- surface matching ------------------------------------------------------------------------
c = g("conditioned_raw").query("purge=='none' and domain=='ALL'").set_index(["task", "method", "width", "log_length"]).sort_index()
s = g("capped_test_raw").query("part=='test' and domain=='ALL'").set_index("task").auc
L = [r("", "Probe,", mc(3, "Matched pairs")), r"\cmidrule(l){3-5}", r("Task", "all texts", r"Kept (\%)", "NTS", "MoTaR"), MID]
for t in T:
    L.append(r(TASK[t], f(s[t]), f(100 * c.loc[(t, "crc", .5, -1)].retention, 1), f(c.loc[(t, "r0", .5, -1)].concordance), f(c.loc[(t, "crc", .5, -1)].concordance)))
write("surface", "lrrrr", L)

# ================================ appendix ====================================================
b = g("base").query("reference=='r0'").set_index(["task", "statistic"])
L = [r("Task", "AUROC gain", "F1 gain"), MID]
for t in T + ["macro"]:
    if t == "macro":
        L.append(MID)
    L.append(r(TASK.get(t, "Mean"), *[pp(b.loc[(t, k)].delta_pp, 2) + " " + ci(b.loc[(t, k)].low, b.loc[(t, k)].high, 2) for k in ("auc", "f1")]))
write("gains", "lrr", L)

a = g("ablation_paired").query("task=='macro' and statistic=='auc'").set_index("reference")
L = [r("Change to MoTaR", "Loss", r"95\% interval")]
for name, items in [("Terms", [("no_mode", "No modal term"), ("no_tail", "No tail term"), ("dual_only", "Neither term")]),
                    ("Branches", [("positive", "Forward branch only"), ("negative", "Reflected branch only"), ("hard", "Hard maximum"), ("unscaled", "Scale without modal term")]),
                    ("Modal weights", [("uniform", "Uniform positions"), ("reverse", "Reversed positions"), ("no_ridge", "No entropy shrinkage")]),
                    ("Tail term", [("uniform_tail", "Unweighted mean"), ("hard09", "Fixed cutoff at 0.9")])]:
    L += [MID, head(3, name)]
    for m, lab in items:
        L.append(r("~~" + lab, f(a.loc[m].delta_pp, 2), ci(a.loc[m].low, a.loc[m].high, 2)))
write("ablation", "lrr", L)

pr = g("table42").set_index(["task", "domain", "metric"]).reference
D = {"ALL": "All", "wiki": "Wiki", "arxiv": "arXiv", "essay": r"Essay$^\ddagger$"}
L = [r("", "", "", mc(5, "AUROC"), mc(5, "F1")), r"\cmidrule(lr){4-8}\cmidrule(l){9-13}", r("Task", "Domain", "$n$", *["Pub.", "NTS", "Joint", "MoTaR", r"$\Delta$"] * 2), MID]
for t in T:
    ds = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews", "ALL"] if t == "R2" else ["arxiv", "writing", "news", "essay", "ALL"]
    if t != "R2":
        L.append(MID)
    for i, d in enumerate(ds):
        out = [TASK[t] if i == 0 else "", D.get(d, d.capitalize()), int(X.loc[("r0", t, d)].n)]
        for k, nd in (("auc", 3), ("f1", 2)):
            o, j, q = (X.loc[(m, t, d)][k] for m in ("r0", "eq7", "crc"))
            out += [f(pr[t, d, k], nd) if (t, d, k) in pr.index else "--", f(o, 4), f(j, 4), f(q, 4), pp(100 * (q - o), 2)]
        L.append(r(*out))
write("domains", "llrrrrrrrrrrr", L, "2pt")

RUN = {"NTS": "Released code", "Entropy": "Released code", "LogPPL": "Released code", "Log-Rank": "Released code", "LRR": r"Reconstructed", "IRM": "Two passes",
       "Fast-DetectGPT": "Released code", "Binoculars": "Released code"}
L = [r("Detector", "Our run", "Log", "Print"), MID]; tot = [0, 0]
for m in ["Entropy", "LogPPL", "Log-Rank", "LRR", "IRM", "Fast-DetectGPT", "Binoculars", "NTS"]:
    q = LED[LED.paper_method == m]; n = [int(q.replay_matches_log.sum()), int(q.replay_matches_print.sum())]; tot = [a + b for a, b in zip(tot, n)]
    assert len(q) == 42
    L.append(r(m, RUN[m], *n))
L += [MID, r("All", "", *[f"{v}/{len(LED)}" for v in tot])]
write("ledger", "llrr", L, "0pt")

z = g("risk").query("part=='test'").set_index(["method", "operation", "task"])
L = [r("", mc(3, "Maximum F1"), mc(3, r"5\% FPR cap")), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r("Score", *["FPR", "TPR", "F1"] * 2)]
for t in T:
    L += [MID, head(7, TASK[t])]
    for m, lab in (("r0", "NTS"), ("eq7", "NTS, joint"), ("crc", "MoTaR")):
        L.append(r("~~" + lab, *[w for o in ("F1", "DEV05") for v in [z.loc[(m, o, t)]] for w in (f(100 * v.fpr, 2), f(100 * v.recall, 2), f(v.f1))]))
write("risk", "lrrrrrr", L, "0pt")

S = g("summary").query("policy=='full'").set_index("method")
L = [r("Positions kept", "NTS", "Joint", "MoTaR", r"$\Delta$")]
for name, items in [("Fixed count from the start", [("cap64_", "First 64"), ("cap128_", "First 128"), ("cap256_", "First 256")]),
                    ("Share from the start", [("p50_", r"First 50\%"), ("p75_", r"First 75\%"), ("p90_", r"First 90\%")]),
                    ("End removed", [("drop16_", "All but last 16"), ("drop4_", "All but last 4")]), (None, [("", "All positions")])]:
    L.append(MID)
    if name:
        L.append(head(5, name))
    for q, lab in items:
        u, v, w = (S.loc[q + m, "auc"] for m in ("meanstd", "eq7", "crc"))
        L.append(r(("~~" if name else "") + lab, f(u), f(v), f(w), pp(100 * (w - u), 2)))
write("prefix", "lrrrr", L)

L = [r("Setting", "AUROC", "F1"), MID, r("Locked score", *[f(S.loc["crc", k], 4) for k in ("auc", "f1")])]
for name, items in [("Tail term", [("order1", "Order 1"), ("order4", "Order 4"), ("order16", "Order 16"), ("tail_half", "Weight 1/8"), ("tail_twice", "Weight 1/2"), ("no_ties_mid", "Interval midpoint")]),
                    ("Soft maximum", [("tau_half", r"$\tau=1/16$"), ("tau_twice", r"$\tau=1/4$")]),
                    ("Modal term", [("ridge_half", "Shrinkage by $H_i/2$"), ("ridge_twice", "Shrinkage by $2H_i$"), ("plus_quarter", r"$\lambda_+=1/4$"), ("plus_unit", r"$\lambda_+=1$"),
                                    ("minus_unit", r"$\lambda_-=1$"), ("minus_three", r"$\lambda_-=3$"), ("uniform", "Uniform positions"), ("information", "Information clock")])]:
    L += [MID, head(3, name)]
    for m, lab in items:
        L.append(r("~~" + lab, f(S.loc[m, "auc"], 4), f(S.loc[m, "f1"], 4)))
write("sensitivity", "lrr", L)

ev = pd.concat([g("evo"), g("dual_evo")]).drop_duplicates(["method", "domain", "model"]).set_index(["method", "domain", "model"])
G = {"Meta-Llama-3.3-70B-Instruct": "Llama 3.3 70B", "chatgpt-4o-latest": "ChatGPT-4o", "claude-3-5-sonnet-20241022": "Claude 3.5", "gemini-1.5-flash-latest": "Gemini 1.5", "ALL": "All"}
L = [r("", "", mc(4, "AUROC"), mc(4, "F1")), r"\cmidrule(lr){3-6}\cmidrule(l){7-10}", r("Domain", "Generator", *["NTS", "MoTaR", r"$\Delta$", r"Binoculars$^\dagger$"] * 2)]


def evorow(first, second, d, k):
    out = [first, second]
    for q in ("auc", "f1"):
        o, w, b2 = (ev.loc[(m, d, k)][q] for m in ("r0", "crc", "binoculars"))
        out += [f(o), f(w), pp(100 * (w - o), 2), f(b2)]
    return r(*out)


for d, lab in [("writing", "Writing"), ("xsum", "XSum")]:
    L.append(MID)
    for i, (k, kl) in enumerate(G.items()):
        L.append(evorow(lab if i == 0 else "", kl, d, k))
L += [MID, evorow("Both", "All", "ALL", "ALL")]
write("evobench", "llrrrrrrrr", L, "0pt")

L = [r("", mc(2, "Coverage"), mc(3, "Correct order")), r"\cmidrule(lr){2-3}\cmidrule(l){4-6}", r(r"$\epsilon$", "Pairs", r"Kept (\%)", "Probe", "NTS", "MoTaR")]
for t in T:
    L += [MID, head(6, TASK[t])]
    for w, l in [(.25, -1), (.5, -1), (1., -1), (.5, .2)]:
        q = c.loc[(t, "crc", w, l)]
        L.append(r("~~" + f(w, 2) + (r"$^*$" if l > 0 else ""), f"{int(q.pairs):,}", f(100 * q.retention, 2), *[f(c.loc[(t, m, w, l)].concordance) for m in ("surface", "r0", "crc")]))
write("matched", "lrrrrr", L, "0pt")

L = [r("", mc(3, "TOEFL"), mc(3, "US school")), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r("Score", *["$k$", r"\%", "Interval"] * 2)]
for k, lab in [("falcon", "Falcon-7B"), ("q05", "Qwen2.5-0.5B")]:
    q = g(k + "_negative").query("task=='R2'").set_index(["policy", "method", "cohort"])
    for o, ol in (("F1", "maximum F1"), ("DEV05", r"5\% cap")):
        L += [MID, head(7, f"{lab}, {ol}")]
        for m, ml in (("r0", "NTS"), ("crc", "MoTaR")):
            out = ["~~" + ml]
            for co in ("TOEFL", "Hewlett"):
                v = q.loc[(o, m, co)]; out += [int(v.fp), f(100 * v.fpr, 1), ci(100 * v.low, 100 * v.high)]
            L.append(r(*out))
write("cohort", "lrrrrrr", L, "0pt")

la = g("languages").set_index(["split", "calibration", "method"]).auc
pub = pd.read_csv(HERE.parent / "protocols" / "published_languages.csv", dtype={"auroc": str}).set_index(["detector", "level", "language"]).auroc
LANG = [("en", "English"), ("ar", "Arabic"), ("zh", "Chinese"), ("fr", "French"), ("es", "Spanish")]
L = [r("", mc(2, "Measured"), mc(3, "Reported")), r"\cmidrule(lr){2-3}\cmidrule(l){4-6}", r("News", "NTS", "MoTaR", "Fast-Det.", "Bino.", "IRM")]
for t in T[1:]:
    n = int(t[1])
    L += [MID, head(6, f"Level {n}")]
    for k, lab in LANG:
        o, w = (X.loc[(m, t, "news")].auc if k == "en" else la["X_" + k, t, m] for m in ("r0", "crc"))
        assert abs(o - float(pub["NTS", n, k])) <= 5e-4 + 1e-9          # within half a printed unit of the published NTS row
        L.append(r("~~" + lab, f(o), f(w), *[pub[m, n, k] for m in ("Fast-DetectGPT", "Binoculars", "IRM")]))
write("language", "lrrrrr", L, "0pt")

q = g("q05_operating").query("policy=='full' and domain=='ALL'").set_index(["method", "task"])
L = [r("", mc(3, "AUROC"), mc(3, "F1")), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r("Task", *["NTS", "MoTaR", r"$\Delta$"] * 2), MID]
def pairrow(t, k):
    a, b = [q.loc[(m, t)][k] if t else q.loc[m][k].mean() for m in ("r0","crc")]
    return [f(a), f(b), f(100*(b-a),2)]
for t in T:
    L.append(r(TASK[t].replace("HART ", ""), *pairrow(t, "auc"), *pairrow(t, "f1")))
L += [MID, r("Mean", *pairrow(None, "auc"), *pairrow(None, "f1"))]
write("qwen", "lrrrrrr", L, "0pt")

fl = g("flat_scores").query("policy=='raw_dev' and domain=='ALL'").set_index(["method", "task"]).auc
sf = g("capped_test_flat").query("part=='test' and domain=='ALL'").set_index("task").auc
L = [r("", mc(3, "Released text"), mc(3, "Normalized text")), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r("Task", *["Probe", "NTS", "MoTaR"] * 2), MID]
for t in T:
    L.append(r(TASK[t].replace("HART ", ""), f(s[t]), f(P.loc[("r0", t)].auc), f(P.loc[("crc", t)].auc), f(sf[t]), f(fl["r0", t]), f(fl["crc", t])))
write("normalized", "lrrrrrr", L, "0pt")

print(len(list(OUT.glob("*.tex"))), "tables")
