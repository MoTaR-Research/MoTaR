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
    return mc(n, r"\cellcolor{tablegray}\textbf{%s}" % text, "@{}c@{}") + r" \\"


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
# Main and appendix versions have the same detector order.
short = ["Entropy", "LogPPL", "Log-Rank", r"LRR$^\ddagger$", r"IRM$^\dagger$",
         r"Fast$^\dagger$", r"Binoculars$^\dagger$", "TempTest",
         "Fast, single", "NTS", "NTS, joint", "MoTaR"]
raid_domains = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
hart_domains = ["arxiv", "writing", "news", "essay"]
raid_labels = ["News", "Books", "Wiki", "Abstr.", "Reddit", "Recipes", "Poetry", "Reviews"]
hart_labels = ["ArX.", "Writ.", "News", "Ess."]
levels = ("lvlthree", "lvltwo", "lvlone")


def em(s):
    return r"\textbf{%s}" % s


def tinted(n, label, color):
    return mc(n, r"\cellcolor{%s}" % color + em(label), "@{}c@{}")


def field(v, best=None, leading=True):
    s = f(v)
    if not leading and s.startswith("0."):
        s = s[1:]
    return em(s) if v == best else s


def domain_values(m, hart, metric):
    out = []
    for t in (T[1:] if hart else T[:1]):
        cells = [X.loc[(m, t, d)] for d in (hart_domains if hart else raid_domains)]
        pooled = X.loc[(m, t, "ALL")]
        assert sum(z.n for z in cells) == pooled.n
        assert sum(z.tp for z in cells) == pooled.tp and sum(z.fp for z in cells) == pooled.fp
        out.extend([v[metric] for v in cells] + [pooled.auc, pooled.f1])
    return out


def domain_table(name, hart, metric, cite=False):
    data = [domain_values(m, hart, metric) for m, _ in rows]
    best = [max(a) for a in zip(*data)]
    if hart:
        L = [r("", *[tinted(6, f"Level {t[-1]}", c) for t, c in zip(T[1:], levels)]),
             r(em("Detector"), *(hart_labels + [em("All"), em("F1")]) * 3)]
    else:
        L = [r(em("Detector"), *raid_labels, em("All"), em("F1"))]
    L += [MID, head(1 + len(best), "Zero-shot detectors")]
    for i, (m, author) in enumerate(rows):
        if m == "crc":
            L.append(MID)
        detector = author if cite else short[i]
        if cite and m == "fastsame":
            detector = "Fast-DetectGPT, single"
        if m == "crc":
            detector = em("MoTaR (ours)" if not hart else "MoTaR")
        L.append(r(detector, *[field(x, b, not hart) for x,b in zip(data[i], best)]))
    if hart:
        unit = r"rrrrrr"
        sep = r"@{\extracolsep{\fill}\hspace{4pt}}"
        layout = "l" + unit + sep + unit + sep + unit
    else:
        layout = "l" + "r" * 10
    write(name, layout, L, "0pt")


domain_table("main", False, "auc", cite=True)
domain_table("hart", True, "auc")
domain_table("raid_f1", False, "f1")
domain_table("hart_f1", True, "f1")

vals = {m: [P.loc[(m, t), k] for t in T for k in ("auc", "f1")] for m, _ in rows}
for m in vals:
    vals[m] += [sum(vals[m][0:8:2]) / 4, sum(vals[m][1:8:2]) / 4]
best = [max(v[i] for v in vals.values()) for i in range(10)]
L = [r("", mc(2,em("RAID")), *[tinted(2,TASK[t],c) for t,c in zip(T[1:],levels)],mc(2,em("Mean"))),
     "".join(r"\cmidrule(lr){%d-%d}" % (i, i + 1) for i in range(2, 11, 2)), r(em("Detector"), *["AUC", "F1"] * 5), MID]
for i,(m,lab) in enumerate(rows):
    if m=="crc":
        L.append(MID)
    L.append(r(em(short[i]) if m=="crc" else short[i],
               *[field(v,b) for v,b in zip(vals[m],best)]))
gain = [100 * (a - b) for a, b in zip(vals["crc"], vals["r0"])]
L.append(r("Gain over NTS (pp)", *[pp(v, 2) for v in gain]))
GUTTER = r"@{\extracolsep{\fill}}r@{\extracolsep{0pt}\hspace{3pt}}r"
write("pooled", "l" + GUTTER * 5, L, "0pt")


def read_protocol(name):
    return pd.read_csv(HERE.parent / "protocols" / (name + "_reference.csv"), dtype=str)


# Timings from two independent experiments. A40 memory is in decimal GB.
cost = g("timing_summary").set_index("method")
L = [r(em("Detector"), em("Time"), em("P95"), em("Peak")),
     MID, head(4,"A40, reported (s, GB)")]
for u in read_protocol("timing").itertuples():
    L.append(r(u.method, u.seconds, "--", u.gb))
L += [MID,head(4,"RTX 3090, measured (s, GiB)")]
for m,lab in [("r0","NTS"),("crc","MoTaR")]:
    z=cost.loc[m]
    L.append(r(lab, f(z.median_ms/1000), f(z.p95_ms/1000), f(z.peak_mib/1024,2)))
write("cost","lrrr",L,"0pt")

# --- construction ----------------------------------------------------------------------------
E = g("evo_mechanism").query("domain=='ALL'").set_index("method").auc
L = [r(em("Score"), "RAID", "L3", "L2", "L1", em("Mean"), em("Evo")), MID]
variants = [("signed", "Logit only"), ("r0", "NTS"), ("dual_only", "Merged"), ("no_mode", "~with tail"), ("no_tail", "~with mode"), ("crc", "~with both")]
profile = {}
for m, _ in variants:
    vals = [P.loc[(m,t), "auc"] for t in T]
    profile[m] = vals + [sum(vals) / 4, E[m]]
column_best = list(map(max, zip(*profile.values())))
for m, lab in variants:
    if m == "dual_only":
        L.append(MID)
    L.append(r(lab, *[field(v, best) for v, best in zip(profile[m], column_best)]))
write("construction", r"lrrrrr@{\hspace{6pt}}r", L, "0pt")

# --- within-family ordering ------------------------------------------------------------------
H = g("paired_hart").set_index(["domain", "higher", "lower", "method"])
PX = g("paired_extensions").set_index("contrast")
N = {"G": "M", "G-edit": "M-edit", "H": "H", "H-edit": "H-edit"}
L = [r(em("Order"), em("NTS"), em("MoTaR"), em("Gain"), em(r"95\% CI")), MID, head(5, "Machine draft above human draft")]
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
L = [r("", em("Probe,"), mc(3, em("Matched pairs"))), r"\cmidrule(l){3-5}", r(*map(em, ("Task", "all texts", r"Kept (\%)", "NTS", "MoTaR"))), MID]
for t in T:
    L.append(r(TASK[t], f(s[t]), f(100 * c.loc[(t, "crc", .5, -1)].retention, 1), f(c.loc[(t, "r0", .5, -1)].concordance), f(c.loc[(t, "crc", .5, -1)].concordance)))
write("surface", "lrrrr", L)

# ================================ appendix ====================================================
b = g("base").query("reference=='r0'").set_index(["task", "statistic"])
L = [r(*map(em, ("Task", "AUROC gain", "F1 gain"))), MID]
for t in T + ["macro"]:
    if t == "macro":
        L.append(MID)
    L.append(r(TASK.get(t, "Mean"), *[pp(b.loc[(t, k)].delta_pp, 2) + " " + ci(b.loc[(t, k)].low, b.loc[(t, k)].high, 2) for k in ("auc", "f1")]))
write("gains", "lrr", L)

a = g("ablation_paired").query("task=='macro' and statistic=='auc'").set_index("reference")
L = [r(*map(em, ("Change to MoTaR", "Loss", r"95\% interval")))]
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
L = [r("", "", "", mc(5, em("AUROC")), mc(5, em("F1"))), r"\cmidrule(lr){4-8}\cmidrule(l){9-13}", r("Task", "Domain", "$n$", *["Pub.", "NTS", "Joint", "MoTaR", r"$\Delta$"] * 2), MID]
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
L = [r(*map(em, ("Detector", "Our run", "Log", "Print"))), MID]; tot = [0, 0]
for m in ["Entropy", "LogPPL", "Log-Rank", "LRR", "IRM", "Fast-DetectGPT", "Binoculars", "NTS"]:
    q = LED[LED.paper_method == m]; n = [int(q.replay_matches_log.sum()), int(q.replay_matches_print.sum())]; tot = [a + b for a, b in zip(tot, n)]
    assert len(q) == 42
    L.append(r(m, RUN[m], *n))
L += [MID, r("All", "", *[f"{v}/{len(LED)}" for v in tot])]
write("ledger", "llrr", L, "0pt")

z = g("risk").query("part=='test'").set_index(["method", "operation", "task"])
L = [r("", mc(3, em("Maximum F1")), mc(3, em(r"5\% FPR cap"))), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r(em("Score"), *["FPR", "TPR", "F1"] * 2)]
for t in T:
    L += [MID, head(7, TASK[t]) if t == "R2" else tinted(7, TASK[t], levels[3-int(t[1])]) + r" \\"]
    for m, lab in (("r0", "NTS"), ("eq7", "NTS, joint"), ("crc", "MoTaR")):
        L.append(r("~~" + lab, *[w for o in ("F1", "DEV05") for v in [z.loc[(m, o, t)]] for w in (f(100 * v.fpr, 2), f(100 * v.recall, 2), f(v.f1))]))
write("risk", "lrrrrrr", L, "0pt")

S = g("summary").query("policy=='full'").set_index("method")
L = [r(*map(em, ("Positions kept", "NTS", "Joint", "MoTaR", r"$\Delta$")))]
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

L = [r(*map(em, ("Setting", "AUROC", "F1"))), MID, r("Locked score", *[f(S.loc["crc", k], 4) for k in ("auc", "f1")])]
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
L = [r("", "", mc(5, em("AUROC")), mc(5, em("F1"))), r"\cmidrule(lr){3-7}\cmidrule(l){8-12}", r(em("Domain"), "Generator", *[r"Fast$^\dagger$", r"Bino.$^\dagger$", "NTS", "MoTaR", r"$\Delta$"] * 2)]


def evorow(first, second, d, k):
    out = [first, second]
    for q in ("auc", "f1"):
        o, w, b2 = (ev.loc[(m, d, k)][q] for m in ("r0", "crc", "binoculars"))
        fast = ev.loc[("fast", d, k)][q]
        best = max(o, w, b2, fast)
        out += [field(x, best) for x in (fast, b2, o, w)] + [pp(100 * (w - o), 2)]
    return r(*out)


for d, lab in [("writing", "Writing"), ("xsum", "XSum")]:
    L.append(MID)
    for i, (k, kl) in enumerate(G.items()):
        L.append(evorow(lab if i == 0 else "", kl, d, k))
L += [MID, evorow("Both", "All", "ALL", "ALL")]
write("evobench", "llrrrrrrrrrr", L, "0pt")

L = [r("", mc(2, em("Coverage")), mc(3, em("Correct order"))), r"\cmidrule(lr){2-3}\cmidrule(l){4-6}", r(r"$\epsilon$", "Pairs", r"Kept (\%)", "Probe", "NTS", "MoTaR")]
for t in T:
    L += [MID, head(6, TASK[t])]
    for w, l in [(.25, -1), (.5, -1), (1., -1), (.5, .2)]:
        q = c.loc[(t, "crc", w, l)]
        L.append(r("~~" + f(w, 2) + (r"$^*$" if l > 0 else ""), f"{int(q.pairs):,}", f(100 * q.retention, 2), *[f(c.loc[(t, m, w, l)].concordance) for m in ("surface", "r0", "crc")]))
write("matched", "lrrrrr", L, "0pt")

L = [r("", mc(3, em("TOEFL")), mc(3, em("US school"))), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r("Score", *["$k$", r"\%", "Interval"] * 2)]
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

q = g("q05_operating").query("policy=='full' and domain=='ALL'").set_index(["method", "task"])
L = [r("", mc(3, em("AUROC")), mc(3, em("F1"))), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r(em("Task"), *["NTS", "MoTaR", r"$\Delta$"] * 2), MID]
def pairrow(t, k):
    a, b = [q.loc[(m, t)][k] if t else q.loc[m][k].mean() for m in ("r0","crc")]
    return [f(a), f(b), f(100*(b-a),2)]
for t in T:
    L.append(r(TASK[t].replace("HART ", ""), *pairrow(t, "auc"), *pairrow(t, "f1")))
L += [MID, r("Mean", *pairrow(None, "auc"), *pairrow(None, "f1"))]
write("qwen", "lrrrrrr", L, "0pt")

fl = g("flat_scores").query("policy=='raw_dev' and domain=='ALL'").set_index(["method", "task"]).auc
sf = g("capped_test_flat").query("part=='test' and domain=='ALL'").set_index("task").auc
L = [r("", mc(3, em("Released text")), mc(3, em("Normalized text"))), r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r(em("Task"), *["Probe", "NTS", "MoTaR"] * 2), MID]
for t in T:
    L.append(r(TASK[t].replace("HART ", ""), f(s[t]), f(P.loc[("r0", t)].auc), f(P.loc[("crc", t)].auc), f(sf[t]), f(fl["r0", t]), f(fl["crc", t])))
write("normalized", "lrrrrrr", L, "0pt")


# --- Evaluation material and extended comparisons --------------------------------------------
# Counts are per released input, not summed over tasks that share inputs.
lengths = g("input_lengths").set_index(["split","domain"])
def setrow(split,domain,lab):
    k=lengths.loc[(split,domain)]
    n=int(k.n)
    dev=int(lengths.loc[(split[0]+"_dev",domain)].n) if split.endswith("_test") else "--"
    return [lab,dev,n,f(k.total/n,1),f(k["median"],1)]

left = [setrow("R_test",name,label) for name,label in zip(raid_domains,raid_labels)]
right = [setrow("H_test",name,label) for name,label in zip(hart_domains,["arXiv","Writing","News","Essay"])]
right += [setrow("X_"+k,"news",v) for k,v in [("ar","Arabic"),("zh","Chinese*"),("fr","French"),("es","Spanish")]]
def sethead(label):
    return [em(label),"Dev","Test","Mean","Median"]
L = [r(*sethead("RAID"),*sethead("HART")),MID]
for a,b in zip(left,right):
    L.append(r(*a,*b))
L += [MID,r(*sethead("EvoBench"),*sethead("EvoBench")),
      r(*setrow("E_all","xsum","XSum"),*setrow("E_all","writing","Writing"))]
write("inputs",r"lrrrr@{\extracolsep{\fill}\hspace{17pt}}lrrrr",L,"0pt")

# Five supervised systems with published benchmark results. Pooled metrics and
# block-specific AUROC come from the designated comparison fields, not a maximum.
sup=read_protocol("supervised")
fields_raid=raid_domains+["raid_auc","raid_f1"]
fields_hart=["arxiv","writing","hart_news","hart_auc","hart_f1"]
L=[r("",mc(10,em("RAID")),tinted(5,"HART Level 2","lvltwo")),
   r"\cmidrule(lr){2-11}\cmidrule(l){12-16}",
   r(em("Detector"),*raid_labels,em("All"),em("F1"),"ArX.","Writ.","News",em("All"),em("F1")),
   MID,head(16,"Supervised detectors, reported")]
def score(v):
    return v[1:] if v.startswith("0.") else v
for _,v in sup.iterrows():
    L.append(r(v.method,*[score(v[j]) for j in fields_raid+fields_hart]))
L.extend([MID,head(16,"Surface probes, measured")])
for name,desc in [("raw","Original"),("flat","Normalized")]:
    z=g("capped_test_"+name).query("part=='test'").set_index(["task","domain"])
    fields=[]
    for t,dd in [("R2",raid_domains),("H2",hart_domains[:3])]:
        fields.extend([z.loc[(t,x)].auc for x in dd]+[z.loc[(t,"ALL")].auc,z.loc[(t,"ALL")].f1])
    L.append(r(desc,*[field(v,leading=False)for v in fields]))
L.extend([MID,head(16,"Frozen language model, measured")])
for m,desc in [("r0","NTS"),("crc","MoTaR")]:
    ra=domain_values(m,False,"auc")
    ha=domain_values(m,True,"auc")
    L.append(r(desc,*[field(v,leading=False)for v in ra + ha[6:9]+ha[10:12]]))
write("supervised",r"lrrrrrrrrrr@{\extracolsep{\fill}\hspace{6pt}}rrrrr",L,"0pt")

# --- Signed confidence from frozen directions and development thresholds -----------------------
columns = ["k05","k2","k5","average"]
margin=g("signed_margins").set_index(["method","task"])
mnames={"crc":"MoTaR", "r0":"NTS", "fast":"Fast-DetectGPT", "binoculars":"Binoculars", "irm":"IRM"}
mh=["0.5","2","5",em("Avg.")]
L=[r("",mc(4,em("RAID")),*[tinted(4,TASK[t],c) for t,c in zip(T[1:],levels)]),
   r(em("Detector"),*(mh*4)),MID]
for k in ("irm","fast","binoculars","r0","crc"):
    if k=="crc":L.append(MID)
    L.append(r(em(mnames[k]) if k=="crc" else mnames[k],
               *[field(margin.loc[(k,t),col],leading=False) for t in T for col in columns]))
write("margins",r"lrrrr"+r"@{\extracolsep{\fill}\hspace{5pt}}rrrr"*3,L,"0pt")
c0=read_protocol("margin")
L=[r(em("Detector"),"0.5","2","5",em("Avg.")), MID]
for _,x in c0.iterrows():
    L.append(r(mnames[x.method],*[x[c] for c in columns]))
write("margin_original","lrrrr",L,"0pt")

# --- Perturbation, decoding and repetition conditions -----------------------------------------
cond=g("raid_conditions").set_index(["factor","group","method"])
strata=[("attack","Perturbation",[("none","None"),("zero_width_space","Zero-width space"),
    ("homoglyph","Homoglyph"),("whitespace","Whitespace"),("insert_paragraphs","Paragraph breaks"),
    ("perplexity_misspelling","Misspelling"),("number","Number swap"),("alternative_spelling","Spelling variant"),
    ("article_deletion","Article deletion"),("upper_lower","Case swap"),("paraphrase","Paraphrase"),("synonym","Synonym")]),
    ("decoding","Decoding",[("greedy","Greedy"),("sampling","Sampling")]),
    ("repetition_penalty","Repetition penalty",[("no","Off"),("yes","On")])]
variants=["crc","r0","binoculars","fast","irm"]
L=[r("",mc(2,"Texts"),*[mc(2,em(mnames[m]))for m in variants]),
   "".join(r"\cmidrule(lr){%d-%d}"%(j,j+1) for j in range(2,13,2)),
   r(em("Condition"),"M","H",*(["AUC","F1"]*5))]
for factor,label,groups in strata:
    L += [MID,head(13,label)]
    for group,tag in groups:
        sol=[cond.loc[(factor,group,m)] for m in variants]
        assert len({(z.n,z.positive)for z in sol})==1
        maxima={name:max(z[name] for z in sol)for name in ("auc","f1")}
        L.append(r(tag, int(sol[0].positive),int(sol[0].n-sol[0].positive),
                   *[field(v[name],maxima[name]) for v in sol for name in ("auc","f1")]))
write("conditions","lrr"+GUTTER*5,L,"0pt")

# The external high-temperature attack uses different texts from the RAID labels above.
external=read_protocol("paraphraser").set_index("method")
L = [r(em("Detector"),*raid_labels,em("All")),MID,head(10,"Standard RAID, measured")]
for m in ("fast","binoculars","r0","crc"):
    L.append(r(mnames[m],*[f(v) for v in domain_values(m,False,"auc")[:-1]]))
L += [MID, head(10,"TempParaphraser, reported")]
for m in ("fast","binoculars","r0"):
    L.append(r(mnames[m],*[external.loc[m,s]for s in raid_domains+["pooled"]]))
write("attack", "l"+"r"*9,L,"0pt")

# --- The operating threshold and the scoring model are distinct design choices. ----------------
threshold=read_protocol("threshold")
L=[r("",mc(2,em("Claude 3.5")),mc(2,em("Gemini 1.5")),mc(2,em("ChatGPT-4o")),""),
   r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
   r(em("Score"),*(["XSum","Writing"]*3),em("SD")),MID]
for row in threshold.itertuples(index=False):
    L.append(r(*row))
write("external_thresholds","lrrrrrrr",L)
grid=read_protocol("temperature")
L = [r("Low",*grid.low),r("High",*grid.high),MID,r(em("NTS AUROC"),*grid.auroc)]
write("temperature","l"+"r"*9,L)
sur=read_protocol("surrogate")
L = [r(em("Scoring model"),"NTS","MoTaR"),MID,head(3,"Reported AUROC")]
for z in sur.itertuples():
    L.append(r(z.model,z.auroc,"--"))
L += [MID,head(3,"Measured AUROC")]
for filename, model in [("evo","Falcon 7B"),("q05_evo","Qwen 0.5B")]:
    z=g(filename).query("domain=='writing' and model=='gemini-1.5-flash-latest'").set_index("method")
    assert z.n.eq(300).all()
    L.append(r(model,*[f(z.loc[(k,"auc")])for k in ("r0","crc")]))
write("surrogates","lrr",L,"0pt")

# --- Pairing of absolute results and paired changes across languages ----------------------------
levels_english=[("en","En."),("fr","Fr."),("es","Es."),("zh","Zh."),("ar","Ar.")]
cols_show=["Fast-DetectGPT","Binoculars","IRM","NTS","MoTaR"]
L=[r("",*[tinted(5,"Level "+t[1],co) for t,co in zip(T[1:],levels)]),
   r(em("Detector"),*([lab for _,lab in levels_english]*3)),MID,head(16,"Two models, reported")]
for name in cols_show:
    if name=="NTS":
        L += [MID,head(16,"One model, measured")]
    fields=[]
    for t in T[1:]:
        for k,_ in levels_english:
            if name in ["NTS","MoTaR"]:
                m="crc" if name=="MoTaR" else "r0"
                value=X.loc[(m,t,"news")].auc if k=="en" else la["X_"+k,t,m]
                if m=="r0": assert abs(value-float(pub["NTS",int(t[1]),k]))<.000500001
                fields.append(field(value,leading=False))
            else:
                fields.append(score(pub[name,int(t[1]),k]))
    L.append(r(em("MoTaR") if name=="MoTaR" else name,*fields))
write("language", r"lrrrrr"+r"@{\extracolsep{\fill}\hspace{6pt}}rrrrr"*2,L,"0pt")
zz = g("languages").set_index(["split","calibration","method"])
ints = g("transfer_intervals").set_index(["split","task","metric"])
L = [r("","",mc(4, em("AUROC")), mc(4, em("F1"))),
     r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
     r(em("Level"), "News", *(["NTS","MoTaR",r"$\Delta$","95\\% interval"]*2)), MID]
for t in T[1:]:
    if t!="H3":L.append(MID)
    for k,lang in LANG[1:]:
        split="X_"+k
        out=[("L"+t[1]) if k=="ar" else "",lang]
        for met in ("auc","f1"):
            a,b=(zz.loc[(split,t,m),met]for m in ("r0","crc"))
            z=ints.loc[(split,t,met)]
            assert abs(100*(b-a)-z.delta_pp)<1.e-10
            out.extend([f(a),f(b),pp(z.delta_pp,2),ci(z.low,z.high,2)])
        L.append(r(*out))
write("transfer", "llrrrrrrrr", L, "0pt")

print(len(list(OUT.glob("*.tex"))), "tables")
