"""Accumulate the observed modal correction at the original positions of full texts.

Machine-minus-human contrasts are averaged over documents, not over all tokens
pooled together. Separate bars measure full minus ablated AUROC with paired intervals.
"""

from comparisons import *

fig = canvas(TEXT, 138)
d = table("location_terms")
ref = table("contrasts").query("domain=='ALL'")
parts = [
    ("R_test", "G", "H", "RAID"),
    ("H_test", "G", "H", "HART"),
    ("H_test", "G-edit", "H-edit", "Edited"),
    ("E_all", "G", "H", "EvoBench"),
]
x = np.arange(11)
for j, (split, m, h, title) in enumerate(parts):
    ax = axes(fig, 29 + 70.5 * j, 39, 64, 79)
    frame(ax, box=True)
    vals = []
    for k in (m, h):
        rows = d[(d.split == split) & (d.category == k)].sort_values("decile")
        assert len(rows) == 10 and rows.n.nunique() == 1
        lab = k if split == "H_test" else ("1" if k == "G" else "0")
        old = ref[(ref.split == split) & (ref.label.astype(str) == lab)].iloc[0]
        np.testing.assert_allclose(
            [rows.bh.sum(), rows.penalty.sum()], [old["head"], old.penalty], atol=1.0e-8, rtol=0
        )
        vals.append(rows[["bh", "penalty"]].to_numpy().cumsum(0))
    flat, late = np.vstack([np.zeros(2), 100 * (vals[0] - vals[1])]).T
    ax.axhline(0, color="#8f999e", lw=0.57)
    band = ax.fill_between(x, flat, late, color="#dadde0", lw=0)
    (l1,) = ax.plot(
        x,
        flat,
        lw=1.06,
        color="#73818f",
        ls=TRACE_DASH,
        marker="s",
        markevery=[5, 10],
        mfc="white",
        ms=3.7,
        mew=0.83,
    )
    (l2,) = ax.plot(
        x,
        late,
        lw=1.32,
        color="#282d37",
        marker="o",
        markevery=[5, 10],
        mfc="white",
        ms=3.7,
        mew=1.0,
    )
    ax.set(xlim=(-0.12, 10.62), ylim=(-5.4, 6.6), xticks=[0, 5, 10], yticks=[-4, -2, 0, 2, 4, 6])
    if j:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel("Cumulative gap (× 100)", labelpad=1.4)
    if j == 2:
        xy = (2.7, -3.8)
    elif j == 3:
        xy = (2.75, 4.96)
    else:
        xy = (6.2, -1.8)
    ax.annotate(
        signs(late[-1], 2),
        (10, late[-1]),
        xytext=xy,
        ha="center",
        va="center",
        color="#272e38",
        arrowprops=dict(arrowstyle="-", color="#687681", lw=0.56, shrinkA=1, shrinkB=2.9),
    )
    ax.set_xlabel("Decile", labelpad=1.5)
    letter(fig, ax, "(" + "abcd"[j] + ") " + title, 1.3)
key(
    fig,
    [l2, l1, band],
    ["Position weight", "Equal weight", "M − H gap change"],
    5,
    303,
    125,
    length=1.54,
    spacing=1.1,
)
a = table("ablation_paired").query("statistic=='auc'").set_index(["reference", "task"])
px = table("paired_extensions").set_index("contrast")
trial = table("evo_mechanism").query("domain=='ALL'").set_index("method").auc
ax = axes(fig, 331, 39, 121, 79)
frame(ax)
ax.axhline(0, color="#434649", lw=0.6)
for k, ref in enumerate(("no_mode", "no_tail")):
    effects = [
        a.loc[(ref, t), ["delta_pp", "low", "high"]].to_numpy(float)
        for t in ("R2", "H3", "H2", "H1")
    ]
    e = px.loc["Evo_AUROC_crc_minus_" + ref]
    assert abs(e.delta_pp - 100 * (trial.crc - trial[ref])) < 1e-9
    effects.append(e[["delta_pp", "lower_pp", "upper_pp"]].to_numpy(float))
    point, lo, hi = np.array(effects).T
    assert lo.min() > -2.55 and hi.max() < 4.25 and (lo <= point).all() and (hi >= point).all()
    centers = np.arange(5) + (k - 0.5) * 0.397
    ax.bar(centers, point, width=0.368, color=(MODE, TAIL)[k], lw=0)
    ax.errorbar(
        centers,
        point,
        yerr=[point - lo, hi - point],
        fmt="none",
        capsize=1.7,
        capthick=0.8,
        elinewidth=0.83,
        ecolor="#32343b",
        zorder=5,
    )
ax.set(xlim=(-0.54, 4.52), ylim=(-2.55, 4.25), xticks=np.arange(5), yticks=[-2, 0, 2, 4])
ax.set_xticklabels(["RAID", "L3", "L2", "L1", "Evo"])
ax.set_xlabel("Full − removed (pp)", labelpad=1.7)
letter(fig, ax, "(e) AUROC", y=1.4)
key(
    fig,
    [Patch(fc=c) for c in (MODE, TAIL)],
    ["Modal", "Tail"],
    326,
    453,
    125,
    length=1.25,
    spacing=1.05,
)
save(fig, "fig_mechanism")
