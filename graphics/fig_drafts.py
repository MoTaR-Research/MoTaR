"""Overlaid HART histograms on a common frequency scale, plus included labels."""
from results_style import *

data = table("hart_histogram")
q = table("hart_quartiles").set_index(["method", "label"])
sup = table("hart_support")
fig = canvas(TEXT, 145)
lefts, w, ht = [39, 183], 136, 42
scales = [("r0", "NTS", (-.18, .64), [0, .2, .4, .6]),
          ("crc", "MoTaR", (-.25, .54), [-.2, 0, .2, .4])]
labels = [("Original", "G", "H"), ("Edited", "G-edit", "H-edit")]
for i, (method, name, lim, ticks) in enumerate(scales):
    for j, (kind, mach, human) in enumerate(labels):
        y0 = [83, 32][j]
        ax = axes(fig, lefts[i], y0, w, ht)
        frame(ax, box=True, edge="#727579", lw=.47)
        for z, (k, line, pale) in enumerate(((mach, HIST_M, VFILL), (human, HIST_H, TFILL))):
            d = data[(data.method == method) & (data.label == k)].sort_values("left")
            counts = d["count"].to_numpy()
            edges = np.r_[d.left.values, d.right.iloc[-1]]
            np.testing.assert_allclose(edges, np.arange(-30, 71) / 100, atol=1e-12)
            assert counts.sum() == 2000 and max(counts) <= 240
            assert not counts[(edges[:-1] < lim[0]) | (edges[1:] > lim[1])].any()
            # Duplicate each edge: the area is a true histogram, with every step retained.
            x, y = np.repeat(edges, 2)[1:-1], np.repeat(counts, 2)
            ax.fill_between(x, 0, y, color=pale, alpha=.80, lw=0, zorder=z+1)
            ax.plot(x, y, color=line, lw=.77, zorder=4+z, solid_joinstyle="miter")
            a, mid, b = q.loc[(method, k), ["q25", "median", "q75"]]
            assert a <= mid <= b
            ax.plot([a, b], [302 - 38*z] * 2, lw=1.85, solid_capstyle="butt", color=line, zorder=6)
            ax.plot(mid, 302 - 38*z, ls="", color=line, marker="D", ms=3.15, mew=.7,
                    mfc="white", zorder=7)
        ax.set(xlim=lim, ylim=(0, 326), yticks=[0, 200], xticks=ticks)
        ax.tick_params(length=1.55, pad=1.55)
        if i:
            ax.tick_params(labelleft=False)
        else:
            put(fig, 7.4, y0 + ht / 2, kind, rotation=90)
        if not j:
            ax.tick_params(bottom=False, labelbottom=False)
        else:
            ax.set_xticklabels([simplify(t) for t in ticks])
            letter(fig, ax, f"({'ab'[i]}) {name} score", y=1.7)

# HART level masks change the class and sometimes the number of texts per class.
# + and − indicate the class of the *included* instances, not that a version is universal.
for col, task in enumerate(("H3", "H2", "H1")):
    x = 376 + col * 31.5
    put(fig, x, 116.6, "L" + task[1], bbox=dict(boxstyle="round,pad=.15",
        facecolor=[L3, L2, L1][col], edgecolor="none"))
    for k, (v, rowname) in enumerate((("H", "H"), ("H-edit", "H-edit"),
                                      ("G-edit", "M-edit"), ("G", "M"))):
        chosen = sup[(sup.task == task) & (sup.version == v) & (sup["mask"] >= 0) & (sup.n > 0)]
        assert len(chosen) == 1
        cell = chosen.iloc[0]
        value = ("+" if cell["mask"] else "−") + str(int(cell.n))
        y = 98.0 - 18.5*k
        if not col:
            put(fig, 356, y, rowname, ha="right")
        put(fig, x, y, value)
put(fig, 391, 137.5, "+ Positive    − Negative")
put(fig, 391, 7.1, "(c) Included texts")
patch = [Patch(fc=p, ec=c, linewidth=.7) for c,p in ((HIST_M, VFILL), (HIST_H, TFILL))]
mid = Line2D([], [], color=CHARCOAL, lw=1.6, marker="D", ms=3.6, mfc="white", mew=.75)
key(fig, patch + [mid], ["Machine (M)", "Human (H)", "Median and middle half"],
    0, 336, 132, spacing=1.5)
save(fig, "fig_drafts")
