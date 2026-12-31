"""Scores of the four HART drafts under NTS and MoTaR, with the class that each task gives to each draft."""
from style import *

d, q = table("hart_histogram"), table("hart_quartiles").set_index(["method", "label"])
ROWS = [("H", "Human (H)", OCHRE, True), ("H-edit", "H-edit", OCHRE, False), ("G-edit", "M-edit", PURPLE, False), ("G", "Machine (M)", PURPLE, True)]
PITCH, TALL = 22, 20.5
fig = canvas(TEXT, 146)
peak = d["count"].max()
for j, (m, name, left, lim, ticks) in enumerate((("r0", "NTS score", 62, (-.16, .62), [0, .2, .4, .6]), ("crc", "MoTaR score", 226, (-.24, .5), [-.2, 0, .2, .4]))):
    ax = axes(fig, left, 41, 152, 4 * PITCH)
    for i, (k, _, c, solid) in enumerate(ROWS):
        r = d[(d.method == m) & (d.label == k)]
        assert r["count"].sum() == 2000 and np.allclose(r.right - r.left, .01)
        base = 3 - i
        used = r[r["count"] > 0]
        assert lim[0] < used.left.min() and used.right.max() < lim[1]      # nothing is clipped
        x = np.r_[used.left.min(), np.repeat(np.arange(round(100 * used.left.min()) + 1, round(100 * used.right.max())) / 100, 2), used.right.max()]
        span = r[(r.left >= used.left.min() - 1e-9) & (r.right <= used.right.max() + 1e-9)]["count"].to_numpy()
        y = base + np.repeat(span, 2) / peak * TALL / PITCH
        ax.fill_between(x, base, y, color=c if solid else "white", lw=0, alpha=1)
        if not solid:
            ax.fill_between(x, base, y, facecolor=mpl.colors.to_rgba(c, .22), lw=0)
        ax.plot(x, y, color=c, lw=.8)
        ax.plot([lim[0], lim[1]], [base, base], color=RULE, lw=.6)
        a, mid, b = q.loc[(m, k), ["q25", "median", "q75"]]
        ax.plot([a, b], [base, base], color=INK, lw=2.6, solid_capstyle="butt", clip_on=False, zorder=4)
        ax.plot([mid], [base], marker="d", ms=5, color="white", mec=INK, mew=1, ls="", clip_on=False, zorder=5)
    ax.set(xlim=lim, ylim=(-.12, 4), xticks=ticks, yticks=[.3, 1.3, 2.3, 3.3])
    ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    ax.set_yticklabels([r[1] for r in ROWS[::-1]] if j == 0 else []); ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(name); letter(fig, ax, "(%s)" % "ab"[j])
# Which drafts count as machine text in each task
ax = axes(fig, 394, 41, 57, 4 * PITCH)
POSITIVE = {"L3": {"G"}, "L2": {"G", "G-edit"}, "L1": {"G", "G-edit", "H-edit"}}
s = table("hart_support")
for i, t in enumerate(("L3", "L2", "L1")):
    part = s[(s.task == "H" + t[1]) & (s.n > 0)]
    assert set(part[part["mask"] == 1].version) == POSITIVE[t]
    for r, (k, *_ ) in enumerate(ROWS):
        on = k in POSITIVE[t]
        ax.plot(i, 3.3 - r, marker="o", ms=7, color=INK, mfc=INK if on else "white", mew=1.1, ls="")
ax.set(xlim=(-.5, 2.5), ylim=(-.12, 4), xticks=[0, 1, 2], yticks=[]); ax.set_xticklabels(["L3", "L2", "L1"])
ax.tick_params(axis="x", length=0, pad=4.8)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xlabel("HART task"); letter(fig, ax, "(c)")
from matplotlib.lines import Line2D
on, off = (Line2D([], [], marker="o", ms=7, color=INK, mfc=f, mew=1.1, ls="") for f in (INK, "white"))
box = Line2D([], [], color=INK, lw=2.6, marker="d", ms=5, mfc="white", mec=INK, mew=1)
fig.legend([box, on, off], ["Median and middle half", "Labeled positive", "Labeled negative"], loc="lower center", ncol=3, bbox_to_anchor=(.56, 133.5 / fig.H),
           handlelength=1.4, handletextpad=.5, columnspacing=1.6, borderpad=0, borderaxespad=0)
save(fig, "fig_drafts")
