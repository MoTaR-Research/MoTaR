"""Change from NTS to MoTaR on non-English HART news with English directions and thresholds. The two metrics share rows."""
from style import *

d = table("transfer_intervals").set_index(["split", "task", "metric"])
LANG = [("X_ar", "Arabic"), ("X_zh", "Chinese"), ("X_fr", "French"), ("X_es", "Spanish")]
LEVEL = [("H3", "L3", "o", INK, INK), ("H2", "L2", "s", MID, "white"), ("H1", "L1", "^", INK, "white")]
fig = canvas(COLUMN, 204)
for j, (m, lab, left, lim, ticks) in enumerate([("auc", "AUROC change (pp)", 44, (-4.4, 6.6), [-4, 0, 4]), ("f1", "F1 change (pp)", 136, (-18, 7), [-15, 0])]):
    ax = axes(fig, left, 42, 80, 147); hs = []
    for i, (s, _) in enumerate(LANG):
        for k, (t, name, mk, c, f) in enumerate(LEVEL):
            r = d.loc[(s, t, m)]; y = 3 - i + .27 - .27 * k
            assert lim[0] < r.low and r.high < lim[1]
            ax.plot([r.low, r.high], [y, y], color=c, lw=1.5, solid_capstyle="butt")
            h, = ax.plot(r.delta_pp, y, color=c, marker=mk, ms=5, mfc=f, mew=1.2, ls="")
            if i == 0:
                hs.append((h, name))
        if i:
            ax.axhline(3.5 - i, color=RULE, lw=.5, ls=(0, (1.5, 2)))
    ax.axvline(0, color=INK, lw=.8, zorder=0)
    ax.set(xlim=lim, ylim=(-.5, 3.5), xticks=ticks, yticks=range(4))
    ax.set_xticklabels([str(t).replace("-", "−") for t in ticks]); ax.set_yticklabels([n for _, n in LANG[::-1]] if j == 0 else [])
    ax.tick_params(axis="y", length=0, pad=4); ax.spines["left"].set_visible(False)
    ax.set_xlabel(lab); letter(fig, ax, "(%s)" % "ab"[j])
l, r = fig.axes[0].get_position().x0, fig.axes[1].get_position().x1
fig.legend([h for h, _ in hs], [n for _, n in hs], loc="lower center", ncol=3, bbox_to_anchor=((l + r) / 2, 191.5 / fig.H),
           handlelength=1.0, handletextpad=.4, columnspacing=1.4, borderpad=0, borderaxespad=0)
save(fig, "fig_language")
