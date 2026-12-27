"""Change from NTS to MoTaR on non-English HART news with English directions and thresholds."""
from style import *

d = table("transfer_intervals").set_index(["split", "task", "metric"])
fig = canvas(COLUMN, 272)
for j, (m, lab, base) in enumerate([("auc", "AUROC change (pp)", 130), ("f1", "F1 change (pp)", 0)]):
    ax = axes(fig, 42, base + 43, 172, 84); hs = []
    for t, name, c, mk, f, off in [("H3", "Level 3", PURPLE, "o", PURPLE, -.22), ("H2", "Level 2", OCHRE, "s", "white", 0), ("H1", "Level 1", TEAL, "^", "white", .22)]:
        for i, s in enumerate(["X_ar", "X_zh", "X_fr", "X_es"]):
            r = d.loc[(s, t, m)]
            ax.plot([i + off] * 2, [r.low, r.high], color=c, lw=1.4)
            h, = ax.plot(i + off, r.delta_pp, color=c, marker=mk, ms=5.2, mfc=f, mew=1.2, ls="")
        hs.append((h, name))
    ax.axhline(0, color=RULE, lw=.7, zorder=0)
    ax.set(xlim=(-.5, 3.5), xticks=range(4)); ax.set_xticklabels(["Arabic", "Chinese", "French", "Spanish"])
    if m == "auc":
        ax.set(ylim=(-4.4, 6.6), yticks=[-4, -2, 0, 2, 4, 6]); ax.set_yticklabels(["−4", "−2", "0", "2", "4", "6"])
    else:
        ax.set(ylim=(-18, 7), yticks=[-15, -10, -5, 0, 5]); ax.set_yticklabels(["−15", "−10", "−5", "0", "5"])
    ax.set_xlabel("Language"); ax.set_ylabel(lab)
    letter(fig, ax, "(%s)" % "ab"[j], base + 1)
box = fig.axes[0].get_position()
fig.legend([h for h, _ in hs], [n for _, n in hs], loc="lower center", ncol=3, bbox_to_anchor=((box.x0 + box.x1) / 2, 259.5 / fig.H),
           handlelength=1.0, handletextpad=.4, columnspacing=1.2, borderpad=0, borderaxespad=0)
save(fig, "fig_language")
