"""AUROC by number of scored positions. Each row is a separate group of texts, so no line joins the rows."""
from style import *

d = table("subgroups").query("split=='length'").set_index(["task", "subgroup", "method"])
bins = [("1..127", "1–127"), ("128..255", "128–255"), ("256..510", "256–510"), ("511", "511")]
fig = canvas(COLUMN, 226)
PITCH = 14.5; TALL = 4 * PITCH
for j, (t, name) in enumerate([("R2", "(a) RAID"), ("H3", "(b) HART L3"), ("H2", "(c) HART L2"), ("H1", "(d) HART L1")]):
    row, col = divmod(j, 2)
    base = 42 if row else 142
    ax = axes(fig, 44 + col * 88, base, 60, TALL)
    for i, (b, _) in enumerate(bins):
        o, q = (d.auc[t, b, m] for m in ("r0", "crc")); n = int(d.n[t, b, "crc"]); y = 3 - i
        ax.plot([o, q], [y, y], color=RULE, lw=1, zorder=1)
        a, = ax.plot(o, y, ls="", marker="s", ms=6.2, mfc="white", mec=ORANGE, mew=1.3, zorder=2)
        m, = ax.plot(q, y, ls="", marker="o", ms=4.2, color=BLUE, zorder=3)
        ax.text(1.22, y, str(n), ha="right", va="center")
    ax.plot([.5, .5], [-.5, 3.5], color=RULE, lw=.8, ls=(0, (2, 2)), zorder=0)
    ax.set(xlim=(.43, 1.0), ylim=(-.5, 3.5), xticks=[.5, .75, 1.0], yticks=range(4))
    ax.set_yticklabels([n for _, n in bins[::-1]] if col == 0 else []); ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticklabels(["0.5", "0.75", "1"]); ax.spines["left"].set_visible(False)
    box = ax.get_position(); c = (box.x0 + box.x1) / 2
    ax.text(1.22, 3.62, "n", ha="right", va="bottom")
    if row:
        ax.set_xlabel("AUROC")
    fig.text(c, (1 if row else 142 - 27) / fig.H, name, ha="center", va="bottom")
l, r = fig.axes[0].get_position().x0, fig.axes[1].get_position().x1
fig.legend([a, m], ["NTS", "MoTaR"], loc="lower center", ncol=2, bbox_to_anchor=((l + r) / 2, 214.5 / fig.H),
           handlelength=1.0, handletextpad=.4, columnspacing=1.2, borderpad=0, borderaxespad=0)
save(fig, "fig_length")
