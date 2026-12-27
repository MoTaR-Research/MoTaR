"""AUROC by number of scored positions, one panel per task, one shared legend."""
from style import *

d = table("subgroups").query("split=='length'").set_index(["task", "subgroup", "method"])
bins = [("1..127", "1–127"), ("128..255", "128–255"), ("256..510", "256–510"), ("511", "511")]
fig = canvas(COLUMN, 312)
for j, (t, name) in enumerate([("R2", "(a) RAID"), ("H3", "(b) HART L3"), ("H2", "(c) HART L2"), ("H1", "(d) HART L1")]):
    row, col = divmod(j, 2)
    base = 151 * (1 - row)
    ax = axes(fig, 36 + col * 95, base + 72, 86, 74)
    a, = ax.plot(range(4), [d.auc[t, b, "r0"] for b, _ in bins], color=ORANGE, ls=(0, (4, 1.6)), marker="s", ms=4.8, mfc="white", mew=1.2, lw=1.4)
    m, = ax.plot(range(4), [d.auc[t, b, "crc"] for b, _ in bins], color=BLUE, marker="o", ms=5, lw=1.4)
    ax.axhline(.5, color=RULE, lw=.7, ls=(0, (2, 2)))
    ax.set(xlim=(-.4, 3.4), ylim=(.42, 1.0), xticks=range(4), yticks=[.5, .6, .7, .8, .9, 1.0])
    ax.set_xticklabels([n for _, n in bins], rotation=90)
    ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"] if col == 0 else [])
    if col == 0:
        ax.set_ylabel("AUROC")
    box = ax.get_position(); c = (box.x0 + box.x1) / 2
    fig.text(c, (base + 14) / fig.H, "Scored positions", ha="center", va="bottom"); fig.text(c, (base + 1) / fig.H, name, ha="center", va="bottom")
l, r = fig.axes[0].get_position().x0, fig.axes[1].get_position().x1
fig.legend([a, m], ["NTS", "MoTaR"], loc="lower center", ncol=2, bbox_to_anchor=((l + r) / 2, 299.5 / fig.H),
           handlelength=1.75, handletextpad=.4, columnspacing=1.2, borderpad=0, borderaxespad=0)
save(fig, "fig_length")
