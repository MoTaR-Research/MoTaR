"""Ordered length strata. Points show different texts, not a prefix experiment."""
from results_style import *

d = table("subgroups").query("split=='length'").set_index(["task", "subgroup", "method"])
levels = ["1..127", "128..255", "256..510", "511"]
fig = canvas(TEXT, 125)
left, gap, base, h = 38, 11, 44, 64
w = (fig.W - left - 3*gap - 2)/4
for j, (task, label) in enumerate(zip(["R2", "H3", "H2", "H1"], ["RAID", "HART L3", "HART L2", "HART L1"])):
    ax = axes(fig, left + j*(w + gap), base, w, h)
    frame(ax)
    x = np.arange(4)
    a, b = [d.loc[[(task, k, m) for k in levels]] for m in ("crc","r0")]
    assert a.n.tolist() == b.n.tolist()
    assert a.n.sum() == (8000 if task == "H2" else 4000)
    ax.axhline(.5, color="#b2b5b9", lw=.54)
    other, = ax.plot(x, b.auc, color="#74787e", ls=TRACE_DASH, lw=1.05,
                     marker="s", ms=4.5, mew=.87, mfc="white", zorder=2)
    proposed, = ax.plot(x, a.auc, color=AZURE, ls="-", lw=1.35, marker="o", ms=4.3,
                        mec="white", mew=.52, zorder=3)
    ax.set(xlim=(-.47, 3.47), ylim=(.404, 1.025), xticks=x, yticks=[.5,.75,1])
    ax.set_xticklabels(["1", "128", "256", "511"])
    if not j:
        ax.set_yticklabels(["0.50", "0.75", "1.00"])
        ax.set_ylabel("AUROC", labelpad=1.5)
        put(fig, left-5, 20.5, "n", ha="right")
    else:
        ax.tick_params(labelleft=False)
    for k, n in enumerate(a.n):
        put(fig, left+j*(w+gap)+w*(k+.47)/3.94, 20.5, str(n))
    letter(fig, ax, f"({'abcd'[j]}) {label}", y=1.1)
key(fig, [proposed, other], ["MoTaR","NTS"], 0, fig.W, 112, spacing=2.2)
save(fig, "fig_length")
