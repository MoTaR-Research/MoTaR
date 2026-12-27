"""AUROC for every domain and task, for NTS and MoTaR.
The symbols of a category sit side by side so that close values stay readable. Only x is shifted, never y."""
from style import *

a = table("all").query("policy=='full'")
d = a.set_index(["method", "task", "domain"]).auc
RAID = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
HART = ["arxiv", "writing", "news", "essay"]
lab = {"arxiv": "arXiv", "wiki": "Wiki"}
fig = canvas(TEXT, 183)
UNIT, x0 = 19.0, 36
SHIFT = {"r0": -.205, "crc": .205}               # fraction of a category, left to right as in the legend
for j, (t, ds) in enumerate([("R2", RAID), ("H3", HART), ("H2", HART), ("H1", HART)]):
    w = UNIT * len(ds)
    ax = axes(fig, x0, 72, w, 94); hs = []
    for m, name, col, mk, f in [("r0", "NTS", ORANGE, "s", "white"), ("crc", "MoTaR", BLUE, "o", BLUE)]:
        y = [d[m, t, k] for k in ds]
        h, = ax.plot(np.arange(len(ds)) + SHIFT[m], y, ls="", marker=mk, ms=4.9, color=col, mfc=f, mew=1.1, clip_on=False, zorder=3)
        assert np.array_equal(h.get_ydata(), y)
        hs.append((h, name))
    for i, k in enumerate(ds):
        ax.plot([i + SHIFT["r0"], i + SHIFT["crc"]], [d["r0", t, k], d["crc", t, k]], color=INK, lw=.9, zorder=1)
    ax.set(xlim=(-.6, len(ds) - .4), ylim=(.64, 1.0), xticks=range(len(ds)), yticks=[.7, .8, .9, 1.0])
    ax.set_xticklabels([lab.get(k, k.capitalize()) for k in ds], rotation=90)
    ax.set_yticklabels(["0.7", "0.8", "0.9", "1.0"] if j == 0 else [])
    if j == 0:
        ax.set_ylabel("AUROC")
    box = ax.get_position()
    for s, y in ((TASKS := {"R2": "RAID", "H3": "HART L3", "H2": "HART L2", "H1": "HART L1"})[t], 14), ("(%s)" % "abcd"[j], 1):
        fig.text((box.x0 + box.x1) / 2, y / fig.H, s, ha="center", va="bottom")
    x0 += w + 11
left, right = fig.axes[0].get_position().x0, fig.axes[-1].get_position().x1
fig.legend([h for h, _ in hs], [n for _, n in hs], loc="lower center", ncol=2, bbox_to_anchor=((left + right) / 2, 169 / fig.H),
           handlelength=1.0, handletextpad=.4, columnspacing=1.0, borderpad=0, borderaxespad=0)
save(fig, "fig_domains")
