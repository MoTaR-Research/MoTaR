"""Twenty paired domain effects, in percentage points on one shared scale."""
from results_style import *

v = table("all").query("policy=='full'").set_index(["method", "task", "domain"])
raid = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
hart = ["arxiv", "writing", "news", "essay"]
tasks = [("R2", "RAID", raid), ("H3", "HART L3", hart),
         ("H2", "HART L2", hart), ("H1", "HART L1", hart)]
fig = canvas(TEXT, 134)
left, base, h, gap = 30, 51, 66, 10
pitch = (fig.W - left - 3 * gap - 3) / 20
for j, (task, name, domains) in enumerate(tasks):
    x = np.arange(len(domains))
    w = len(domains) * pitch
    ax = axes(fig, left, base, w, h)
    frame(ax, edge="#676d70")
    d = v.loc[[("crc", task, s) for s in domains], ["auc", "f1"]].to_numpy()
    b = v.loc[[("r0", task, s) for s in domains], ["auc", "f1"]].to_numpy()
    values = (d - b) * 100
    assert values.shape == (len(domains), 2) and np.isfinite(values).all()
    assert values.min() > -1 and values.max() < 8.85
    for k, color in enumerate((CORAL, SKY)):
        ax.bar(x + (k - .5) * .373, values[:, k], width=.354, color=color,
               edgecolor="none", linewidth=0, zorder=2)
    ax.axhline(0, color="#414449", lw=.58, zorder=3)
    ax.set(xlim=(-.5, len(domains) - .5), ylim=(-1.3, 8.85), xticks=x,
           yticks=[0, 2, 4, 6, 8])
    names = [dict(arxiv="arXiv", abstracts="Abstr.").get(s, s.capitalize()) for s in domains]
    ax.set_xticklabels(names, ha="right", va="center", rotation=36, rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=4.7)
    ax.spines["bottom"].set_visible(False)
    if j:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_ylabel("Gain (pp)", labelpad=2.6)
    letter(fig, ax, f"({'abcd'[j]}) {name}", y=1.2)
    left += w + gap
key(fig, [Patch(fc=t) for t in (CORAL, SKY)], ["AUROC", "F1"], 0, fig.W, 121, spacing=2.3)
save(fig, "fig_domains")
