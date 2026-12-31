"""Gain of MoTaR over NTS in every domain and task, in AUROC and in F1, measured from zero."""
from style import *

v = table("all").query("policy=='full'").set_index(["method", "task", "domain"])
RAID = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
HART = ["arxiv", "writing", "news", "essay"]
fig = canvas(TEXT, 144)
H, y0 = 88, 41
WIDTH = 85                                            # one width and one range, so a point of gain is equally long everywhere
seen = 0
for (task, name, left, width) in (("R2", "RAID", 46, WIDTH), ("H3", "HART L3", 179, WIDTH), ("H2", "HART L2", 273, WIDTH), ("H1", "HART L1", 367, WIDTH)):
    ds = RAID if task == "R2" else HART
    ax = axes(fig, left, y0, width, H)
    gain = {k: [100 * (v.loc[("crc", task, d), k] - v.loc[("r0", task, d), k]) for d in ds] for k in ("auc", "f1")}
    if task == "R2":
        order = np.argsort(gain["auc"])[::-1]                       # largest AUROC gain first
        ds = [ds[i] for i in order]; gain = {k: [g[i] for i in order] for k, g in gain.items()}
    pitch = H / len(ds)                                             # printed points for each row
    y = np.arange(len(ds))[::-1]
    off = 2.35 / pitch if task == "R2" else 4.3 / pitch
    size = 3.45 / pitch if task == "R2" else 7.2 / pitch
    assert 2 * off + size + .9 / pitch < .9                         # white space between neighboring domains
    a = ax.barh(y + off, gain["auc"], height=size, color=BLUE, lw=0)
    f = ax.barh(y - off, gain["f1"], height=size, color="white", edgecolor=BLUE, lw=.9)
    seen += len(ds)
    ax.axvline(0, color=INK, lw=.8)
    for i, g in zip(y, gain["f1"]):
        if g < 0:                                                   # the two losses, named on the plot
            ax.text(.6, i - off, f"F1 {g:.1f}".replace("-", "−"), ha="left", va="center")
    ax.set(xlim=(-1.1, 9), ylim=(-.5, len(ds) - .5), xticks=[0, 4, 8], yticks=y)
    ax.set_yticklabels([{"arxiv": "arXiv"}.get(d, d.capitalize()) for d in ds] if task in ("R2", "H3") else [])
    ax.tick_params(axis="y", length=0, pad=3); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Gain (pp)")
    letter(fig, ax, f"({'abcd'[('R2', 'H3', 'H2', 'H1').index(task)]}) {name}")
assert seen == 20
fig.legend([a, f], ["AUROC", "F1"], loc="lower center", ncol=2, bbox_to_anchor=((fig.axes[0].get_position().x0 + fig.axes[-1].get_position().x1) / 2, 132 / fig.H),
           handlelength=1.4, handleheight=.55, handletextpad=.5, columnspacing=1.4, borderpad=0, borderaxespad=0)
save(fig, "fig_domains")
