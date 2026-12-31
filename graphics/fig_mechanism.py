"""Unweighted modal term by position for HART drafts and EvoBench texts, and the AUROC effect of each term."""
from style import *

d = table("deciles"); d = d[d.domain == "ALL"]
hart = d[(d.split == "H_test") & (d.task == "version")]; evo = d[d.split == "E_all"]
fig = canvas(TEXT, 146)
x = np.arange(1, 11); BASE, TALL = 42, 88
ENC = {"M": (PURPLE, "-", "o", PURPLE), "M-edit": (PURPLE, DASH, "o", "white"), "H": (OCHRE, "-", "s", OCHRE), "H-edit": (OCHRE, DASH, "s", "white")}
panels = [(36, 128, "(a) HART", hart, {"G": "M", "G-edit": "M-edit", "H": "H", "H-edit": "H-edit"}), (176, 112, "(b) EvoBench", evo, {"1": "M", "0": "H"})]
weight = np.array([((k + 1) ** 3 - k**3) / 100 for k in range(10)])        # mean of 3t^2 in each tenth
assert np.isclose(weight.mean(), 1)
hs = {}; pair = []
for j, (left, width, name, src, keys) in enumerate(panels):
    ax = axes(fig, left, BASE, width, TALL)
    ax.bar(x, 2.1 * weight / weight.max(), bottom=-8.4, width=1, color=PALE, lw=0, zorder=0)
    ax.axhline(0, color=RULE, lw=.7, zorder=1)
    for key, role in keys.items():
        c, st, m, f = ENC[role]
        y = 100 * src[src.label.astype(str) == key].sort_values("decile")["head"].to_numpy(); assert len(y) == 10
        hs[role], = ax.plot(x, y, color=c, ls=st, marker=m, ms=4.4, mfc=f, mew=1.1, lw=1.4, zorder=3)
    ax.set(xlim=(.4, 10.6), ylim=(-8.4, 7.6), xticks=[1, 4, 7, 10], yticks=[-6, -3, 0, 3, 6])
    ax.set_yticklabels(["−6", "−3", "0", "3", "6"] if j == 0 else [])
    ax.set_xlabel("Tenth of the text")
    if j == 0:
        ax.set_ylabel("Unweighted bh (× 100)")
    ax.text(.8, -7.75, "3t²", ha="left", va="center", color=MID)
    letter(fig, ax, name); pair.append(ax)
l, r = pair[0].get_position().x0, pair[1].get_position().x1
fig.legend([hs[k] for k in ("H", "H-edit", "M-edit", "M")], ["H", "H-edit", "M-edit", "M"], loc="lower center", ncol=4, bbox_to_anchor=((l + r) / 2, (BASE + TALL + 4) / fig.H),
           handlelength=1.9, handletextpad=.45, columnspacing=2.0, borderpad=0, borderaxespad=0)

ax = axes(fig, 338, BASE, 112, TALL); hh = []
a = table("ablation_paired").query("statistic=='auc'").set_index(["reference", "task"])
px = table("paired_extensions").set_index("contrast")
ev = table("evo_mechanism").query("domain=='ALL'").set_index("method").auc
for key, lab, m, c, off in [("no_mode", "Modal", "o", MODE, .17), ("no_tail", "Tail", "D", TAIL, -.17)]:
    points = [a.loc[(key, t)][["delta_pp", "low", "high"]].to_numpy(float) for t in ["R2", "H3", "H2", "H1"]]
    e = px.loc["Evo_AUROC_crc_minus_" + key]; assert abs(e.delta_pp - 100 * (ev["crc"] - ev[key])) < 1e-9
    points.append(e[["delta_pp", "lower_pp", "upper_pp"]].to_numpy(float))
    for i, (point, low, high) in enumerate(points):
        ax.plot([low, high], [4 - i + off] * 2, color=c, lw=1.5, solid_capstyle="butt")
        h, = ax.plot(point, 4 - i + off, color=c, marker=m, ms=5, ls="", mfc=c if m == "o" else "white", mew=1.3)
    hh.append((h, lab))
ax.axvline(0, color=INK, lw=.8, zorder=0)
ax.axhline(.5, color=RULE, lw=.6, ls=(0, (1.5, 2)))
ax.set(ylim=(-.5, 4.5), xlim=(-2.8, 4.3), yticks=range(5), xticks=[-2, 0, 2, 4])
ax.set_xticklabels(["−2", "0", "2", "4"]); ax.set_yticklabels(["Evo", "L1", "L2", "L3", "RAID"])
ax.tick_params(axis="y", length=0, pad=4); ax.spines["left"].set_visible(False)
ax.set_xlabel("Full − removed (pp)")
legend(fig, ax, [h for h, _ in hh], [n for _, n in hh], 2, handlelength=1.0, gap=4)
letter(fig, ax, "(c)")
save(fig, "fig_mechanism")
