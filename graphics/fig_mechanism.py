"""Modal term by position for HART drafts and EvoBench texts, and AUROC change from including each term."""
from style import *

d = table("deciles"); d = d[d.domain == "ALL"]
hart = d[(d.split == "H_test") & (d.task == "version")]; evo = d[d.split == "E_all"]
fig = canvas(TEXT, 180)
x = np.arange(1, 11)
DASH = (0, (4, 1.6))
ENC = {"machine": (PURPLE, "-", "o", PURPLE), "machine, edited": (PURPLE, DASH, "o", "white"),
       "human": (OCHRE, "-", "s", OCHRE), "human, edited": (OCHRE, DASH, "s", "white")}
panels = [(36, "(a) HART", hart, {"G": "machine", "G-edit": "machine, edited", "H": "human", "H-edit": "human, edited"}),
          (166, "(b) EvoBench", evo, {"1": "machine", "0": "human"})]
hs = {}; pair = []
for j, (left, name, src, keys) in enumerate(panels):
    ax = axes(fig, left, 43, 116, 104)
    for key, role in keys.items():
        c, st, m, f = ENC[role]
        y = 100 * src[src.label.astype(str) == key].sort_values("decile")["head"].to_numpy(); assert len(y) == 10
        hs[role], = ax.plot(x, y, color=c, ls=st, marker=m, ms=4.6, mfc=f, mew=1.1, lw=1.3)
    ax.axhline(0, color=RULE, lw=.7, zorder=0)
    ax.set(xlim=(.4, 10.6), ylim=(-6.6, 7.6), xticks=[1, 4, 7, 10], yticks=[-6, -3, 0, 3, 6])
    ax.set_yticklabels(["−6", "−3", "0", "3", "6"] if j == 0 else [])
    ax.set_xlabel("Position (decile)")
    if j == 0:
        ax.set_ylabel("Modal term (× 100)")
    letter(fig, ax, name); pair.append(ax)
l, r = pair[0].get_position().x0, pair[1].get_position().x1
order = ["machine", "machine, edited", "human", "human, edited"]
fig.legend([hs[k] for k in order], [k.capitalize() for k in order], loc="lower center", ncol=2, bbox_to_anchor=((l + r) / 2, 150 / fig.H),
           handlelength=1.75, handletextpad=.4, columnspacing=1.2, labelspacing=.22, borderpad=0, borderaxespad=0)

ax = axes(fig, 328, 43, 122, 104); hh = []
a = table("ablation_paired").query("statistic=='auc'").set_index(["reference", "task"])
px = table("paired_extensions").set_index("contrast")
ev = table("evo_mechanism").query("domain=='ALL'").set_index("method").auc
for key, lab, m, f, off in [("no_mode", "Modal term", "o", INK, -.17), ("no_tail", "Tail term", "D", "white", .17)]:
    for i, t in enumerate(["R2", "H3", "H2", "H1"]):
        q = a.loc[(key, t)]
        ax.plot([i + off] * 2, [q.low, q.high], color=INK, lw=1.3)
        h, = ax.plot(i + off, q.delta_pp, color=INK, marker=m, ms=5.4, ls="", mfc=f, mew=1.2)
    e = px.loc["Evo_AUROC_crc_minus_" + key]; assert abs(e.delta_pp - 100 * (ev["crc"] - ev[key])) < 1e-9
    ax.plot([4 + off] * 2, [e.lower_pp, e.upper_pp], color=INK, lw=1.3)
    ax.plot(4 + off, e.delta_pp, color=INK, marker=m, ms=5.4, ls="", mfc=f, mew=1.2)
    hh.append((h, lab))
ax.axhline(0, color=RULE, lw=.7, zorder=0)
ax.set(xlim=(-.5, 4.5), ylim=(-2.7, 4.3), xticks=range(5), yticks=[-2, 0, 2, 4])
ax.set_yticklabels(["−2", "0", "2", "4"]); ax.set_xticklabels(["RAID", "L3", "L2", "L1", "Evo"])
ax.set_xlabel("Task"); ax.set_ylabel("AUROC gain (pp)")
legend(fig, ax, [h for h, _ in hh], [n for _, n in hh], 2, handlelength=1.0)
letter(fig, ax, "(c)")
save(fig, "fig_mechanism")
