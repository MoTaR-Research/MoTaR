"""Class means vs. text position, and paired effects of each term on ranking."""
from results_style import *

d = table("deciles").query("domain=='ALL'")
hart = d[(d.split == "H_test") & (d.task == "version")]
evo = d[d.split == "E_all"]
fig = canvas(TEXT, 137)
base, height = 40, 79
pos = np.arange(1, 11)
panels = [(hart, "G", "H", "(a) HART"), (hart, "G-edit", "H-edit", "(b) HART edited"),
          (evo, "1", "0", "(c) EvoBench")]
# Average of 3t² within each tenth. The small staircase sits below all traces.
wt = np.diff(np.arange(11, dtype=float) ** 3) / 100
assert np.isclose(wt.mean(), 1.)
for j, (part, machine, human, lab) in enumerate(panels):
    ax = axes(fig, 29 + 94 * j, base, 86, height)
    frame(ax, box=True, lw=.5, edge="#6e7175")
    def means(k):
        rows = part[part.label.astype(str) == k].sort_values("decile")
        np.testing.assert_array_equal(rows.decile, pos)
        return 100 * rows["head"].to_numpy()
    a, b = means(machine), means(human)
    assert min(a.min(), b.min()) > -6 and max(a.max(), b.max()) < 7
    ax.axhline(0, lw=.5, color="#84878a", zorder=0)
    delta = ax.fill_between(pos, a, b, color="#d0d0d0", linewidth=0, zorder=1)
    line_m, = ax.plot(pos, a, color="#de4437", lw=1.15, zorder=3)
    line_h, = ax.plot(pos, b, color="#3779b4", ls=TRACE_DASH, lw=1.2, zorder=4)
    ax.stairs(-8.04 + 1.8 * wt / wt.max(), np.arange(.5, 11),
              baseline=-8.04, color="#cab7d9", lw=0, fill=True)
    ax.set(xlim=(.5, 10.5), ylim=(-8.05, 7.55), xticks=[1, 4, 7, 10], yticks=[-6, -3, 0, 3, 6])
    if j == 0:
        ax.set_ylabel("Mean bh (× 100)", labelpad=1.5)
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlabel("Text decile", labelpad=1.7)
    letter(fig, ax, lab, y=1.4)
key(fig, [line_m, line_h, delta, Patch(fc="#cab7d9")],
    ["Machine", "Human", "Gap", "3t²"], 8, 310, 124, spacing=1.1)

a = table("ablation_paired").query("statistic=='auc'").set_index(["reference", "task"])
px = table("paired_extensions").set_index("contrast")
trial = table("evo_mechanism").query("domain=='ALL'").set_index("method").auc
ax = axes(fig, 334, base, 118, height)
frame(ax)
ax.axhline(0, color="#434649", lw=.6)
for k, ref in enumerate(("no_mode", "no_tail")):
    effects = [a.loc[(ref, t), ["delta_pp", "low", "high"]].to_numpy(float)
               for t in ("R2", "H3", "H2", "H1")]
    e = px.loc["Evo_AUROC_crc_minus_" + ref]
    assert abs(e.delta_pp - 100 * (trial.crc - trial[ref])) < 1e-9
    effects.append(e[["delta_pp", "lower_pp", "upper_pp"]].to_numpy(float))
    point, lo, hi = np.array(effects).T
    assert lo.min() > -2.55 and hi.max() < 4.25 and (lo <= point).all() and (hi >= point).all()
    centers = np.arange(5) + (k - .5) * .397
    ax.bar(centers, point, width=.368, color=(CORAL, SKY)[k], lw=0)
    ax.errorbar(centers, point, yerr=[point - lo, hi - point], fmt="none",
                capsize=1.7, capthick=.8, elinewidth=.83, ecolor="#32343b", zorder=5)
ax.set(xlim=(-.54, 4.52), ylim=(-2.55, 4.25), xticks=np.arange(5), yticks=[-2, 0, 2, 4])
ax.set_xticklabels(["RAID", "L3", "L2", "L1", "Evo"])
ax.set_xlabel("Full − removed (pp)", labelpad=1.7)
letter(fig, ax, "(d) AUROC", y=1.4)
key(fig, [Patch(fc=c) for c in (CORAL, SKY)], ["Modal", "Tail"], 329, 453, 124, length=1.25, spacing=1.05)
save(fig, "fig_mechanism")
