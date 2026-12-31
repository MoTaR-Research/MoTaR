"""AUROC on RAID by listed perturbation. Both scores share one line per row, nested so that neither hides the other."""
from style import *

d = table("subgroups").query("split=='perturbation'").pivot(index="subgroup", columns="method", values="auc")
lab = {"none": "None", "alternative_spelling": "Spelling variant", "article_deletion": "Article deletion", "homoglyph": "Homoglyph",
       "insert_paragraphs": "Paragraph breaks", "number": "Number swap", "paraphrase": "Paraphrase", "perplexity_misspelling": "Misspelling",
       "synonym": "Synonym", "upper_lower": "Case swap", "whitespace": "Whitespace", "zero_width_space": "Zero-width space"}
assert set(d.index) == set(lab)
gain = 100 * (d["crc"] - d["r0"])
order = ["none"] + list(gain.drop("none").sort_values(ascending=False).index)
fig = canvas(COLUMN, 206)
ax = axes(fig, 80, 29, 102, 160)
for i, k in enumerate(order):
    y = len(order) - 1 - i + (.45 if k == "none" else 0) - (.45 if gain[k] < 0 else 0)
    ax.plot([d.r0[k], d.crc[k]], [y, y], color=RULE, lw=1.1, zorder=1)
    a, = ax.plot(d.r0[k], y, ls="", marker="s", ms=6.6, mfc="white", mec=ORANGE, mew=1.3, zorder=2)
    b, = ax.plot(d.crc[k], y, ls="", marker="o", ms=4.2, color=BLUE, zorder=3)
    ax.text(.545, y, lab[k], ha="right", va="center")
    ax.text(1.145, y, f"{gain[k]:+.1f}".replace("-", "−"), ha="right", va="center")
ax.text(1.145, 12.0, "pp", ha="right", va="bottom")
ax.set(xlim=(.57, 1.0), ylim=(-1.0, 12.0), xticks=[.6, .7, .8, .9, 1.0], yticks=[])
ax.set_xticklabels(["0.6", "0.7", "0.8", "0.9", "1"]); ax.spines["left"].set_visible(False)
ax.set_xlabel("AUROC")
legend(fig, ax, [a, b], ["NTS", "MoTaR"], 2, handlelength=1.0, gap=3)
save(fig, "fig_perturbation")
