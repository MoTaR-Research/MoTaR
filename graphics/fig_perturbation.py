"""AUROC on RAID by listed perturbation. The two scores sit on separate lines of a row, with the change printed at the right."""
from style import *

d = table("subgroups").query("split=='perturbation'").pivot(index="subgroup", columns="method", values="auc")
lab = {"none": "None", "alternative_spelling": "Spelling variant", "article_deletion": "Article deletion", "homoglyph": "Homoglyph",
       "insert_paragraphs": "Paragraph breaks", "number": "Number swap", "paraphrase": "Paraphrase", "perplexity_misspelling": "Misspelling",
       "synonym": "Synonym", "upper_lower": "Case swap", "whitespace": "Whitespace", "zero_width_space": "Zero-width space"}
assert set(d.index) == set(lab)
gain = 100 * (d["crc"] - d["r0"])
order = ["none"] + list(gain.drop("none").sort_values(ascending=False).index)
fig = canvas(COLUMN, 254)
ax = axes(fig, 80, 29, 100, 196)
for i, k in enumerate(order):
    y = len(order) - 1 - i
    a, = ax.plot(d.r0[k], y + .2, ls="", marker="s", ms=5, mfc="white", mec=ORANGE, mew=1.3)
    b, = ax.plot(d.crc[k], y - .2, ls="", marker="o", ms=5.2, color=BLUE)
    ax.plot([d.r0[k], d.crc[k]], [y + .2, y - .2], color=RULE, lw=.9, zorder=1)
    ax.text(1.135, y, f"{gain[k]:+.1f}".replace("-", "−"), ha="right", va="center")
ax.text(1.135, 11.75, "Change (pp)", ha="right", va="bottom")
ax.set(xlim=(.57, 1.0), ylim=(-.6, 11.6), xticks=[.6, .8, 1.0], yticks=range(12))
ax.set_yticklabels([lab[k] for k in order[::-1]]); ax.tick_params(axis="y", length=0, pad=4)
ax.set_xlabel("AUROC")
legend(fig, ax, [a, b], ["NTS", "MoTaR"], 2, handlelength=1.0, gap=16)
save(fig, "fig_perturbation")
