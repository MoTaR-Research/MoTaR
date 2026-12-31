"""Five detectors on the RAID perturbation, decoding and repetition strata."""
from results_style import *

d = table("raid_conditions")
cols = [("crc", "MoTaR", CORAL), ("r0", "NTS", PLUM),
        ("binoculars", "Binoculars", SKY), ("fast", "Fast-DetectGPT", SEA),
        ("irm", "IRM", NAVY)]
attack = [("none", "None"), ("zero_width_space", "Zero-width"),
          ("homoglyph", "Homoglyph"), ("whitespace", "Whitespace"),
          ("insert_paragraphs", "Paragraphs"), ("perplexity_misspelling", "Misspelling"),
          ("number", "Number"), ("alternative_spelling", "Spelling"),
          ("article_deletion", "Deletion"), ("upper_lower", "Case"),
          ("paraphrase", "Paraphrase"), ("synonym", "Synonym")]
facets = [("attack", "(a) Perturbation", attack),
          ("decoding", "(b) Decoding", [("greedy", "Greedy"), ("sampling", "Sampling")]),
          ("repetition_penalty", "(c) Penalty", [("no", "No"), ("yes", "Yes")])]
fig = canvas(TEXT, 144)
for j, (keyname, caption, selection) in enumerate(facets):
    left, w = [(31,267),(309,62),(388,62)][j]
    ax = axes(fig, left, 51, w, 62)
    frame(ax)
    names, labels = zip(*selection)
    src = d[d.factor == keyname]
    m = ordered(src, ("group", list(names)), ("method",[t[0]for t in cols]),"auc")
    assert m.shape == (len(selection), len(cols)) and np.all((.35 < m) & (m <= 1))
    unit = .167 if not j else .15
    for k, (_, _, c) in enumerate(cols):
        ax.bar(np.arange(len(selection)) + (k-2)*unit, m[:, k] - .35, bottom=.35,
               width=unit*.953, color=c, lw=0)
    ax.set(xlim=(-.5, len(selection)-.5), ylim=(.35, 1.006),
           xticks=np.arange(len(selection)), yticks=[.4,.6,.8,1.])
    ax.set_xticklabels(labels, ha="right" if j!=2 else "center",
                       va="center" if j!=2 else "top", rotation=[34,32,0][j],
                       rotation_mode="anchor")
    ax.tick_params(axis="x",length=0,pad=5.5)
    if not j:
        ax.set_ylabel("AUROC",labelpad=1.4)
    else:
        ax.tick_params(labelleft=False, left=False)
        ax.spines["left"].set_visible(False)
    for i, val in enumerate(100*(m[:,0] - m[:,1])):
        put(fig, left + (i+.5)*w/len(selection), 120, f"{val:.1f}".replace("-", "−"))
    letter(fig, ax, caption, y=1.4)
put(fig, 27, 120, "Δ", ha="right")
key(fig, [Patch(fc=c) for _,_,c in cols], [lab for _,lab,_ in cols],
    0,fig.W,131,spacing=1.52)
save(fig, "fig_perturbation")
