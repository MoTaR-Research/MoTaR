"""Scoring path with explicit branch scaling, reflected offset and weighted addition. Words only, so no small subscripts."""
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

W, H = TEXT * 72, 158
fig = canvas(TEXT, H)
ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
FILL = "#dce7f4"


def box(x, yc, w, h, lines, new=False):
    ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=3", lw=1.3 if new else .8,
                                ec=BLUE if new else INK, fc=FILL if new else "white"))
    k = len(lines)
    for i, s in enumerate(lines):
        ax.text(x + w / 2, yc + (k - 1 - 2 * i) * 6.2, s, ha="center", va="center")


def line(*pts):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK, lw=.9, solid_capstyle="butt", solid_joinstyle="miter")


def arrow(*pts):
    if len(pts) > 2:
        line(*pts[:-1])
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5, lw=.9, color=INK, shrinkA=0, shrinkB=0))


F, R_, T_ = 134, 78, 22          # rows: forward, reflected, tail
MID = (F + R_) / 2
box(1, F, 60, 34, ["Observed", "tokens"])
box(1, MID - 28, 60, 34, ["Frozen", "LM"])
arrow((31, F - 17), (31, MID - 11))
box(79, F, 84, 34, ["Centered", "logit r"])
box(79, R_, 84, 34, ["Modal", "residual h"], True)
box(79, T_, 84, 34, ["Tail", "residual φ"], True)
b = MID - 28
line((61, b), (69, b)); line((61, F), (69, F)); line((69, F), (69, T_))
ax.plot([69, 69], [F, b], ls="", marker="o", ms=2.8, color=INK)
for y in (F, R_, T_):
    arrow((69, y), (78, y))
box(185, F, 134, 46, ["Forward branch", "mean of r − modal term,", "divided by its scale"])
box(185, R_, 134, 46, ["Reflected branch", "mean of −r − modal term,", "− offset, divided by its scale"])
box(185, T_, 134, 34, ["Mean of φ", "weighted by squared entropy"], True)
line((163, F), (174, F)); line((163, R_), (174, R_)); line((174, R_), (174, F))
ax.plot([174, 174], [F, R_], ls="", marker="o", ms=2.8, color=INK)
arrow((174, F), (184, F)); arrow((174, R_), (184, R_)); arrow((163, T_), (184, T_))
box(341, MID, 50, 34, ["Soft", "maximum"], True)
line((319, F), (330, F), (330, MID + 7)); arrow((330, MID + 7), (340, MID + 7))
line((319, R_), (330, R_), (330, MID - 7)); arrow((330, MID - 7), (340, MID - 7))
cx = 407
ax.add_patch(Circle((cx, MID), 7.2, fc="white", ec=INK, lw=.9)); ax.text(cx, MID - .6, "+", ha="center", va="center")
arrow((391, MID), (cx - 7.4, MID))
box(425, MID, 27.5, 34, ["Final", "score"])
arrow((cx + 7.2, MID), (424.5, MID))
arrow((319, T_), (cx, T_), (cx, MID - 7.4))
ax.text(362, T_ + 2.5, "times ¼", ha="center", va="bottom")
save(fig, "fig_pipeline")
