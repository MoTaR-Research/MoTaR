"""Two sequences with one likelihood at every temperature. Exact arithmetic, no measured data."""
from style import *

z = np.array([0., -1., -2.]); p = np.exp(z); p /= p.sum()
hi = np.cumsum(p); lo = hi - p
u = np.r_[0, hi[:-1], 1]
B = np.clip((u[None] - lo[:, None]) / p[:, None], 0, 1) - u
A_, B_ = [0, 2], [1, 1]
assert np.isclose(z[A_].mean(), z[B_].mean())
a, b = B[A_].mean(0), B[B_].mean(0)
assert np.allclose((a - b)[1:-1], [.5, -.5]) and np.allclose(-np.diff(z), 1)

fig = canvas(COLUMN, 155)
X = dict(xlim=(-.025, 1.03))
top = axes(fig, 36, 100, 178, 36)                     # two token strips on the probability axis of the curves
for y, name in ((1, "A"), (0, "B")):
    for j, tone in enumerate(("#c9d0d6", "#e3e7ea", "#f3f5f6")):
        top.barh(y, p[j], left=lo[j], height=.74, color=tone, edgecolor="white", lw=.8)
mid = (lo + hi) / 2
mk_a = dict(ls="", marker="o", ms=5.4, color=INK)
mk_b = dict(ls="", marker="s", ms=5.4, color=MID, mfc="white", mew=1.3)
top.plot(mid[A_], [1, 1], **mk_a)
top.plot(mid[1] + np.array([-.045, .045]), [0, 0], **mk_b)
top.set(ylim=(-.5, 2.35), yticks=[1, 0], xticks=[], **X); top.set_yticklabels(["A", "B"])
top.tick_params(axis="y", length=0, pad=6)
for s in top.spines.values():
    s.set_visible(False)
for x, s in zip(mid, ("first", "middle", "last")):
    top.text(x, 1.52, s, ha="center", va="bottom")

ax = axes(fig, 36, 29, 178, 69)
ax.axhline(0, color=RULE, lw=.7)
la, = ax.plot(u, a, color=INK, lw=1.6, marker="o", ms=5)
lb, = ax.plot(u, b, color=MID, lw=1.6, ls=DASH, marker="s", ms=5, mfc="white", mew=1.3)
for x, y0, y1, color, s, at, side in ((hi[0], b[1], a[1], MODE, "+0.5", (hi[0] - .03, -.42), "right"), (hi[1], a[2], b[2], TAIL, "−0.5", (hi[1], -.6), "center")):
    ax.annotate("", (x, y1 - .045), (x, y0 + .045), arrowprops=dict(arrowstyle="<|-|>", mutation_scale=7, lw=1.3, color=color, shrinkA=0, shrinkB=0))
    ax.text(*at, s, color=color, ha=side, va="center")
for x, low in ((hi[0], b[1]), (hi[1], a[2])):          # boundaries run from the strips to the lower curve
    ax.plot([x, x], [low, .2], color=RULE, lw=.6, ls=(0, (1.5, 2)), zorder=0)
ax.set(ylim=(-.78, .2), xticks=[0, .25, .5, .75, 1], yticks=[-.6, -.3, 0], **X)
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_yticklabels(["−0.6", "−0.3", "0"])
ax.set_xlabel("Cumulative probability, likeliest token first"); ax.set_ylabel("Residual")
legend(fig, top, [la, lb], ["A: first, last", "B: middle twice"], 2, gap=5)
save(fig, "fig_example")
