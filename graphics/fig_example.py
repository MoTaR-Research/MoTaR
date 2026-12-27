"""Two texts with one likelihood at every temperature. Exact arithmetic, no measured data."""
from style import *

z = np.array([0., -1., -2.]); p = np.exp(z); p /= p.sum()
hi = np.cumsum(p); lo = hi - p
u = np.r_[0, hi[:-1], 1]
B = np.clip((u[None] - lo[:, None]) / p[:, None], 0, 1) - u
A_, B_ = [0, 2], [1, 1]
assert np.isclose(z[A_].mean(), z[B_].mean())
gap = (B[A_].mean(0) - B[B_].mean(0))[1:-1]
assert np.allclose(gap, [.5, -.5])

fig = canvas(COLUMN, 148)
ax = axes(fig, 36, 31, 178, 98)
ax.axhline(0, color=RULE, lw=.7)
for x in hi[:2]:
    ax.plot([x, x], [-.72, .2], color=RULE, lw=.7, ls=(0, (2, 2)))
a, = ax.plot(u, B[A_].mean(0), color=BLUE, lw=1.6, marker="o", ms=5)
b, = ax.plot(u, B[B_].mean(0), color=ORANGE, lw=1.6, ls=(0, (4, 1.6)), marker="s", ms=5, mfc="white", mew=1.2)
ax.text(hi[0] / 2, .2, "mode", ha="center", va="bottom")
ax.text((hi[0] + hi[1]) / 2, .2, "middle", ha="center", va="bottom")
ax.text(1.0, .2, "last", ha="center", va="bottom")
ax.set(xlim=(-.02, 1.04), ylim=(-.75, .34), xticks=[0, .25, .5, .75, 1], yticks=[-.6, -.4, -.2, 0, .2])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_yticklabels(["−0.6", "−0.4", "−0.2", "0", "0.2"])
ax.set_xlabel("Cumulative probability, likeliest token first")
ax.set_ylabel("Mean residual")
legend(fig, ax, [a, b], ["A: first, last", "B: middle twice"], 2, handlelength=1.75, columnspacing=1.0)
save(fig, "fig_example")
