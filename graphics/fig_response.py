"""Exact response of each branch to a top choice, and the kernel behind the tail residual. No measured data."""
import sys
from style import *
sys.path.insert(0, str(HERE.parent / "code"))
from motar import Config, rank_residual

c = Config()
fig = canvas(COLUMN, 232)
ax = axes(fig, 36, 139, 178, 79)
t = np.linspace(0, 1, 401); hs = []
for h, st, w in ((.25, "-", 1.9), (1, (0, (5, 1.6)), 1.5), (3, (0, (1.2, 1.6)), 1.7)):
    up = 1 - 3 * t**2 * c.head_plus / (1 + h); down = -(1 + 3 * t**2 * c.head_minus / (1 + h))
    k, = ax.plot(t, up, color=MODE, ls=st, lw=w); ax.plot(t, down, color=MODE, ls=st, lw=w); hs.append(k)
    if h == .25:
        ax.fill_between(t, 1, up, color="#dcecef", lw=0, zorder=0); ax.fill_between(t, -1, down, color="#dcecef", lw=0, zorder=0)
        cross = np.sqrt((1 + h) / (3 * c.head_plus)); assert .91 < cross < .92 and up[-1] < 0
for y in (1, -1):
    ax.plot([0, 1], [y, y], color=RULE, lw=.9, zorder=0)
ax.axhline(0, color=INK, lw=.7, zorder=0)
ax.text(.02, 1.16, "Forward", ha="left", va="bottom"); ax.text(.02, -1.75, "Reflected", ha="left", va="top")
ax.set(xlim=(0, 1), ylim=(-6, 2.3), xticks=[0, .25, .5, .75, 1], yticks=[-5, -3, -1, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_yticklabels(["−5", "−3", "−1", "1"])
ax.set_xlabel("Position in the text"); ax.set_ylabel("Response / γ")
legend(fig, ax, hs, ["H = 0.25", "H = 1", "H = 3"], 3, columnspacing=1.2, handlelength=2.0)
letter(fig, ax, "(a)", 98)

ax = axes(fig, 36, 42, 178, 40)
u = np.linspace(0, 1, 801); k = c.order
point = np.sqrt(2 * k + 1) / k * (1 - (k + 1) * u**k)
zero = (k + 1) ** (-1 / k); assert abs(zero - .7598) < 1e-4
ax.axhline(0, color=INK, lw=.7, zorder=0)
ax.fill_between(u, 0, point, where=u >= zero, color="#f4dfe5", lw=0, zorder=0)
curve, = ax.plot(u, point, color=TAIL, lw=1.7, zorder=3)
for left, right in ((0, .5), (.8, 1)):
    value = float(rank_residual(np.array([left]), np.array([right - left]), k)[0])
    bar, = ax.plot([left, right], [value, value], color="#b4bcc3", lw=5, solid_capstyle="butt", zorder=1)
ax.plot([zero, zero], [0, -.55], color=INK, lw=.7); ax.text(zero - .012, -.45, "0.76", ha="right", va="top")
ax.set(xlim=(0, 1), ylim=(-4.4, 1.1), xticks=[0, .25, .5, .75, 1], yticks=[-4, -2, 0])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_yticklabels(["−4", "−2", "0"])
ax.set_xlabel("Cumulative probability u"); ax.set_ylabel("Tail value")
legend(fig, ax, [curve, bar], ["At one u", "Mean over an interval"], 2, handlelength=1.6, columnspacing=1.2, gap=2)
letter(fig, ax, "(b)", 1)
save(fig, "fig_response")
