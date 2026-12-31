"""Normalized branch response, tail kernel, and empirical prevalence of their negative regions."""

from comparisons import *
import sys

sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE / "pipeline"))
from motar import Config, rank_residual
import example

cfg = Config()
fig = canvas(COLUMN, 224)
pos = np.linspace(0, 1, 501)
sty = [(0.25, "-", MODE), (1, TRACE_DASH, "#31889c"), (3, (0, (1, 1.2)), "#5e9da8")]
hs = []
for j, (sign, lam, yl, yt, lab) in enumerate(
    [
        (1, cfg.head_plus, (-0.39, 1.28), [0, 0.5, 1], "(a) Forward"),
        (-1, cfg.head_minus, (-6.22, -0.35), [-6, -4, -2], "(b) Reflected"),
    ]
):
    ax = axes(fig, 29 + 105 * j, 144, 80, 59)
    frame(ax, box=True)
    ax.axhline(sign, lw=0.75, color="#888f98")
    if j == 0:
        ax.axhline(0, lw=0.65, color="#70757b")
    for i, (entropy, style, col) in enumerate(sty):
        value = sign - 3 * lam * pos**2 / (1 + entropy)
        (line,) = ax.plot(pos, value, lw=1.25 if i < 2 else 1.5, ls=style, color=col)
        if j == 0:
            hs.append(line)
        if i == 0:
            ax.fill_between(pos, value, sign, color="#d8eaec", lw=0, zorder=0)
    ax.set(xlim=(0, 1), ylim=yl, yticks=yt, xticks=[0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    if j == 0:
        ax.set_yticklabels(["0", ".5", "1"])
        ax.set_ylabel("Response / γ", labelpad=1.9)
        crossing = np.sqrt((1 + sty[0][0]) / (3 * lam))
        ax.plot(crossing, 0, "o", ms=4, mfc=sty[0][2], mec="white", mew=0.5)
        ax.annotate(
            f"{crossing:.2f}",
            (crossing, 0),
            xytext=(0.26, 0.23),
            textcoords="data",
            ha="center",
            va="center",
            color=sty[0][2],
            arrowprops=dict(arrowstyle="-", lw=0.67, color=sty[0][2], shrinkA=1, shrinkB=2.4),
        )
    ax.set_xlabel("Position t", labelpad=1.7)
    letter(fig, ax, lab, 104)
key(fig, hs, ["H = 0.25", "H = 1", "H = 3"], 0, fig.W, 211, length=1.53, spacing=1.07)
ax = axes(fig, 29, 42, 80, 45)
frame(ax, box=True)
u = np.linspace(0, 1, 701)
zero = (1 + cfg.order) ** (-1 / cfg.order)
z = rank_residual(u, np.zeros_like(u), cfg.order)
_, lo, hi, phi = example.rows()
j = int(np.argmax(example.F["rank_min"]))
k = example.OBSERVED[j]
ax.axhline(0, color="#555f68", lw=0.58)
ax.fill_between(u, z, 0, where=(u >= zero), fc="#f4d3dc", lw=0)
(line,) = ax.plot(u, z, lw=1.32, color=TAIL)
ax.plot([lo[j, k], hi[j, k]], [phi[j, k]] * 2, lw=3.0, color="#24364d",zorder=4, solid_capstyle="butt")
ax.plot(zero, 0, "o", ms=3.9, mew=0.57, mfc=TAIL, mec="white")
# Two leaders, each attached to the measured interval or analytic zero.
ax.plot([.68,zero],[-2.35,-.23],color=TAIL,lw=.61)
ax.text(.605,-3.16,f"{zero:.2f}",color=TAIL,ha="center",va="center")
mid=(lo[j,k]+hi[j,k])/2
ax.plot([.38,mid],[-1.25,phi[j,k]-.18],lw=.66,color=INK)
ax.text(.27,-1.99,f"“{example.WORDS[j]}”",ha="center",va="center",color=INK)
ax.set(xticks=[0, 0.5, 1], yticks=[-4, -2, 0], xlim=(0, 1), ylim=(-4.48, 1.06))
ax.set_xticklabels(["0", "0.5", "1"])
ax.set_xlabel("Mass u", labelpad=1.7)
ax.set_ylabel("Tail value", labelpad=1.7)
letter(fig, ax, "(c) Tail kernel", 2.0)
d = (
    table("location_terms")
    .query("split in ['H_test','R_test']")
    .groupby("decile")[["total", "valid", "flip", "neg"]]
    .sum()
)
assert len(d) == 10 and d.total.sum() == 4406987 and d.valid.sum() == 4406982
assert d.flip.iloc[:8].sum() == 0
ax = axes(fig, 134, 42, 80, 45)
frame(ax, box=True)
x = np.arange(1, 11)
bars = ax.bar(x, d.flip / d.valid * 100, width=0.75, color=MODE)
(neg,) = ax.plot(
    x, 100 * d["neg"] / d.total, color=TAIL, marker="o", ms=2.7, lw=1.10, mfc="white", mew=0.84
)
ax.set(xticks=[1, 4, 7, 10], xlim=(0.45, 10.55), yticks=[0, 10, 20], ylim=(0, 24))
ax.set_xlabel("Text decile", labelpad=1.7)
letter(fig, ax, "(d) Negative (%)", 2.0)
avgline = Line2D([], [], color="#2b3f54", lw=2.4)
key(fig, [line, avgline], ["At u", "Mean"], 14, 117, 90.5, spacing=0.76, length=1.0)
key(fig, [bars, neg], ["Slope", "Tail"], 116, fig.W, 90.5, spacing=0.76, length=1.0)
save(fig, "fig_response")
