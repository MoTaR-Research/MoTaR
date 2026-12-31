"""Compare pairs of drafts with the HART L2 orientation locked across all four cells."""

from comparisons import *
from matplotlib.patches import Patch

family = table("family_pairs").query("domain=='ALL' and method in @KEYS")
hist = table("pair_margin_hist")
pairs = [("H", "G"), ("H-edit", "G"), ("H", "G-edit"), ("H-edit", "G-edit")]
lefts = ["M vs H", "M vs H′", "M′ vs H", "M′ vs H′"]
main = family.set_index(["method", "lower", "higher"])
assert main.index.is_unique and len(main) == 48
assert np.all(main.n == 2000) and np.allclose(
    main.concordance, (main.wins + 0.5 * main.ties) / 2000
)
labels = ["Original pair", "Edited pair"]
c1, c2 = "#69519a", "#a96d11"
tints = ["#c4b9df", "#f4d89c"]
fig = canvas(TEXT, 156)
left = 32
w = 97
gap = 10
for j, k in enumerate(["crc", "entropy_native"]):
    ax = axes(fig, left + j * (w + gap), 41, w, 96)
    frame(ax, box=True, edge="#61717b")
    for m, r in enumerate([0, 3]):
        u, v = pairs[r]
        z = hist.query("method==@k and lower==@u and higher==@v").sort_values("left")
        assert len(z) == 40 and z["count"].sum() == 2000
        edges = np.r_[z.left, z.right.iloc[-1]]
        freq = 100 * z["count"].to_numpy() / z["count"].sum()
        ax.stairs(freq, edges, baseline=0.0, fill=True, color=tints[m], lw=0, alpha=0.68, zorder=1)
        ax.stairs(
            freq,
            edges,
            baseline=None,
            lw=1.0,
            color=[c1, c2][m],
            ls="-" if not m else (0, (2.7, 1.05)),
            zorder=2,
        )
    ax.axvline(0, color="#444d54", lw=0.61, ls=(0, (2, 1.55)))
    ax.set(xlim=(-100, 100), ylim=(0, 10), xticks=[-80, 0, 80], yticks=[0, 3, 6, 9])
    ax.set_xlabel("Rank gap (pp)", labelpad=1.5)
    if j:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel("Pairs (%)", labelpad=1.25)
    letter(fig, ax, f"({'ab'[j]}) {NAM[k]}", 1.35)
key(
    fig,
    [Patch(fc=t, ec=c, lw=0.73) for t, c in zip(tints, [c1, c2])],
    labels,
    15,
    250,
    143,
    length=1.21,
    spacing=1.12,
)
order = [
    "entropy_native",
    "logp_native",
    "rank_native",
    "lrr_bf16",
    "irm",
    "fast",
    "binoculars",
    "fastsame",
    "temp07",
    "r0",
    "eq7",
    "crc",
]
names = [
    "Entropy",
    "LogPPL",
    "Log-Rank",
    "LRR",
    "IRM",
    "Fast",
    "Bino.",
    "Fast (1)",
    "TempTest",
    "NTS",
    "Joint",
    "MoTaR",
]
mat = np.array([[100 * main.loc[(s, u, v), "concordance"] for s in order] for u, v in pairs])

from decimal import Decimal, ROUND_HALF_UP

ax = axes(fig, 295, 15.25, 156, 124)
ax.set(xlim=(-0.5, 3.5), ylim=(11.5, -0.5))
for i, row in enumerate(mat.T):
    for j, v in enumerate(row):
        pct = abs(v - 50) / 50
        ax.add_patch(
            Rectangle(
                (j - 0.5, i - 0.5),
                1,
                1,
                fc=tile_level("#cc7945" if v < 50 else "#428aa9", pct * 0.62),
                ec="white",
                lw=0.63,
            )
        )
        val = Decimal(str(round(v, 5))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        ax.text(j, i, str(val), va="center", ha="center")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_yticks(range(len(names)))
ax.set_yticklabels([NAM[k] for k in order])
ax.tick_params(axis="y", length=0, pad=3.1)
ax.xaxis.tick_top()
ax.set_xticks(range(4))
ax.set_xticklabels(["M/H", "M/H′", "M′/H", "M′/H′"])
ax.tick_params(axis="x", length=0, pad=2.25)
put(fig, 349, 6.8, "(c) Machine draft ranked higher (%)")
save(fig, "fig_drafts")
