"""Shared trial settings for figures 4 to 10. Each key denotes one row in Tables 1 and 2."""

from results_style import *
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

KEYS = [
    "entropy_native",
    "logp_native",
    "rank_native",
    "lrr_bf16",
    "irm",
    "fast",
    "binoculars",
    "temp07",
    "fastsame",
    "r0",
    "eq7",
    "crc",
]
NAMES = [
    "Entropy",
    "LogPPL",
    "Log-Rank",
    "LRR",
    "IRM",
    "Fast",
    "Binoculars",
    "TempTest",
    "Fast (1)",
    "NTS",
    "Joint",
    "MoTaR",
]
NAM = dict(zip(KEYS, NAMES))
TASKS = ["R2", "H3", "H2", "H1"]
SHORT = ["RAID", "L3", "L2", "L1"]
LONG = ["RAID", "HART L3", "HART L2", "HART L1"]
CODE = dict(zip(KEYS, "EPRLIFBTSNJM"))
COL = dict(
    zip(
        KEYS,
        [
            "#af4c85",
            "#899451",
            "#8e7966",
            "#296974",
            "#646b74",
            "#53489b",
            "#18835e",
            "#916295",
            "#436775",
            "#c65a15",
            "#928894",
            "#165491",
        ],
    )
)
MARK = dict(zip(KEYS, ["^", "o", "s", "h", "v", "D", "^", "P", "X", "s", "d", "o"]))
DASHES = dict(
    zip(
        KEYS,
        [
            "-",
            ":",
            "--",
            "-",
            "-.",
            (0, (5, 1.35)),
            (0, (1.2, 1.15)),
            (0, (4.25, 1.3, 1, 1.3)),
            (0, (2, 1.15, 1, 1.15)),
            TRACE_DASH,
            "--",
            "-",
        ],
    )
)


def main_rows():
    u = pd.concat(
        [
            table("all").query("policy=='full'"),
            table("native_controls"),
            table("lrr_bf16"),
            table("dual_operating"),
        ]
    )
    u = u[u.method.isin(KEYS)]
    assert len(u) == 12 * 24 and u.set_index(["method", "task", "domain"]).index.is_unique
    return u


def tile_level(color, amount):
    return np.clip(1.0 - (1 - np.array(to_rgb(color))) * amount, 0.0, 1.0)


def grid(frame, group, labels, field):
    x = (
        frame[frame.method.isin(KEYS)]
        .pivot(index=group, columns="method", values=field)
        .loc[labels, KEYS]
    )
    assert x.shape == (len(labels), len(KEYS)) and np.all(np.isfinite(x))
    return x


def best_gap(x):
    alternative = x.drop(columns="crc")
    best = alternative.idxmax(axis=1)
    gap = 100 * (x.crc - alternative.max(axis=1))
    return best, gap


def handle(m, ms=3.8):
    return Line2D(
        [],
        [],
        lw=1.26 if m == "crc" else 1.07,
        color=COL[m],
        marker=MARK[m],
        ls=DASHES[m],
        ms=ms,
        mfc="white" if m in ("r0", "fast", "fastsame") else COL[m],
        mew=0.96,
    )


def signs(v, digits=1):
    return (f"{v:+.{digits}f}" if v else "0").replace("-", "−")


def headers(ax, ticks, labels, angle=37):
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=angle, rotation_mode="anchor", va="center", ha="right")
    ax.tick_params(axis="x", length=0, pad=5.1)
