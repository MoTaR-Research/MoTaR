"""Graphics at the width of the ACL text block. Dimensions are PDF points."""

from style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Mechanism colours belong to mode and tail, detector styles to comparisons.py.
ALERT, STEEL = "#ac382f", "#88b7d4"
TRACE_DASH = (0, (3.4, 1.65))


def frame(ax, box=False, edge="#53575c", lw=0.55):
    ax.grid(False)
    for side, line in ax.spines.items():
        line.set_visible(box or side in ("bottom", "left"))
        line.set_color(edge)
        line.set_linewidth(lw)
    ax.tick_params(width=0.52, length=2.1, pad=1.9, color=edge)


def key(
    fig, handles, labels, left, right, bottom, ncol=None, length=1.56, spacing=1.25, height=0.66
):
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=((left + right) / (2 * fig.W), bottom / fig.H),
        ncol=ncol or len(labels),
        frameon=False,
        borderpad=0,
        handlelength=length,
        handletextpad=0.43,
        columnspacing=spacing,
        labelspacing=0.2,
        handleheight=height,
        borderaxespad=0,
    )


def put(fig, x, y, text, **kwargs):
    opts = dict(ha="center", va="center")
    opts.update(kwargs)
    return fig.text(x / fig.W, y / fig.H, text, **opts)


def simplify(v, n=2):
    return f"{v:.{n}f}".rstrip("0").rstrip(".").replace("-", "−")


def ordered(frame, rows, cols, field):
    """Select a rectangular grid without averaging duplicates or skipping missing data."""
    dat = frame.pivot(index=rows[0], columns=cols[0], values=field)
    a = dat.loc[rows[1], cols[1]].to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("missing observation " + field)
    return a
