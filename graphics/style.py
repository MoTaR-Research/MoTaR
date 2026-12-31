"""Shared print-scale style. Figures are drawn at final size, so 1 figure point is 1 printed point."""

from pathlib import Path
import os
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MOTAR_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("MOTAR_FIGURES", HERE.parent / "build" / "figures"))
FONT = Path(
    os.environ.get("TIMES_NEW_ROMAN", "/System/Library/Fonts/Supplemental/Times New Roman.ttf")
)
fm.fontManager.addfont(str(FONT))
NAME = fm.FontProperties(fname=str(FONT)).get_name()
COLUMN, TEXT = 219.086 / 72.27, 455.244 / 72.27  # ACL column and text widths, inches
SIZE = 10.2  # labels at final print size, in PDF points
LOW, HIGH = 10.0, 10.8
BLUE, ORANGE = "#165491", "#c65a15"  # MoTaR, NTS
PURPLE, OCHRE = "#7a3fa0", "#b07a00"  # machine and human drafts
MODE, TAIL = "#006b7d", "#b83b5e"  # modal and tail terms, as in Figure 2
INK, MID, PALE, RULE = "#18232e", "#5f6b75", "#dde3e8", "#8a8a8a"
DASH = (0, (4, 1.6))
mpl.rcParams.update(
    {
        "font.family": NAME,
        "font.size": SIZE,
        "axes.labelsize": 10.6,
        "xtick.labelsize": 10.1,
        "ytick.labelsize": 10.1,
        "legend.fontsize": 10.2,
        "axes.titlesize": SIZE,
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.grid": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.labelpad": 2.5,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "path.simplify": False,  # keep every vertex, so that steps stay steps
        "text.usetex": False,
        "mathtext.default": "regular",
    }
)


def table(name):
    return pd.read_csv(DATA / f"{name}.csv")


def canvas(width, height_bp):
    fig = plt.figure(figsize=(width, height_bp / 72))
    fig.W, fig.H = width * 72, height_bp
    return fig


def axes(fig, left, bottom, width, height):
    """Axes from printed points."""
    return fig.add_axes([left / fig.W, bottom / fig.H, width / fig.W, height / fig.H])


def legend(fig, ax, handles, labels, ncol, gap=3, **kw):
    """Borderless legend centred just above the plotting area."""
    box = ax.get_position()
    opt = dict(
        handlelength=1.75,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.22,
        borderpad=0,
        borderaxespad=0,
    )
    opt.update(kw)
    return fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=((box.x0 + box.x1) / 2, box.y1 + gap / fig.H),
        **opt,
    )


def letter(fig, ax, text, y=1):
    """Panel letter centred below the x-axis label."""
    box = ax.get_position()
    fig.text((box.x0 + box.x1) / 2, y / fig.H, text, ha="center", va="bottom")


def rotated_clearance(fig, first, second):
    """Test true ink at 4x. A long slanted label's axis-aligned box covers its neighbor."""
    from matplotlib.backends.backend_agg import RendererAgg

    dpi = fig.dpi
    try:
        fig.set_dpi(288)

        def mask(text):
            out = RendererAgg(round(fig.bbox.width), round(fig.bbox.height), fig.dpi)
            out.clear()
            text.draw(out)
            return np.asarray(out.buffer_rgba())[:, :, 3].copy() > 0

        a, b = mask(first), mask(second)
        if not (a.any() and b.any()):
            raise ValueError("missing visible label")
        pad = 5  # 1.25 bp clearance at 288 dpi
        buf = np.pad(a, pad)
        for dx in range(2 * pad + 1):
            for dy in range(2 * pad + 1):
                if (buf[dy : dy + a.shape[0], dx : dx + a.shape[1]] & b).any():
                    return False
        return True
    finally:
        fig.set_dpi(dpi)


def save(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if not (s.strip() and t.get_visible()):
            continue
        b = t.get_window_extent(r)
        if b.width == 0:
            continue
        assert "$" not in s, ("mathtext", s)
        assert (
            t.get_fontname() == NAME
            and t.get_weight() in ("normal", 400)
            and t.get_style() == "normal"
        ), (s, t.get_fontname())
        assert LOW - 1e-6 <= t.get_fontsize() <= HIGH + 1e-6, (s, t.get_fontsize())
        assert (
            b.x0 >= -0.5
            and b.y0 >= -0.5
            and b.x1 <= fig.bbox.width + 0.5
            and b.y1 <= fig.bbox.height + 0.5
        ), ("outside", s, b.bounds)
        boxes.append((s, b.frozen(), t))
    for i, (s, a, first) in enumerate(boxes):
        for u, b, second in boxes[i + 1 :]:
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if first.get_rotation() % 90 or second.get_rotation() % 90:
                if w > -2 and h > -2 and not rotated_clearance(fig, first, second):
                    raise ValueError(("ink overlap", s, u))
            else:
                assert not (w > 1.0 and h > 2.5), ("overlap", s, u, a.bounds, b.bounds)
    for ax in fig.axes:
        assert not ax.get_title()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None}
    )
    print(f"{name}: {fig.W:.1f} x {fig.H:.1f} bp, {len(boxes)} labels in [{min(t.get_fontsize() for _,_,t in boxes):g}, {max(t.get_fontsize() for _,_,t in boxes):g}] bp")
    plt.close(fig)
