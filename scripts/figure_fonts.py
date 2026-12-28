"""Three-panel vector plots. Lettering is drawn from the original Times New Roman glyphs."""

import json
import os
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_pdf import RendererPdf
from matplotlib.lines import Line2D

blue = "#1E76B3"
orange = "#D45E00"
teal = "#00896A"
navy = "#303030"
gray = "#777777"
datasets = [
    ("T", "THINGS", blue, "^", "-"),
    ("A", "Alljoined", orange, "s", "--"),
    ("O", "ORHA", teal, "o", "-."),
]
root = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def times_family():
    """Register a licensed font directory once, including standalone Figure 3 runs."""
    if os.environ.get("TNR_DIR"):
        for f in Path(os.environ["TNR_DIR"]).glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
    family = "Times New Roman"
    for face in (family, family + ":italic", family + ":bold"):
        font_manager.findfont(face, fallback_to_default=False)
    return family


def use_times_new_roman():
    family = times_family()
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.serif": [family],
            "font.size": 8.65,
            "text.usetex": False,
            "mathtext.fontset": "custom",
            "mathtext.fallback": None,
            "mathtext.rm": family,
            "mathtext.it": family + ":italic",
            "mathtext.bf": family + ":bold",
            "mathtext.bfit": family + ":italic:bold",
            "mathtext.sf": family,
            "mathtext.tt": family,
            "mathtext.cal": family,
            "text.color": "black",
            "axes.titlecolor": "black",
            "axes.labelcolor": "black",
            "legend.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "xtick.labelsize": 8.25,
            "ytick.labelsize": 8.25,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "ytick.major.pad": 2.2,
            "xtick.major.pad": 2.5,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#202020",
            "axes.labelpad": 2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "legend.borderaxespad": 0.2,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.38,
            "legend.labelspacing": 0.27,
            "legend.columnspacing": 1.2,
            "lines.linewidth": 1.28,
            "lines.markersize": 3.4,
            "savefig.transparent": False,
        }
    )


def triplet(gap=0.38, height=1.97):
    f, axes = plt.subplots(1, 3, figsize=(6.85, height))
    f.subplots_adjust(left=0.067, bottom=0.215, top=0.968, right=0.985, wspace=gap)
    for ax in axes:
        ax.grid(axis="y", color="#D5D5D5", lw=0.56)
        ax.tick_params(axis="both", direction="out")
    return f, *axes


def compact_triplet(height, gutters):
    """Allocate the inter-panel gaps in PDF points, leaving room for tick labels."""
    f, a, b, c = triplet(height=height)
    span = f.get_figwidth() * 72
    left = a.get_position().x0 * span
    right = c.get_position().x1 * span
    width = (right - left - sum(gutters)) / 3
    for ax, pad in zip((a, b, c), (*gutters, 0)):
        box = ax.get_position()
        ax.set_position([left / span, box.y0, width / span, box.height])
        left += width + pad
    f.align_xlabels([a, b, c])
    return f, a, b, c


def label(ax, i, text):
    ax.set_xlabel(r"$\mathbf{(" + i + ")}$  " + text)


def key(f, items):
    f.legend(
        handles=items,
        loc="lower center",
        bbox_to_anchor=(0.526, 1.002),
        ncol=len(items),
        borderpad=0.1,
    )


def groups():
    return [
        Line2D([], [], label=title, color=c, marker=m, lw=1.2, ls=ls, markerfacecolor="white")
        for db, title, c, m, ls in datasets
    ]


def save_plot(f, name):
    # Render the labels as paths so the PDF never substitutes the local TrueType faces.
    # Keep an auditable list of labels, typefaces and colours outside the figure.
    labels = []

    def draw(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        if str(s).strip():
            assert prop.get_name() == "Times New Roman" and tuple(gc.get_rgb()[:3]) == (0, 0, 0)
            labels.append([s, prop.get_name(), prop.get_size_in_points(), "000000"])
        return RendererBase.draw_text(self, gc, x, y, s, prop, angle, ismath, mtext)

    with patch.object(RendererPdf, "draw_text", draw):
        f.savefig(
            root / "figures" / (name + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.015,
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Creator": "Matplotlib",
                "Author": "",
            },
        )
    assert len(f.axes) == 3 and labels
    (root / "audit").mkdir(exist_ok=True)
    (root / "audit" / (name + "_labels.json")).write_text(
        json.dumps(labels, indent=1), encoding="utf8"
    )
    plt.close(f)
