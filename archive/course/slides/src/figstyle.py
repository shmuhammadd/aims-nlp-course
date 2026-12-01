"""Shared matplotlib style for slide figures: Imperial palette, Arial, sizes that read from the back row.

In a NN_slug_figures.py file:

    from figstyle import *
    fig, ax = new_fig()            # half-slide figure; new_fig(wide=True) for a full-width one
    ax.plot(x, y, color=BLUE)
    save(fig, "11_tradeoff")       # writes course/slides/figures/13_tradeoff.png

Every number plotted must be computed in the script (seeded) or copied from a cited source named in the figure.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
BLUE, VIOLET, PINK, RED, ORANGE, GREEN, NAVY, GREY, SMOKE = "#0000CD", "#7B68EE", "#C71585", "#FF0000", "#FF4500", "#006400", "#000080", "#6E6E6E", "#F5F5F5"
FIGURES = Path(__file__).resolve().parents[1] / "figures"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 16, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SMOKE, "figure.facecolor": SMOKE,
    "savefig.facecolor": SMOKE, "lines.linewidth": 2.5, "mathtext.fontset": "cm",
})


def new_fig(wide=False, nrows=1, ncols=1, height=5.0, **kw):
    return plt.subplots(nrows, ncols, figsize=(12.4 if wide else 6.0, height), **kw)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


# Diagram helpers: boxes, arrows and labelled grids in the course palette, so architecture and process
# diagrams look the same across decks. Use on an axis from diagram().

def diagram(wide=True, height=4.2, xlim=(0, 12), ylim=(0, 5)):
    """An empty axis with data coordinates for drawing boxes and arrows."""
    fig, ax = plt.subplots(figsize=(12.4 if wide else 6.0, height))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", color=BLUE, text_color="white", size=14, fill=True, weight="bold"):
    """A rounded box with centred text; (x, y) is the lower-left corner."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color if fill else "white", ec=color, lw=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                color=text_color if fill else color, weight=weight, wrap=True)


def arrow(ax, x0, y0, x1, y1, color=GREY, text="", size=12, lw=2):
    """A straight arrow from (x0, y0) to (x1, y1), with an optional label at its middle."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.15, text, ha="center", va="bottom", fontsize=size, color=color)


def grid(ax, x, y, values, cell=0.5, cmap="Blues", fmt="{:.2f}", vmin=None, vmax=None, labels_x=None, labels_y=None, size=11):
    """A heat-map of a small matrix drawn as cells at (x, y), top row first, with values printed."""
    values = np.asarray(values, dtype=float)
    vmin = values.min() if vmin is None else vmin; vmax = values.max() if vmax is None else vmax
    cm = plt.get_cmap(cmap)
    rows, cols = values.shape
    for i in range(rows):
        for j in range(cols):
            v = values[i, j]; level = 0.15 + 0.85 * (v - vmin) / (vmax - vmin + 1e-12)
            ax.add_patch(plt.Rectangle((x + j * cell, y + (rows - 1 - i) * cell), cell, cell, fc=cm(level), ec="white", lw=1))
            ax.text(x + (j + 0.5) * cell, y + (rows - 1 - i + 0.5) * cell, fmt.format(v), ha="center", va="center",
                    fontsize=size, color="white" if level > 0.6 else "black")
    for j, lab in enumerate(labels_x or []):
        ax.text(x + (j + 0.5) * cell, y + rows * cell + 0.08, lab, ha="center", va="bottom", fontsize=size)
    for i, lab in enumerate(labels_y or []):
        ax.text(x - 0.08, y + (rows - 1 - i + 0.5) * cell, lab, ha="right", va="center", fontsize=size)
