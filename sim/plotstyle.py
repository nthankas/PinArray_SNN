"""Shared Matplotlib style so every figure in the project reads as one set."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed colour per ripeness class (colour follows the class, never its order in a plot).
CLASS_COLORS = {"unripe": "#2a78d6", "ripe": "#eb6834", "overripe": "#1baf7a"}
FINGER_COLORS = {"left": "#2a78d6", "right": "#eb6834"}
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
ALERT = "#c0392b"          # reserved for limits / thresholds
SURFACE = "#fcfcfb"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "legend.frameon": False,
    })


def class_color(name: str, i: int = 0) -> str:
    return CLASS_COLORS.get(name, ["#2a78d6", "#eb6834", "#1baf7a"][i % 3])
