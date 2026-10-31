"""Annotation layers shared by sequence and genomic figures: shaded regions, markers, relative ticks."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from regrex.plotting.palettes import SIGNAL_COLORS
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

Interval = tuple[float, float]


def shade_regions(
    ax: plt.Axes,
    regions: Sequence[Interval],
    *,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | str | None = None,
    alpha: float = 0.18,
    label_fontsize: float | None = None,
    label_offset: float = 1.02,
    row_height: float = 0.13,
) -> list[Text]:
    """Shade ``[x0, x1]`` data-coordinate *regions* and stack their labels above the axes.

    Labels whose extents would overlap are placed on successive rows, so dense annotations stay
    legible. The extents are estimated from the label length and font size at the current figure
    size, so call this after the figure size is final. Returns the label artists.
    """
    if labels is not None and len(labels) != len(regions):
        msg = f"labels ({len(labels)}) must match regions ({len(regions)})"
        logger.error(msg)
        raise ValueError(msg)
    if colors is None or isinstance(colors, str):
        colors = [colors or SIGNAL_COLORS["shade"]] * len(regions)
    elif len(colors) != len(regions):
        msg = f"colors ({len(colors)}) must match regions ({len(regions)})"
        logger.error(msg)
        raise ValueError(msg)

    fontsize = float(label_fontsize or FontProperties(size=plt.rcParams["xtick.labelsize"]).get_size_in_points())
    for (x0, x1), color in zip(regions, colors, strict=True):
        ax.axvspan(x0, x1, color=color, alpha=alpha, linewidth=0, zorder=0)
    if labels is None:
        return []

    order = np.argsort([x0 for x0, _ in regions], kind="stable")
    row_ends: list[float] = []  # right edge (pixels) of the last label placed on each row
    texts: list[Text] = []
    for index in order:
        (x0, x1), label, color = regions[index], labels[index], colors[index]
        centre = (x0 + x1) / 2
        centre_px = ax.transData.transform((centre, 0))[0]
        half_width_px = 0.3 * fontsize * ax.figure.dpi / 72 * max(len(label), 1)
        left, right = centre_px - half_width_px, centre_px + half_width_px
        row = next((i for i, end in enumerate(row_ends) if end < left), len(row_ends))
        if row == len(row_ends):
            row_ends.append(right)
        row_ends[row] = right
        texts.append(
            ax.text(
                centre,
                label_offset + row_height * row,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=color,
                clip_on=False,
            )
        )
    return texts


def mark_position(
    ax: plt.Axes,
    x: float,
    *,
    label: str | None = None,
    color: str = "black",
    linestyle: str = ":",
    linewidth: float = 0.8,
) -> None:
    """Draw a vertical reference line at *x* (for example a TSS) with an optional legend label."""
    ax.axvline(x, color=color, linestyle=linestyle, linewidth=linewidth, label=label, zorder=1)


def relative_ticks(ax: plt.Axes, origin: float, step: float, *, unit: str | None = None) -> None:
    """Label x ticks relative to *origin* every *step* data units across the current x-limits."""
    low, high = ax.get_xlim()
    first = np.ceil((low - origin) / step) * step
    offsets = np.arange(first, high - origin + step / 2, step)
    ticks = origin + offsets
    labels = [f"{int(o):+d}" if float(o).is_integer() else f"{o:+g}" for o in offsets]
    labels = ["0" if label in ("+0", "-0") else label for label in labels]
    if unit:
        labels = [f"{label} {unit}" for label in labels]
    ax.set_xticks(ticks, labels)
