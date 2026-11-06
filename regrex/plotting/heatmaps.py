"""Matrix heatmaps with a sequential map for magnitudes and a centred diverging map for signed values."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from regrex.plotting.palettes import DIVERGING_CMAP, SEQUENTIAL_CMAP
from regrex.plotting.style import (
    COLUMN_WIDTH,
    DOUBLE_COLUMN_WIDTH,
    MAX_HEATMAP_CELLS,
    check_point_budget,
    resolve_axes,
    styled,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

MISSING_COLOR = "#e6e6e6"


@styled
def plot_heatmap(
    values: np.ndarray,
    *,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    column_groups: Sequence[tuple[str, int, int]] | None = None,
    group_xlabel: str = "",
    group_label_rotation: float = 90,
    kind: Literal["sequential", "diverging"] = "sequential",
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | mpl.colors.Colormap | None = None,
    annotate: bool = False,
    fmt: str = ".2f",
    colorbar: bool = True,
    colorbar_label: str = "",
    xlabel: str = "",
    ylabel: str = "",
    title: str | None = None,
    max_tick_labels: int = 60,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    max_cells: int = MAX_HEATMAP_CELLS,
) -> plt.Figure:
    """Draw a ``(rows, cols)`` matrix as coloured cells.

    Args:
        values: ``(rows, cols)`` matrix; ``NaN`` cells are drawn in light grey.
        row_labels: ``rows`` tick labels. col_labels: ``cols`` tick labels. Labels are hidden
            along an axis with more than *max_tick_labels* entries.
        column_groups: Ordered ``(label, start, end)`` tuples with half-open column-index spans.
            Spans must be nonempty, in bounds and non-overlapping; gaps are allowed. The matrix
            is never reordered. Interior span edges get white separators at cell boundaries;
            labels are centred above spans, independently of individual column tick visibility.
        group_xlabel: Label for the optional top group axis.
        group_label_rotation: Rotation of group labels in degrees (default 90).
        kind: ``"sequential"`` for magnitudes (viridis, data range) or ``"diverging"`` for signed
            values (RdBu, symmetric about zero unless *vmin*/*vmax* are given).
        vmin: Lower colour limit. vmax: Upper colour limit.
        cmap: Colour map overriding the one implied by *kind*.
        annotate: Write each value into its cell using *fmt*; text colour adapts to the cell.
        colorbar: Draw a colour bar labelled *colorbar_label*. It grows an arrow cap on each side
            whose limit the data actually exceeds, so clipped values are never hidden.
        xlabel: X label. ylabel: Y label. title: Axes title.
        ax: Existing axes; a styled figure is created when ``None``.
        figsize: Figure size when a figure is created.
        max_cells: Budget beyond which a :class:`~regrex.plotting.style.PlotBudgetWarning` is raised.

    Returns:
        The figure holding the axes; the image is ``ax.images[0]``.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        msg = f"values must have shape (rows, cols), got {values.shape}"
        logger.error(msg)
        raise ValueError(msg)
    n_rows, n_cols = values.shape
    if row_labels is not None and len(row_labels) != n_rows:
        msg = f"row_labels ({len(row_labels)}) must match rows ({n_rows})"
        logger.error(msg)
        raise ValueError(msg)
    if col_labels is not None and len(col_labels) != n_cols:
        msg = f"col_labels ({len(col_labels)}) must match cols ({n_cols})"
        logger.error(msg)
        raise ValueError(msg)
    if kind not in ("sequential", "diverging"):
        msg = f"kind must be 'sequential' or 'diverging', got {kind!r}"
        logger.error(msg)
        raise ValueError(msg)
    groups = list(column_groups) if column_groups is not None else []
    previous_end = 0
    for group in groups:
        if len(group) != 3:
            msg = "column_groups entries must be (label, start, end) tuples"
            logger.error(msg)
            raise ValueError(msg)
        _, start, end = group
        if (
            not isinstance(start, Integral)
            or not isinstance(end, Integral)
            or isinstance(start, (bool, np.bool_))
            or isinstance(end, (bool, np.bool_))
            or not 0 <= start < end <= n_cols
            or start < previous_end
        ):
            msg = f"column_groups must have ordered, non-overlapping integer spans within [0, {n_cols}): {group!r}"
            logger.error(msg)
            raise ValueError(msg)
        previous_end = end
    check_point_budget(n_rows * n_cols, max_cells, "heatmap")

    finite = values[np.isfinite(values)]
    if kind == "diverging":
        limit = float(np.max(np.abs(finite))) if finite.size and np.max(np.abs(finite)) > 0 else 1.0
        vmin = -limit if vmin is None else vmin
        vmax = limit if vmax is None else vmax
    colormap = (
        mpl.colormaps[cmap or (SEQUENTIAL_CMAP if kind == "sequential" else DIVERGING_CMAP)]
        if not isinstance(cmap, mpl.colors.Colormap)
        else cmap
    )
    colormap = colormap.with_extremes(bad=MISSING_COLOR)

    default_size = (
        min(max(COLUMN_WIDTH, 0.18 * n_cols + 1.8), 2 * DOUBLE_COLUMN_WIDTH),
        min(max(2.0, 0.18 * n_rows + 1.2), 2 * DOUBLE_COLUMN_WIDTH),
    )
    fig, ax, owns_figure = resolve_axes(ax, figsize or default_size)
    image = ax.imshow(
        np.ma.masked_invalid(values), cmap=colormap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest"
    )
    _set_ticks(ax.yaxis, row_labels, n_rows, max_tick_labels, rotation=0)
    _set_ticks(ax.xaxis, col_labels, n_cols, max_tick_labels, rotation=90)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    if groups:
        boundaries = {edge for _, start, end in groups for edge in (start, end) if 0 < edge < n_cols}
        for edge in sorted(boundaries):
            ax.axvline(edge - 0.5, color="white", linewidth=0.6)
        group_axis = ax.secondary_xaxis("top")
        group_axis.set_xticks([(start + end - 1) / 2 for _, start, end in groups])
        group_axis.set_xticklabels([label for label, _, _ in groups], rotation=group_label_rotation, fontsize=7)
        group_axis.set_xlabel(group_xlabel)
    if annotate:
        norm = image.norm
        for row in range(n_rows):
            for col in range(n_cols):
                value = values[row, col]
                if not np.isfinite(value):
                    continue
                r, g, b, _ = colormap(norm(value))
                ink = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"
                ax.text(
                    col,
                    row,
                    format(value, fmt),
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=plt.rcParams["xtick.labelsize"],
                )
    if colorbar:
        below = bool(finite.size and vmin is not None and finite.min() < vmin)
        above = bool(finite.size and vmax is not None and finite.max() > vmax)
        extend = ("both" if above else "min") if below else ("max" if above else "neither")
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, extend=extend)
        bar.set_label(colorbar_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig


def _set_ticks(axis: mpl.axis.Axis, labels: Sequence[str] | None, count: int, limit: int, *, rotation: int) -> None:
    if labels is None or count > limit:
        axis.set_ticks([])
        return
    axis.set_ticks(np.arange(count), [str(label) for label in labels])
    if rotation:
        for tick in axis.get_ticklabels():
            tick.set_rotation(rotation)
