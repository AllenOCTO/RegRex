"""Grouped category bars and signed bars (per position or per category)."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regrex.plotting.palettes import SIGNAL_COLORS, category_colors
from regrex.plotting.style import COLUMN_WIDTH, resolve_axes
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def plot_grouped_bars(
    values: pd.DataFrame | pd.Series,
    *,
    colors: Sequence[str] | None = None,
    ylabel: str = "",
    xlabel: str = "",
    title: str | None = None,
    legend_title: str | None = None,
    reference: float | None = None,
    reference_label: str | None = None,
    bar_width: float = 0.8,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Draw one bar per (group, series) with groups on the x axis and series in fixed colours.

    Args:
        values: ``DataFrame`` with groups as the index and series as columns, or a ``Series`` for a
            single series. Missing values leave a gap.
        colors: One colour per series; defaults to the fixed category palette.
        ylabel: Y label. xlabel: X label. title: Axes title.
        legend_title: Legend title; a legend is drawn only for more than one series.
        reference: Optional horizontal reference line (for example the mean).
        reference_label: Legend text for *reference*.
        bar_width: Total width of each group's bars in group units.
        ax: Existing axes; a styled figure is created when ``None``.
        figsize: Figure size when a figure is created.

    Returns:
        The figure holding the axes.
    """
    frame = values.to_frame() if isinstance(values, pd.Series) else values
    if frame.empty:
        msg = "values must contain at least one group and one series"
        logger.error(msg)
        raise ValueError(msg)
    n_groups, n_series = frame.shape
    series_colors = (
        list(colors) if colors is not None else list(category_colors([str(c) for c in frame.columns]).values())
    )
    if len(series_colors) != n_series:
        msg = f"colors ({len(series_colors)}) must match the number of series ({n_series})"
        logger.error(msg)
        raise ValueError(msg)
    fig, ax, owns_figure = resolve_axes(ax, figsize or (min(max(COLUMN_WIDTH, 0.35 * n_groups * n_series), 16), 2.6))
    positions = np.arange(n_groups)
    width = bar_width / n_series
    for index, (column, color) in enumerate(zip(frame.columns, series_colors, strict=True)):
        offset = (index - (n_series - 1) / 2) * width
        ax.bar(
            positions + offset, frame[column].to_numpy(dtype=float), width=width * 0.92, color=color, label=str(column)
        )
    ax.set_xticks(positions, [str(label) for label in frame.index])
    if n_groups > 8:
        ax.tick_params(axis="x", rotation=90)
    if reference is not None:
        ax.axhline(reference, color=SIGNAL_COLORS["neutral"], linestyle="--", linewidth=0.8, label=reference_label)
    if n_series > 1 or reference_label:
        ax.legend(
            title=legend_title, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0
        )  # beside, never over, the bars
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig


def plot_signed_bars(
    values: np.ndarray,
    labels: Sequence[str] | None = None,
    *,
    x: np.ndarray | None = None,
    horizontal: bool = False,
    color: str = "sign",
    width: float | None = None,
    value_label: str = "",
    axis_label: str = "",
    title: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Draw signed values as bars from a zero baseline, per position or per labelled category.

    Args:
        values: ``(N,)`` signed values.
        labels: Category labels (ticks). Omit for positional bars.
        x: ``(N,)`` coordinates for positional bars; defaults to ``0 … N-1``.
        horizontal: Draw bars horizontally (categories read top to bottom in the given order).
        color: ``"sign"`` colours positive and negative values with the shared effect colours;
            any colour string paints every bar.
        width: Bar width; defaults to 1.0 for positional bars and 0.8 for categories.
        value_label: Label of the value axis. axis_label: Label of the position/category axis.
        title: Axes title.
        ax: Existing axes; a styled figure is created when ``None``.
        figsize: Figure size when a figure is created.

    Returns:
        The figure holding the axes.
    """
    values = np.asarray(values, dtype=float).ravel()
    n = len(values)
    if labels is not None and len(labels) != n:
        msg = f"labels ({len(labels)}) must match values ({n})"
        logger.error(msg)
        raise ValueError(msg)
    coords = np.arange(n, dtype=float) if x is None else np.asarray(x, dtype=float)
    if coords.shape != (n,):
        msg = f"x must have shape ({n},), got {coords.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if labels is not None and x is not None:
        msg = "pass either labels (categories) or x (positions), not both"
        logger.error(msg)
        raise ValueError(msg)
    width = width if width is not None else (0.8 if labels is not None else 1.0)
    bar_colors = (
        [SIGNAL_COLORS["positive"] if v >= 0 else SIGNAL_COLORS["negative"] for v in values]
        if color == "sign"
        else color
    )
    default_size = (
        (COLUMN_WIDTH, max(1.6, 0.25 * n + 0.8)) if horizontal else (min(max(COLUMN_WIDTH, 0.3 * n), 16), 2.4)
    )
    fig, ax, owns_figure = resolve_axes(ax, figsize or default_size)
    if horizontal:
        ax.barh(coords, values, height=width, color=bar_colors, linewidth=0)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.invert_yaxis()
        ax.set_xlabel(value_label)
        ax.set_ylabel(axis_label)
        if labels is not None:
            ax.set_yticks(coords, list(labels))
    else:
        ax.bar(coords, values, width=width, color=bar_colors, linewidth=0)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel(value_label)
        ax.set_xlabel(axis_label)
        if labels is not None:
            ax.set_xticks(coords, list(labels))
            if n > 8:
                ax.tick_params(axis="x", rotation=90)
        else:
            ax.set_xlim(coords.min() - 0.5, coords.max() + 0.5)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig
