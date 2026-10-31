"""Genomic signal tracks: one filled row per track, never overlaid."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from regrex.plotting.annotations import Interval, shade_regions
from regrex.plotting.palettes import SIGNAL_COLORS, category_colors
from regrex.plotting.style import (
    DOUBLE_COLUMN_WIDTH,
    MAX_TRACK_POINTS,
    check_point_budget,
    publication_style,
    style_axis,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Coordinates at least this large are formatted as full integers with thousands separators.
GENOMIC_COORDINATE_THRESHOLD = 100_000


def plot_tracks(
    profiles: np.ndarray,
    labels: Sequence[str],
    *,
    x: np.ndarray | None = None,
    reference: np.ndarray | None = None,
    colors: Sequence[str] | str | None = None,
    highlight: Sequence[Interval] | None = None,
    highlight_labels: Sequence[str] | None = None,
    share_y: bool = True,
    step: bool = True,
    axes: Sequence[plt.Axes] | None = None,
    figsize: tuple[float, float] | None = None,
    xlabel: str = "Position (bp)",
    title: str | None = None,
    reference_label: str | None = None,
    max_points: int = MAX_TRACK_POINTS,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Draw ``profiles`` of shape ``(L, C)`` as ``C`` stacked filled tracks sharing one x axis.

    Args:
        profiles: ``(L, C)`` signal per position (or bin) and track; ``C`` may be 1.
        labels: ``C`` track names, written at the left of each row in the track's colour.
        x: ``(L,)`` coordinates of the values (bin centres in bp, or any unit); defaults to
            ``0 … L-1``. Values are drawn as steps centred on *x* when *step* is true.
        reference: Optional ``(L, C)`` signal drawn as a faint underlay behind each track
            (for example the measured target behind a prediction).
        colors: One colour per track, or a single colour. Defaults to the fixed category
            palette for up to eight tracks and to the prediction colour otherwise.
        highlight: ``[x0, x1]`` intervals in *x* units shaded on every row.
        highlight_labels: Optional labels, written above the top row.
        share_y: Use one y range for every row so heights are comparable (the default).
        step: Draw each value as a flat step of one bin (``True``) or join values linearly.
        axes: ``C`` existing axes to draw on; a new figure is created when ``None``.
        figsize: Figure size when a figure is created.
        xlabel: Label of the bottom axis.
        title: Figure title.
        reference_label: Legend text for the underlay; a legend is shown only when given.
        max_points: Budget for ``L * C`` beyond which a
            :class:`~regrex.plotting.style.PlotBudgetWarning` is raised.

    Returns:
        ``(figure, axes)`` with one axes per track, top to bottom.
    """
    profiles = np.asarray(profiles, dtype=float)
    if profiles.ndim != 2:
        msg = f"profiles must have shape (L, C), got {profiles.shape}"
        logger.error(msg)
        raise ValueError(msg)
    length, n_tracks = profiles.shape
    if len(labels) != n_tracks:
        msg = f"labels ({len(labels)}) must match the number of tracks ({n_tracks})"
        logger.error(msg)
        raise ValueError(msg)
    if reference is not None and np.shape(reference) != profiles.shape:
        msg = f"reference must have shape {profiles.shape}, got {np.shape(reference)}"
        logger.error(msg)
        raise ValueError(msg)
    x = np.arange(length, dtype=float) if x is None else np.asarray(x, dtype=float)
    if x.shape != (length,):
        msg = f"x must have shape ({length},), got {x.shape}"
        logger.error(msg)
        raise ValueError(msg)
    check_point_budget(length * n_tracks, max_points, "track plot")

    track_colors = _track_colors(colors, labels)
    if axes is None:
        with publication_style():
            fig, axes_array = plt.subplots(
                n_tracks, 1, figsize=figsize or (DOUBLE_COLUMN_WIDTH, 0.9 * n_tracks + 0.7), sharex=True, squeeze=False
            )
        axes_list = list(axes_array[:, 0])
        owns_figure = True
    else:
        if len(axes) != n_tracks:
            msg = f"axes ({len(axes)}) must match the number of tracks ({n_tracks})"
            logger.error(msg)
            raise ValueError(msg)
        axes_list = list(axes)
        fig = axes_list[0].figure
        owns_figure = False

    finite_max = np.nanmax(np.abs(profiles)) if np.isfinite(profiles).any() else 0.0
    if reference is not None and np.isfinite(reference).any():
        finite_max = max(finite_max, float(np.nanmax(np.abs(reference))))
    shared_top = finite_max * 1.05 if finite_max > 0 else 1.0
    fill_kwargs = {"step": "mid"} if step else {}

    for index, (ax, label, color) in enumerate(zip(axes_list, labels, track_colors, strict=True)):
        if reference is not None:
            ax.fill_between(
                x, 0, reference[:, index], color=SIGNAL_COLORS["observed"], alpha=0.35, linewidth=0, **fill_kwargs
            )
        ax.fill_between(x, 0, profiles[:, index], color=color, alpha=0.85, linewidth=0, **fill_kwargs)
        column = profiles[:, index]
        row_max = float(np.nanmax(np.abs(column))) if np.isfinite(column).any() else 0.0
        top = shared_top if share_y else (row_max * 1.05 if row_max > 0 else 1.0)
        bottom = (
            min(0.0, float(np.nanmin(column)) * 1.05) if np.isfinite(column).any() and np.nanmin(column) < 0 else 0.0
        )
        ax.set_ylim(bottom, top)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", color=color)
        style_axis(ax)
        if highlight:
            shade_regions(
                ax, highlight, labels=highlight_labels if index == 0 else None, colors=SIGNAL_COLORS["highlight"]
            )
    axes_list[-1].set_xlabel(xlabel)
    if np.nanmax(np.abs(x)) >= GENOMIC_COORDINATE_THRESHOLD:  # genomic coordinates: no scientific offset
        axes_list[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes_list[-1].spines["bottom"].set_visible(True)
    axes_list[-1].tick_params(axis="x", length=3)
    if reference_label:
        proxy = plt.Rectangle((0, 0), 1, 1, color=SIGNAL_COLORS["observed"], alpha=0.35)
        axes_list[0].legend([proxy], [reference_label], loc="upper right")
    if title:
        fig.suptitle(title)
    if owns_figure:
        fig.tight_layout()
    return fig, axes_list


def _track_colors(colors: Sequence[str] | str | None, labels: Sequence[str]) -> list[str]:
    if isinstance(colors, str):
        return [colors] * len(labels)
    if colors is not None:
        if len(colors) != len(labels):
            msg = f"colors ({len(colors)}) must match the number of tracks ({len(labels)})"
            logger.error(msg)
            raise ValueError(msg)
        return list(colors)
    try:
        mapping = category_colors(labels)
    except ValueError:
        return [SIGNAL_COLORS["predicted"]] * len(labels)
    return [mapping[label] for label in labels]


def create_track_plot(
    output: np.ndarray, target: np.ndarray, celltype_names: list, sample_idx: int = 0, title_prefix: str = ""
) -> plt.Figure:
    """Draw one validation sample: each cell type's prediction over its target underlay.

    Args:
        output: Model predictions, shape ``(output_bins, C)``.
        target: Targets on the same bins, shape ``(output_bins, C)``.
        celltype_names: ``C`` cell-type names; underscores are shown as spaces.
        sample_idx: Sample index for the title.
        title_prefix: Optional prefix such as a species name or epoch.

    Returns:
        A figure with one row per cell type and a shared y range.
    """
    if len(celltype_names) == 0:
        logger.error("celltype_names is empty; cannot create track plot with zero cell types")
        raise ValueError("celltype_names must not be empty")
    title = f"Sample {sample_idx}"
    if title_prefix:
        title = f"{title_prefix} - {title}"
    labels = [name.replace("_", " ") for name in celltype_names]
    fig, _ = plot_tracks(
        np.asarray(output),
        labels,
        reference=np.asarray(target),
        colors=SIGNAL_COLORS["predicted"],
        xlabel="Output bin",
        title=title,
        reference_label="target",
    )
    return fig
