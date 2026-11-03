"""Genomic signal tracks: one filled row per track, never overlaid."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from regrex.plotting.annotations import Interval, shade_regions
from regrex.plotting.palettes import SIGNAL_COLORS, colors_for_labels
from regrex.plotting.style import (
    DOUBLE_COLUMN_WIDTH,
    MAX_TRACK_POINTS,
    check_point_budget,
    legend_below,
    style_axis,
    styled,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Coordinates at least this large are formatted as full integers with thousands separators.
GENOMIC_COORDINATE_THRESHOLD = 100_000


BIN_SPACING_TOLERANCE = 1e-6  # relative slack when comparing centre spacing with an explicit bin_width


@styled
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
    bin_width: float | None = None,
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
            ``0 … L-1``. Values are drawn as full bins centred on *x* when *step* is true, so the
            first and last bins keep their outer halves and a single bin is visible.
        reference: Optional ``(L, C)`` signal drawn as a faint underlay behind each track
            (for example the measured target behind a prediction).
        colors: One colour per track, or a single colour. Defaults to the fixed category
            palette for up to eight tracks and to the prediction colour otherwise.
        highlight: ``[x0, x1]`` intervals in *x* units shaded on every row.
        highlight_labels: Optional labels, written above the top row.
        share_y: Use one y range for every row so heights are comparable (the default). Both
            limits come from the predictions and the reference together, globally or per row.
        step: Draw each value as a flat step of one bin (``True``) or join values linearly.
        bin_width: Width of one bin in *x* units for *step* drawing. Without it neighbouring bins
            meet halfway between their centres and the outer bins are as wide as the median spacing
            (``1`` for a single bin). With it every bin is exactly that wide: centres further apart
            leave a gap with no signal, and centres closer together raise ``ValueError`` because the
            bins would overlap.
        axes: ``C`` existing axes to draw on; a new figure is created when ``None``. Limits you fix
            with ``set_xlim``/``set_ylim`` (before the call or between calls) are kept, as
            matplotlib's autoscaling is left on otherwise: the x range covers every bin drawn on the
            axes and on axes sharing its x axis, and the y range grows over earlier content, so a
            shorter prediction window drawn beside a full-length target keeps the target's flanks.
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

    track_colors = colors_for_labels(colors, labels, fallback=SIGNAL_COLORS["predicted"])
    if axes is None:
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

    shared_bottom, shared_top = _signal_limits(profiles, reference)
    runs = _bin_runs(x, bin_width) if step else None

    def fill(ax: plt.Axes, values: np.ndarray, color: str, alpha: float) -> None:
        if runs is None:
            ax.fill_between(x, 0, values, color=color, alpha=alpha, linewidth=0)
            return
        for positions, edges in runs:
            ax.stairs(values[positions], edges, baseline=0, fill=True, color=color, alpha=alpha, linewidth=0)

    for index, (ax, label, color) in enumerate(zip(axes_list, labels, track_colors, strict=True)):
        earlier_y = _automatic_view(ax, "y")  # what the axes showed before this call, if it chose it itself
        if reference is not None:
            fill(ax, reference[:, index], SIGNAL_COLORS["observed"], 0.35)
        fill(ax, profiles[:, index], color, 0.85)
        if share_y:
            bottom, top = shared_bottom, shared_top
        else:
            bottom, top = _signal_limits(
                profiles[:, index : index + 1], None if reference is None else reference[:, index : index + 1]
            )
        if earlier_y is not None:
            bottom, top = min(bottom, earlier_y[0]), max(top, earlier_y[1])
        if ax.get_autoscaley_on():  # a caller's set_ylim turns this off and is kept
            ax.set_ylim(bottom, top, auto=True)
        ax.set_xmargin(0)  # autoscaling then shows exactly the union of bins on this and any x-sharing axes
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
        legend_below(axes_list[-1], [proxy], [reference_label])
    if title:
        fig.suptitle(title)
    if owns_figure:
        fig.tight_layout()
    return fig, axes_list


def _signal_limits(profiles: np.ndarray, reference: np.ndarray | None) -> tuple[float, float]:
    """Return ``(bottom, top)`` covering every finite prediction and reference value with 5% headroom.

    The bottom stays at zero for non-negative signals; signed signals extend below zero. An
    all-zero or all-NaN input gets ``(0, 1)`` so the row still has a scale.
    """
    stack = [profiles] if reference is None else [profiles, reference]
    values = np.concatenate([np.asarray(part, dtype=float).ravel() for part in stack])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    low, high = float(values.min()), float(values.max())
    top = high * 1.05 if high > 0 else (0.0 if low < 0 else 1.0)
    bottom = low * 1.05 if low < 0 else 0.0
    return bottom, top


def _automatic_view(ax: plt.Axes, axis: str) -> tuple[float, float] | None:
    """The limits *ax* currently shows along *axis* when matplotlib (or this helper) chose them.

    ``None`` when the caller fixed the limits (autoscaling is off) or when nothing has been drawn
    on *ax* or on an axes sharing that axis, so the default ``(0, 1)`` is not mistaken for content.
    """
    if axis == "x":
        autoscale_on, siblings, get_limits = (
            ax.get_autoscalex_on(),
            ax.get_shared_x_axes().get_siblings(ax),
            ax.get_xlim,
        )
        extents = [sibling.dataLim.intervalx for sibling in siblings]
    else:
        autoscale_on, siblings, get_limits = (
            ax.get_autoscaley_on(),
            ax.get_shared_y_axes().get_siblings(ax),
            ax.get_ylim,
        )
        extents = [sibling.dataLim.intervaly for sibling in siblings]
    if not autoscale_on or not any(np.isfinite(extent).all() for extent in extents):
        return None
    low, high = get_limits()
    return float(low), float(high)


def _bin_runs(x: np.ndarray, bin_width: float | None) -> list[tuple[slice, np.ndarray]]:
    """Return ``(positions, edges)`` for each contiguous run of bins around the centres *x*.

    Without *bin_width* neighbouring bins meet halfway between their centres and the outer bins are
    as wide as the median spacing (``1`` for a single centre): one run. With *bin_width* every bin is
    exactly that wide; centres further apart start a new run so nothing is drawn across the gap, and
    centres closer together are rejected because their bins would overlap.
    """
    if bin_width is None:
        width = float(np.median(np.diff(x))) if x.size > 1 else 1.0
        if x.size == 1:
            return [(slice(0, 1), np.array([x[0] - width / 2, x[0] + width / 2]))]
        inner = (x[:-1] + x[1:]) / 2
        return [(slice(0, x.size), np.concatenate([[x[0] - width / 2], inner, [x[-1] + width / 2]]))]
    if bin_width <= 0:
        msg = f"bin_width must be positive, got {bin_width}"
        logger.error(msg)
        raise ValueError(msg)
    spacing = np.diff(x)
    if np.any(spacing < bin_width * (1 - BIN_SPACING_TOLERANCE)):
        msg = (
            f"bin_width={bin_width:g} is wider than the smallest spacing between consecutive x values "
            f"({spacing.min():g}), so the bins would overlap. Pass increasing x with bin_width <= spacing, "
            "or omit bin_width to draw bins that meet halfway between neighbours."
        )
        logger.error(msg)
        raise ValueError(msg)
    gaps = np.flatnonzero(spacing > bin_width * (1 + BIN_SPACING_TOLERANCE)) + 1
    runs = []
    for start, stop in itertools.pairwise([0, *gaps.tolist(), x.size]):
        centres = x[start:stop]
        edges = np.concatenate([centres - bin_width / 2, [centres[-1] + bin_width / 2]])
        runs.append((slice(start, stop), edges))
    return runs


def create_track_plot(
    output: np.ndarray,
    target: np.ndarray,
    celltype_names: list,
    sample_idx: int = 0,
    title_prefix: str = "",
    mask: np.ndarray | None = None,
) -> plt.Figure:
    """Draw one validation sample: each cell type's prediction over its target underlay.

    Args:
        output: Model predictions, shape ``(output_bins, C)``.
        target: Targets on the same bins, shape ``(output_bins, C)``.
        celltype_names: ``C`` cell-type names; underscores are shown as spaces.
        sample_idx: Sample index for the title.
        title_prefix: Optional prefix such as a species name or epoch.
        mask: Optional boolean supervision mask, shape ``(output_bins, C)``. Excluded bins are
            left blank in both rows and ignored by the axis limits, so an invalid stored value
            (NaN, Inf) there cannot distort or break the plot.

    Returns:
        A figure with one row per cell type and a shared y range.
    """
    if len(celltype_names) == 0:
        logger.error("celltype_names is empty; cannot create track plot with zero cell types")
        raise ValueError("celltype_names must not be empty")
    if mask is not None:
        if mask.shape != target.shape:
            logger.error("mask shape %s does not match target shape %s", mask.shape, target.shape)
            raise ValueError(f"mask shape {mask.shape} does not match target shape {target.shape}")
        target = np.where(mask, target, np.nan)
        output = np.where(mask, output, np.nan)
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
