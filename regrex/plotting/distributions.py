"""Box and violin views of already-prepared, ordered groups of values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from regrex.plotting.palettes import SIGNAL_COLORS, ordered_colors
from regrex.plotting.style import COLUMN_WIDTH, MAX_SCATTER_POINTS, check_point_budget, resolve_axes, styled
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@styled
def plot_distributions(
    values: Sequence[np.ndarray],
    labels: Sequence[str],
    *,
    kind: Literal["box", "violin"] = "box",
    colors: Sequence[str] | None = None,
    showmedians: bool = True,
    showmeans: bool = False,
    showextrema: bool = True,
    showfliers: bool = True,
    points: bool = False,
    jitter: float = 0.15,
    seed: int = 0,
    point_color: str = SIGNAL_COLORS["neutral"],
    point_size: float = 5,
    point_alpha: float = 0.6,
    width: float = 0.5,
    alpha: float = 0.5,
    label_rotation: float = 0,
    xlabel: str = "",
    ylabel: str = "",
    title: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    max_points: int = MAX_SCATTER_POINTS,
) -> plt.Figure:
    """Draw prepared distributions without loading, sampling, filtering or reordering data.

    Args:
        values: One 1-D finite value array per group. Empty groups keep a labelled blank slot;
            no groups is an error. Non-finite values are rejected: filtering belongs to the caller.
            Singleton/constant box groups use Matplotlib's degenerate box; violin groups use a
            horizontal mark at the value instead of estimating a density. Inputs are not modified.
        labels: One ordered display label per group, including any caller-computed sample counts.
        kind: ``"box"`` or ``"violin"``.
        colors: One colour per group; defaults to the shared ordered palette. Repeat a signal
            colour for groups with the same meaning.
        showmedians: Draw medians. showmeans: Draw means.
        showextrema: Draw violin extrema or box whiskers and caps.
        showfliers: Draw box outliers (independent of an optional full point overlay).
        points: Overlay every supplied point, without downsampling.
        jitter: Non-negative horizontal half-width in group units; zero disables jitter.
        seed: Seed for a local random generator; global random state is never changed.
        point_color: Overlay colour. point_size: Overlay marker area in points squared.
        point_alpha: Overlay opacity.
        width: Box/violin width in group units, greater than zero and at most one.
        alpha: Body opacity. label_rotation: X tick rotation in degrees.
        xlabel: X label. ylabel: Y label. title: Axes title.
        ax: Existing axes; a styled figure is created when ``None``.
        figsize: Figure size when a figure is created.
        max_points: Warning budget for the optional overlay (no points are removed).

    Returns:
        The figure holding the axes. Positions are ``1 … len(labels)``.
    """
    if kind not in ("box", "violin"):
        msg = f"kind must be 'box' or 'violin', got {kind!r}"
        logger.error(msg)
        raise ValueError(msg)
    if not len(values) or len(values) != len(labels):
        msg = "values must contain at least one group, with one label per group"
        logger.error(msg)
        raise ValueError(msg)
    groups = [np.asarray(group, dtype=float) for group in values]
    for label, group in zip(labels, groups, strict=True):
        if group.ndim != 1 or not np.all(np.isfinite(group)):
            msg = f"group {label!r} must be a 1-D array of finite values; filter non-finite values before plotting"
            logger.error(msg)
            raise ValueError(msg)
    palette = ordered_colors(labels) if colors is None else {}
    group_colors = list(colors) if colors is not None else [palette[label] for label in labels]
    if len(group_colors) != len(groups):
        msg = f"colors ({len(group_colors)}) must match groups ({len(groups)})"
        logger.error(msg)
        raise ValueError(msg)
    if not np.isfinite(jitter) or jitter < 0 or not 0 < width <= 1:
        msg = "jitter must be finite and non-negative; width must be greater than zero and at most one"
        logger.error(msg)
        raise ValueError(msg)
    if not 0 <= alpha <= 1 or not 0 <= point_alpha <= 1 or not np.isfinite(point_size) or point_size < 0:
        msg = "alpha and point_alpha must be between zero and one; point_size must be finite and non-negative"
        logger.error(msg)
        raise ValueError(msg)
    if points:
        check_point_budget(sum(group.size for group in groups), max_points, "distribution overlay")
    rng = np.random.default_rng(seed)
    fig, ax, owns_figure = resolve_axes(ax, figsize or (min(max(COLUMN_WIDTH, 0.4 * len(groups) + 1.5), 16), 3.0))
    positions = np.arange(len(groups)) + 1
    for pos, group, color in zip(positions, groups, group_colors, strict=True):
        if not group.size:
            continue
        if kind == "box":
            ax.boxplot(
                [group],
                positions=[pos],
                widths=width,
                manage_ticks=False,
                patch_artist=True,
                showmeans=showmeans,
                showfliers=showfliers,
                showcaps=showextrema,
                boxprops={"facecolor": color, "alpha": alpha},
                medianprops={"color": color, "visible": showmedians},
                whiskerprops={"visible": showextrema},
            )
        elif group.size == 1 or np.ptp(group) == 0:
            ax.hlines(group[0], pos - width / 2, pos + width / 2, color=color)
        else:
            parts = ax.violinplot(
                [group],
                positions=[pos],
                widths=width,
                showmeans=showmeans,
                showmedians=showmedians,
                showextrema=showextrema,
            )
            bodies = parts["bodies"]
            assert isinstance(bodies, list)
            for body in bodies:
                body.set_facecolor(color)
                body.set_edgecolor("none")
                body.set_alpha(alpha)
            for part in parts.values():
                if isinstance(part, LineCollection):
                    part.set_color(color)
        if points:
            offsets = rng.uniform(-jitter, jitter, size=group.size)
            ax.scatter(pos + offsets, group, color=point_color, s=point_size, alpha=point_alpha, zorder=3, linewidths=0)
    ax.set_xticks(positions, list(labels), rotation=label_rotation, ha="right" if label_rotation else "center")
    ax.set_xlim(0.5, len(groups) + 0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig
