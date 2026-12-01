"""Classifier curves: receiver operating characteristic per series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from regrex.plotting.palettes import SIGNAL_COLORS, ordered_colors
from regrex.plotting.style import COLUMN_WIDTH, legend_below, resolve_axes, styled
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@styled
def plot_roc(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    colors: Sequence[str] | None = None,
    chance: bool = True,
    title: str | None = None,
    legend_title: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Draw one ROC curve per entry of *curves*, labelled with its area under the curve.

    Args:
        curves: `{name: (y_true, score)}` with binary `y_true` and continuous `score`. Entries
            whose labels contain a single class are skipped with a warning, since ROC is undefined.
        colors: One colour per curve; defaults to [`ordered_colors()`][regrex.plotting.palettes.ordered_colors].
        chance: Draw the diagonal chance line.
        title: Axes title. legend_title: Legend title.
        ax: Existing axes; a styled square figure is created when `None`.
        figsize: Figure size when a figure is created.

    Returns:
        The figure holding the axes.
    """
    names = list(curves)
    curve_colors = list(colors) if colors is not None else list(ordered_colors(names).values())
    if len(curve_colors) != len(names):
        msg = f"colors ({len(curve_colors)}) must match the number of curves ({len(names)})"
        logger.error(msg)
        raise ValueError(msg)
    fig, ax, owns_figure = resolve_axes(ax, figsize or (COLUMN_WIDTH, COLUMN_WIDTH))
    drawn = 0
    for name, color in zip(names, curve_colors, strict=True):
        y_true, score = curves[name]
        y_true = np.asarray(y_true).astype(int).ravel()
        score = np.asarray(score, dtype=float).ravel()
        if y_true.shape != score.shape:
            msg = f"{name!r}: y_true and score must have the same shape, got {y_true.shape} and {score.shape}"
            logger.error(msg)
            raise ValueError(msg)
        if len(np.unique(y_true)) < 2:
            logger.warning("Skipping ROC for %r: only one class present", name)
            continue
        fpr, tpr, _ = roc_curve(y_true, score)
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")
        drawn += 1
    if chance:
        ax.plot([0, 1], [0, 1], color=SIGNAL_COLORS["shade"], linestyle="--", linewidth=0.8, label="chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    if drawn or chance:
        legend_below(ax, title=legend_title, max_columns=3)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig
