"""Measured-versus-predicted scatter plots with metrics on exactly the displayed points."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from regrex.plotting.palettes import SEQUENTIAL_CMAP, SIGNAL_COLORS
from regrex.plotting.style import (
    COLUMN_WIDTH,
    MAX_SCATTER_POINTS,
    check_point_budget,
    legend_below,
    resolve_axes,
    styled,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

METRIC_LABELS = {"pearson": "r", "spearman": "ρ", "n": "n"}


def paired_metrics(
    measured: np.ndarray, predicted: np.ndarray, metrics: Sequence[str] = ("pearson", "spearman")
) -> dict[str, float]:
    """Return ``n`` and the requested correlations over the finite paired observations only."""
    measured = np.asarray(measured, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    if measured.shape != predicted.shape:
        msg = f"measured and predicted must have the same shape, got {measured.shape} and {predicted.shape}"
        logger.error(msg)
        raise ValueError(msg)
    keep = np.isfinite(measured) & np.isfinite(predicted)
    measured, predicted = measured[keep], predicted[keep]
    result: dict[str, float] = {"n": float(keep.sum())}
    for metric in metrics:
        if metric not in ("pearson", "spearman"):
            msg = f"unknown metric {metric!r}; expected 'pearson' or 'spearman'"
            logger.error(msg)
            raise ValueError(msg)
        if len(measured) < 2 or np.ptp(measured) == 0 or np.ptp(predicted) == 0:
            result[metric] = float("nan")  # undefined for constant or near-empty input
            continue
        test = stats.pearsonr if metric == "pearson" else stats.spearmanr
        result[metric] = float(test(measured, predicted).statistic)
    return result


@styled
def plot_measured_predicted(
    measured: np.ndarray,
    predicted: np.ndarray,
    *,
    identity: bool = True,
    zero_lines: bool = False,
    highlight: np.ndarray | None = None,
    highlight_label: str | None = None,
    base_label: str | None = None,
    metrics: Sequence[str] = ("pearson",),
    xlabel: str = "Measured",
    ylabel: str = "Predicted",
    title: str | None = None,
    color: str | None = None,
    size: float | None = None,
    alpha: float | None = None,
    density: int | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    max_points: int = MAX_SCATTER_POINTS,
) -> plt.Figure:
    """Scatter *predicted* against *measured* and annotate metrics computed on the drawn points.

    Non-finite pairs are dropped before drawing and before the metrics, so the annotation always
    describes exactly the visible points. *highlight* is a boolean mask drawn on top in the
    highlight colour (for example significant variants); the metrics still cover all points.

    Args:
        measured: ``(N,)`` measured values (x axis).
        predicted: ``(N,)`` predicted values (y axis).
        identity: Draw the ``y = x`` reference line, labelled in the legend.
        zero_lines: Draw ``x = 0`` and ``y = 0`` reference lines (signed effects).
        highlight: ``(N,)`` boolean mask of points to emphasise.
        highlight_label: Legend text for the highlighted points.
        base_label: Legend text for the remaining points.
        metrics: Metrics to annotate: any of ``"pearson"`` and ``"spearman"``; ``n`` is always shown.
        xlabel: X label. ylabel: Y label. title: Axes title.
        color: Colour of the base points; defaults to the neutral mark colour.
        size: Marker area in points²; defaults shrink with the number of points.
        alpha: Marker opacity; defaults decrease with the number of points.
        density: Hexagonal-bin grid size, at least 2. When set, the pairs are drawn as log-scaled hexagonal
            counts on the sequential palette with a colour bar instead of markers, so dense
            regions stay readable; *highlight*, *color*, *size* and *alpha* do not apply, and the
            point budget is not checked because the bins aggregate the points.
        ax: Existing axes; a styled square figure is created when ``None``.
        figsize: Figure size when a figure is created.
        max_points: Budget beyond which a :class:`~regrex.plotting.style.PlotBudgetWarning` is raised.

    Returns:
        The figure holding the axes.
    """
    measured = np.asarray(measured, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    if measured.shape != predicted.shape:
        msg = f"measured and predicted must have the same shape, got {measured.shape} and {predicted.shape}"
        logger.error(msg)
        raise ValueError(msg)
    keep = np.isfinite(measured) & np.isfinite(predicted)
    dropped = int((~keep).sum())
    if dropped:
        logger.info("Dropping %d non-finite pairs from the scatter plot", dropped)
    if density is not None:
        if isinstance(density, bool) or not isinstance(density, int) or density < 2:
            # A one-column grid has no vertical divisions, and matplotlib divides by them.
            msg = f"density must be an integer grid size of at least 2, got {density!r}"
            logger.error(msg)
            raise ValueError(msg)
        if highlight is not None:
            msg = "highlight cannot be drawn on hexagonal density bins; pass highlight or density, not both"
            logger.error(msg)
            raise ValueError(msg)
    if highlight is not None:
        highlight = np.asarray(highlight, dtype=bool).ravel()
        if highlight.shape != measured.shape:
            msg = f"highlight must have shape {measured.shape}, got {highlight.shape}"
            logger.error(msg)
            raise ValueError(msg)
        highlight = highlight[keep]
    measured, predicted = measured[keep], predicted[keep]
    n_points = len(measured)
    if density is None:
        check_point_budget(n_points, max_points, "scatter plot")

    fig, ax, owns_figure = resolve_axes(ax, figsize or (COLUMN_WIDTH, COLUMN_WIDTH))
    size = size if size is not None else float(np.clip(40 / np.sqrt(max(n_points, 1)), 2, 12))
    alpha = alpha if alpha is not None else float(np.clip(1.5 / np.log10(max(n_points, 10)), 0.15, 0.8))
    base = np.ones(n_points, dtype=bool) if highlight is None else ~highlight
    if density is not None:
        hexagons = ax.hexbin(
            measured, predicted, gridsize=density, mincnt=1, bins="log", cmap=SEQUENTIAL_CMAP, linewidths=0, zorder=2
        )
        fig.colorbar(hexagons, ax=ax, label="Points per hexagon (log scale)")
    else:
        ax.scatter(
            measured[base],
            predicted[base],
            s=size,
            alpha=alpha,
            color=color or SIGNAL_COLORS["neutral"],
            linewidths=0,
            label=base_label,
            zorder=2,
        )
    if highlight is not None and highlight.any():
        ax.scatter(
            measured[highlight],
            predicted[highlight],
            s=size * 1.6,
            alpha=min(1.0, alpha + 0.25),
            color=SIGNAL_COLORS["highlight"],
            linewidths=0,
            label=highlight_label,
            zorder=3,
        )
    if zero_lines:
        ax.axhline(0, color="black", linewidth=0.5, zorder=1)
        ax.axvline(0, color="black", linewidth=0.5, zorder=1)
    if identity:
        ax.axline((0, 0), slope=1, color=SIGNAL_COLORS["shade"], linestyle="--", linewidth=0.8, zorder=1, label="y = x")
    summary = paired_metrics(measured, predicted, metrics)
    text = ", ".join(
        f"{METRIC_LABELS[key]} = {int(value)}" if key == "n" else f"{METRIC_LABELS[key]} = {value:.2f}"
        for key, value in summary.items()
    )
    ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if identity or base_label or highlight_label:
        legend_below(ax)
    if title:
        ax.set_title(title)
    if owns_figure:
        fig.tight_layout()
    return fig
