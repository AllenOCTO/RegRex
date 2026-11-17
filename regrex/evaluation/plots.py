"""Plotting helpers for accessibility and validated-enhancer evaluation outputs.

Most plots derive from the per-row results table produced by
:func:`regrex.evaluation.validated_enhancers.run_validated_enhancer_eval`.
The cell-type x enhancer prediction-heatmap helpers at the bottom of this module
work directly from a model's per-enhancer score matrix instead.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text

from regrex.plotting import (
    SIGNAL_COLORS,
    export_figure,
    ordered_colors,
    plot_distributions,
    plot_grouped_bars,
    plot_heatmap,
    plot_measured_predicted,
    plot_roc,
    publication_style,
)
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.evaluation.accessibility import AccessibilityConfig, AccessibilityCorrelations

logger = setup_logger(__name__)


def _set_title_fontsize(ax: plt.Axes, fontsize: float) -> None:
    """Resize whichever title slot the active style uses (publication style titles sit at the left)."""
    for loc in ("left", "center", "right"):
        text = ax.get_title(loc=loc)
        if text:
            ax.set_title(text, loc=loc, fontsize=fontsize)


def plot_accessibility_heatmap(
    result: AccessibilityCorrelations,
    config: AccessibilityConfig,
    out: Path,
    *,
    title: str,
) -> list[Path]:
    """Draw measured (upper) and predicted (lower) correlations on identical cell-type axes.

    The diagonal pairs each cell type's measured and predicted values. Undefined
    correlations stay NaN and are drawn in the shared missing-value grey.
    """
    names = result.per_track["track"].tolist()
    transform = "log1p" if config.log_transform else "untransformed"
    method = config.correlation_method.capitalize()
    with publication_style():
        fig = plot_heatmap(
            result.combined_correlation,
            row_labels=names,
            col_labels=names,
            vmin=config.vmin,
            vmax=config.vmax,
            cmap=config.cmap,
            colorbar_label=f"{method} correlation",
            xlabel="Cell type",
            ylabel="Cell type",
            title=(
                f"{title}\nUpper: measured | Lower: predicted | Diagonal: measured vs predicted\n"
                f"{method}, {transform}; {len(result.measured):,} peaks"
            ),
            max_tick_labels=len(names),
            figsize=(config.heatmap_size, config.heatmap_size),
        )
        ax = fig.axes[0]
        ax.set_aspect("equal")
        ax.tick_params(axis="both", labelsize=config.label_fontsize)
        _set_title_fontsize(ax, config.title_fontsize)
        fig.tight_layout()
    try:
        return export_figure(fig, out / "correlation_heatmap", formats=("png", "pdf"), dpi=config.dpi)
    finally:
        plt.close(fig)


def _accessibility_scatter_figure(
    measured: np.ndarray,
    predicted: np.ndarray,
    config: AccessibilityConfig,
    rng: np.random.Generator,
    *,
    title: str,
    reporting_space: str,
) -> plt.Figure:
    """Draw one measured-versus-predicted panel of the report.

    Sampling only thins what is drawn, and the seeded ``rng`` keeps it reproducible. ``title``
    carries the full-data statistics, and the shared annotation counts the drawn points, so the
    two never describe different populations under one label. The title names the sampling only
    when it dropped values, because the annotation already reports the count when it did not.
    """
    n_values = measured.size
    if config.max_scatter_points is not None and n_values > config.max_scatter_points:
        sample = rng.choice(n_values, size=config.max_scatter_points, replace=False)
        measured, predicted = measured[sample], predicted[sample]
    sampled = measured.size < n_values
    scale = f"log1p({reporting_space})" if config.log_transform else reporting_space
    with publication_style():
        fig = plot_measured_predicted(
            measured,
            predicted,
            identity=config.identity_line,
            metrics=(),
            density=config.scatter_gridsize if config.density_indication else None,
            size=config.scatter_point_size,
            alpha=config.scatter_alpha,
            xlabel=f"Measured accessibility [{scale}]",
            ylabel=f"Predicted accessibility [{scale}]",
            title=f"{title}\nPlotted {measured.size:,} of {n_values:,} values" if sampled else title,
            figsize=(config.scatter_size[0], config.scatter_size[1]),
            max_points=max(measured.size, 1),  # the report's own cap is the budget
        )
        ax = fig.axes[0]
        _set_title_fontsize(ax, config.scatter_fontsize)
        ax.margins(config.scatter_padding)
        if config.square:
            # Matplotlib expands constant-valued axes safely; share those limits instead of
            # inventing a signal-scale-dependent minimum range.
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            limits = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()
    return fig


def plot_accessibility_scatter(
    result: AccessibilityCorrelations,
    config: AccessibilityConfig,
    out: Path,
    *,
    title: str,
    reporting_space: str,
    seed: int,
) -> list[Path]:
    """Plot pooled peak/track values and, optionally, one PDF page per cell type.

    Density uses hexagonal counts of the displayed points, not a KDE. Titles quote the
    full-data per-track statistics, whatever the plotted subsample.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(seed)
    median = result.per_track["pearson"].median()
    fig = _accessibility_scatter_figure(
        result.measured.reshape(-1),
        result.predicted.reshape(-1),
        config,
        rng,
        title=f"{title}\nMedian per-cell-type Pearson r = {median:.3f} (all retained peaks)",
        reporting_space=reporting_space,
    )
    try:
        paths = export_figure(fig, out / "scatter", formats=("png",), dpi=config.dpi)
    finally:
        plt.close(fig)
    if config.scatter_per_track:
        pdf_path = out / "scatter_per_track.pdf"
        with PdfPages(pdf_path) as pdf:
            for index, (_, row) in enumerate(result.per_track.iterrows()):
                fig = _accessibility_scatter_figure(
                    result.measured[:, index],
                    result.predicted[:, index],
                    config,
                    rng,
                    title=(
                        f"{title}\n{row['track']} | Pearson r = {row['pearson']:.3f}, "
                        f"Spearman = {row['spearman']:.3f} (all retained peaks)"
                    ),
                    reporting_space=reporting_space,
                )
                try:
                    pdf.savefig(fig, dpi=config.dpi)
                finally:
                    plt.close(fig)
        paths.append(pdf_path)
    return paths


def _ordered_labels(per_row: pd.DataFrame) -> list[str]:
    return sorted(per_row["target_label"].dropna().unique().tolist())


def _annotate_hits(per_row: pd.DataFrame) -> pd.DataFrame:
    df = per_row.copy()
    df["hit"] = [
        pred in set(tracks) for pred, tracks in zip(df["predicted_top1_track"], df["target_tracks"], strict=True)
    ]
    return df


_TITLE_MARGIN = 0.02  # fraction of the figure width kept clear at each edge of a title line
_TITLE_FIT_PASSES = 4


def _literal(text: str) -> str:
    """Escape ``$`` so Matplotlib draws user-supplied text as-is instead of parsing mathtext."""
    return text.replace("$", r"\$")


def _prefixed(prefix: str | None, title: str) -> str:
    """Put ``prefix`` on its own first title line, drawn literally; :func:`_fit_title` then wraps it."""
    return f"{_literal(prefix)}\n{title}" if prefix else title


def _wrap_to_width(text: str, available: float, measure: Callable[[str], float]) -> list[str]:
    """Greedily wrap ``text`` so each line's drawn width is at most ``available`` pixels.

    Lines break at spaces or after ``/`` (so checkpoint paths split between directories); a
    piece wider than a whole line is split between characters.
    """
    pieces: list[str] = []
    for chunk in (c for c in re.split(r"(\s+|(?<=/))", text) if c):
        while len(chunk) > 1 and measure(chunk.strip()) > available:
            cut = 1
            while cut < len(chunk) - 1 and measure(chunk[: cut + 1]) <= available:
                cut += 1
            pieces.append(chunk[:cut])
            chunk = chunk[cut:]
        pieces.append(chunk)
    lines: list[str] = []
    line = ""
    for piece in pieces:
        if line.strip() and measure((line + piece).rstrip()) > available:
            lines.append(line.rstrip())
            line = piece.lstrip()
        else:
            line += piece
    if line.strip():
        lines.append(line.rstrip())
    return lines


def _fit_title(fig: Figure, prefix: str | None, title: str) -> None:
    """Wrap ``prefix`` to the drawn width of the figure's title and grow the figure to fit it.

    The prefix carries user-supplied cohort or entry names, whose rendered width cannot be
    predicted from their length. Each prefix line is measured with the title's own font against
    the space the title's alignment leaves on the canvas, and the figure grows by the title
    height beyond two lines, so the axes keep their size. Layout moves the axes (an equal-aspect
    ROC panel recentres when the figure grows), so the fit is re-measured after each layout,
    with the panel's aspect applied as it will be drawn.
    """
    if not prefix:
        return
    ax = fig.axes[0]
    drawn = _prefixed(prefix, title)
    (artist,) = [c for c in ax.get_children() if isinstance(c, Text) and c.get_text() == drawn]
    try:
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]  # Agg-based canvases only
    except AttributeError:
        logger.warning("Cannot measure the title of %r on this canvas; it is drawn unwrapped", prefix)
        return
    base_height = fig.get_figheight()
    artist.set_text(f"X\n{title}")
    two_lines = artist.get_window_extent(renderer).height

    def measure(text: str) -> float:
        artist.set_text(_literal(text))
        return float(artist.get_window_extent(renderer).width)

    for _ in range(_TITLE_FIT_PASSES):
        fig.tight_layout()
        ax.apply_aspect()  # an equal-aspect panel takes its drawn (square) box only now
        fig_width = fig.bbox.width
        margin = _TITLE_MARGIN * fig_width
        axes_box = ax.get_window_extent(renderer)
        align = artist.get_horizontalalignment()
        if align == "left":
            available = fig_width - margin - axes_box.x0
        elif align == "right":
            available = axes_box.x1 - margin
        else:
            centre = (axes_box.x0 + axes_box.x1) / 2
            available = 2 * min(centre, fig_width - centre) - 2 * margin
        lines = _wrap_to_width(prefix, available, measure)
        artist.set_text("\n".join([*(_literal(line) for line in lines), title]))
        extra = max(0.0, artist.get_window_extent(renderer).height - two_lines)
        fig.set_figheight(base_height + extra / fig.dpi)
        fig.tight_layout()
        ax.apply_aspect()
        box = artist.get_window_extent(renderer)
        if box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height:
            return
    logger.warning("Title %r may not fit its figure after %d layout passes", prefix, _TITLE_FIT_PASSES)


def _both_classes(y: np.ndarray) -> bool:
    return y.size > 0 and y.min() == 0 and y.max() == 1


def plot_confusion(per_row: pd.DataFrame, out: Path) -> None:
    """Row-normalized confusion heatmap: target label vs predicted target label.

    Both axes use the set of target labels in sorted order. The predicted top-1
    track is mapped to its target label via ``predicted_top1_target_label``
    (populated in :mod:`regrex.evaluation.validated_enhancers`); a
    track outside the target_to_track mapping falls back to the track name.
    """
    predicted_col = (
        "predicted_top1_target_label" if "predicted_top1_target_label" in per_row.columns else "predicted_top1_track"
    )
    labels = sorted(set(per_row["target_label"].dropna().unique()) | set(per_row[predicted_col].dropna().unique()))
    matrix = pd.crosstab(per_row["target_label"], per_row[predicted_col]).reindex(
        index=labels, columns=labels, fill_value=0
    )
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    normalized = matrix.div(row_sums.replace(0, 1), axis=0)

    data = normalized.values.astype(float)
    mask = np.zeros_like(data, dtype=bool)
    mask[(row_sums == 0).to_numpy(), :] = True
    mask[:, (col_sums == 0).to_numpy()] = True
    data[mask] = np.nan  # rows/columns without observations are drawn grey

    fig = plot_heatmap(
        data,
        row_labels=labels,
        col_labels=labels,
        vmin=0,
        vmax=1,
        annotate=True,
        colorbar_label="row fraction",
        xlabel="Predicted cell type",
        ylabel="Target cell type",
        title="Confusion (row-normalized): target → predicted cell type",
        figsize=(max(3.5, 0.3 * len(labels) + 1.5), max(3.0, 0.3 * len(labels) + 1.2)),
    )
    ax = fig.axes[0]
    for k in range(len(labels)):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=0.8))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_roc_overall(
    per_row_full: pd.DataFrame, out: Path, model_col: str = "model", title_prefix: str | None = None
) -> None:
    """Overall ROC of best_target_score vs is_positive.

    When ``model_col`` is present in ``per_row_full`` and contains more than
    one distinct value, one curve is drawn per model; otherwise a single
    overall curve is drawn. Models (or the full table) with only one class
    present are skipped. ``title_prefix`` (for example the cohort) is the first
    title line when given.
    """
    # Deferred import avoids a module cycle (validated_enhancers imports this module).

    if "is_positive" not in per_row_full.columns:
        logger.warning("Skipping roc_overall: 'is_positive' column missing")
        return

    has_models = model_col in per_row_full.columns and per_row_full[model_col].dropna().nunique() > 1

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if has_models:
        names = sorted(per_row_full[model_col].dropna().unique().tolist())
        display = _model_display_names(names)
        for name in names:
            sub = per_row_full[per_row_full[model_col] == name]
            is_pos = sub["is_positive"].to_numpy(dtype=bool).astype(int)
            if not _both_classes(is_pos):
                logger.warning("Skipping %s in roc_overall: only one class present", name)
                continue
            curves[f"{display[name]} (n={len(is_pos)})"] = (
                is_pos,
                sub["best_target_score"].to_numpy(dtype=float),
            )
        if not curves:
            logger.warning("Skipping roc_overall: no model had both classes")
            return
        title = f"Overall ROC by {model_col} ({len(curves)} {model_col}{'s' if len(curves) != 1 else ''})"
    else:
        is_pos = per_row_full["is_positive"].to_numpy(dtype=bool).astype(int)
        if not _both_classes(is_pos):
            logger.warning("Skipping roc_overall: only one class present in is_positive")
            return
        n_pos = int(is_pos.sum())
        curves["overall"] = (is_pos, per_row_full["best_target_score"].to_numpy(dtype=float))
        title = f"Overall ROC (n+={n_pos}, n-={len(is_pos) - n_pos})"

    fig = plot_roc(curves, title=_prefixed(title_prefix, title))
    _fit_title(fig, title_prefix, title)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_roc_per_celltype(per_row_full: pd.DataFrame, out: Path) -> None:
    """Per cell type ROC curves of best_target_score vs is_positive, with overall."""
    labels = _ordered_labels(per_row_full)
    scores = per_row_full["best_target_score"].to_numpy(dtype=float)
    is_pos = per_row_full["is_positive"].to_numpy(dtype=bool).astype(int)
    target_label = per_row_full["target_label"].to_numpy(dtype=object)

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label in labels:
        mask = target_label == label
        if _both_classes(is_pos[mask]):
            curves[f"{label} (n={int(mask.sum())})"] = (is_pos[mask], scores[mask])
    n_celltypes = len(curves)
    if _both_classes(is_pos):
        curves[f"overall (n={len(is_pos)})"] = (is_pos, scores)
    if not curves:
        logger.warning("Skipping roc_per_celltype: no group had both classes")
        return

    colors = _celltype_curve_colors(n_celltypes, overall=len(curves) > n_celltypes)
    fig = plot_roc(
        curves,
        colors=colors,
        title=f"ROC per cell type (best_target_score vs is_positive)\n{n_celltypes} cell types with both classes",
        figsize=(5.0, 5.0),
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)


def _model_display_names(models: Sequence[str]) -> dict[str, str]:
    """Map each model reference to a short, unique display label, escaped for Matplotlib.

    Labels start as the checkpoint basename. Labels shared by several models are widened one
    parent directory at a time (``best`` -> ``runA/best`` -> ``exp1/runA/best``) and finally to
    the full reference. Widening repeats until no two labels match, so a widened label never
    lands on another model's label, and full references are distinct, so every model keeps
    its own series.
    """
    from regrex.evaluation.validated_enhancers import model_output_subdir

    def label(model: str, depth: int) -> str:
        parents = [part for part in Path(model).parent.parts if part != "/"] if "/" in model else []
        if depth == 0:
            return model_output_subdir(model)
        if depth > len(parents):
            return model
        return "/".join([*parents[-depth:], model_output_subdir(model)])

    depths = dict.fromkeys(models, 0)
    while True:
        labels = {model: label(model, depth) for model, depth in depths.items()}
        counts = Counter(labels.values())
        clashing = [model for model, text in labels.items() if counts[text] > 1 and text != model]
        if not clashing:
            return {model: _literal(text) for model, text in labels.items()}
        for model in clashing:
            depths[model] += 1


def _celltype_curve_colors(n_celltypes: int, *, overall: bool) -> list[str]:
    """Return ordered colours for per-cell-type curves plus black for the overall curve."""
    from regrex.plotting import ordered_colors

    colors = list(ordered_colors([str(i) for i in range(n_celltypes)]).values())
    return colors + (["black"] if overall else [])


def plot_min_gap_per_celltype(per_row_positives: pd.DataFrame, out: Path) -> None:
    """Violin plot of top1-top2 score gap per cell type (positives only).

    The gap is the margin by which the predicted top track exceeds the runner-up.
    Restricted to true-positive enhancers so the values reflect prediction
    confidence on correctly-targetable inputs.
    """
    labels = _ordered_labels(per_row_positives)
    grouped = per_row_positives.groupby("target_label")["top1_top2_gap"]
    data: list[np.ndarray] = []
    kept_labels: list[str] = []
    counts: list[int] = []
    for label in labels:
        values = grouped.get_group(label).to_numpy(dtype=float) if label in grouped.groups else np.empty(0)
        if values.size == 0:
            continue
        data.append(values)
        kept_labels.append(label)
        counts.append(int(values.size))

    if not data:
        logger.warning("Skipping min_gap_per_celltype: no positive rows")
        return

    fig = plot_distributions(
        data,
        [f"{label}\n(n={n})" for label, n in zip(kept_labels, counts, strict=True)],
        kind="violin",
        colors=[SIGNAL_COLORS["predicted"]] * len(data),
        showmeans=False,
        showmedians=True,
        showextrema=True,
        points=True,
        seed=0,
        label_rotation=45,
        ylabel="min-gap",
        title="Per cell type prediction-confidence gap (positives only)",
        figsize=(max(3.5, 0.4 * len(kept_labels) + 1.5), 3.0),
    )
    fig.axes[0].axhline(0, color="gray", linestyle=":", linewidth=0.6)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_accuracy_per_celltype_by_model(
    per_row_full: pd.DataFrame, out: Path, model_col: str = "model", title_prefix: str | None = None
) -> None:
    """Grouped bar chart of per cell type top-1 accuracy, one bar per model.

    A row is a hit when its predicted top-1 track is among the row's target
    tracks (see :func:`_annotate_hits`); accuracy is the mean hit rate per
    ``(model, target cell type)``. Cell types a model has no rows for are left
    blank for that model. Gives an overall view of where each model — including
    a measured-signal oracle — succeeds across cell types.

    Args:
        per_row_full: Combined per-row table across models (needs ``model_col``,
            ``target_label``, ``predicted_top1_track``, and ``target_tracks``).
        out: Output PNG path.
        model_col: Column identifying the model.
        title_prefix: Optional context (for example the cohort) shown as the first title line.
    """
    # Deferred import avoids a module cycle (validated_enhancers imports this module).

    required = {model_col, "target_label", "predicted_top1_track", "target_tracks"}
    missing = required - set(per_row_full.columns)
    if missing:
        logger.warning("Skipping accuracy_per_celltype_by_model: missing columns %s", sorted(missing))
        return

    df = _annotate_hits(per_row_full)
    labels = _ordered_labels(df)
    models = sorted(df[model_col].dropna().unique().tolist())
    if not labels or not models:
        logger.warning("Skipping accuracy_per_celltype_by_model: no cell-type labels or models")
        return

    accuracy = (
        df.groupby([model_col, "target_label"])["hit"]
        .mean()
        .unstack("target_label")
        .reindex(index=models, columns=labels)
    )
    # Representative per-cell-type count for the x-axis annotation (max across
    # models; equal for all when models share the same scored rows).
    n_per_label = (
        df.groupby([model_col, "target_label"])
        .size()
        .groupby("target_label")
        .max()
        .reindex(labels)
        .fillna(0)
        .astype(int)
    )

    table = accuracy.T  # groups (cell types) as index, series (models) as columns
    table.index = [f"{label}\n(n={n})" for label, n in zip(labels, n_per_label.tolist(), strict=True)]
    display = _model_display_names(models)
    table.columns = [display[model] for model in models]
    title = f"Per cell type top-1 accuracy by model ({len(models)} model{'s' if len(models) != 1 else ''})"
    fig = plot_grouped_bars(
        table,
        colors=list(
            ordered_colors(table.columns).values()
        ),  # past eight models hues are ordered; labels carry identity
        ylabel="top-1 accuracy",
        title=_prefixed(title_prefix, title),
        figsize=(max(4.0, 0.5 * len(labels) + 1.5), 3.0),
    )
    fig.axes[0].set_ylim(0, 1.0)
    _fit_title(fig, title_prefix, title)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_validated_enhancer_results(per_row: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate validated-enhancer plots: confusion, ROC overall/per-cell-type, and min-gap violin.

    The confusion and min-gap plots are restricted to true-positive rows when
    ``is_positive`` is available. ROC plots use the full per-row table because
    AUROC requires both classes.

    Args:
        per_row: DataFrame produced by ``run_validated_enhancer_eval``.
        output_dir: Directory where PNGs are written; created if missing.

    Returns:
        Paths of the written PNGs (in deterministic order).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if per_row.empty:
        logger.warning("Skipping validated-enhancer plots: per-row table is empty")
        return []

    has_class_labels = "is_positive" in per_row.columns and "enhancer_class" in per_row.columns
    full = _annotate_hits(per_row)
    positives = full[full["is_positive"]] if has_class_labels else full

    written: list[Path] = []

    if not positives.empty:
        confusion_path = output_dir / "confusion_target_vs_predicted.png"
        plot_confusion(positives, confusion_path)
        written.append(confusion_path)

        min_gap_path = output_dir / "min_gap_per_celltype.png"
        plot_min_gap_per_celltype(positives, min_gap_path)
        if min_gap_path.exists():
            written.append(min_gap_path)
    else:
        logger.warning("No positive rows available; skipping confusion and min-gap plots")

    if has_class_labels:
        roc_overall_path = output_dir / "roc_overall.png"
        plot_roc_overall(full, roc_overall_path)
        if roc_overall_path.exists():
            written.append(roc_overall_path)

        roc_per_celltype_path = output_dir / "roc_per_celltype.png"
        plot_roc_per_celltype(full, roc_per_celltype_path)
        if roc_per_celltype_path.exists():
            written.append(roc_per_celltype_path)

    logger.info("Wrote %d validated-enhancer plots to %s", len(written), output_dir)
    return written


# ---------------------------------------------------------------------------
# Cell-type x enhancer prediction heatmaps
# ---------------------------------------------------------------------------
#
# Turns the ``(n_enhancers, n_tracks)`` score matrix produced by
# :func:`regrex.evaluation.validated_enhancers.score_validated_enhancer_entry`
# into a heatmap whose rows are the model's predicted cell types (output tracks)
# and whose columns are individual enhancers, grouped by their annotated target
# cell type. The pure helpers (matrix assembly, ordering, normalization) are
# separated from the rendering so the data transforms can be unit-tested.

NormalizeMode = str
NORMALIZE_MODES: tuple[str, ...] = ("none", "per_enhancer", "per_celltype")


@dataclass
class PredictionMatrix:
    """Cell-type x enhancer prediction matrix.

    Attributes:
        scores: ``(n_celltypes, n_enhancers)`` float array of predicted scores.
        celltypes: Row labels — the model's output track names.
        enhancer_ids: Column labels — one identifier per enhancer.
        target_labels: Annotated target cell type for each enhancer column,
            parallel to ``enhancer_ids``.
    """

    scores: np.ndarray
    celltypes: list[str]
    enhancer_ids: list[str]
    target_labels: list[str]


@dataclass
class GroupSpan:
    """A contiguous run of columns sharing one target label.

    ``[start, end)`` is a half-open column-index interval into
    :attr:`PredictionMatrix.scores`.
    """

    label: str
    start: int
    end: int


def build_prediction_matrix(
    scores: np.ndarray,
    celltypes: list[str],
    enhancer_ids: list[str],
    target_labels: list[str],
) -> PredictionMatrix:
    """Assemble a :class:`PredictionMatrix` from per-enhancer scores.

    Args:
        scores: ``(n_enhancers, n_celltypes)`` score array (the layout returned
            by the validated-enhancer scorer); transposed internally so cell
            types index the rows. A torch tensor is accepted and moved to CPU.
        celltypes: Model track names, length ``n_celltypes``.
        enhancer_ids: Enhancer identifiers, length ``n_enhancers``.
        target_labels: Annotated target cell type per enhancer, length
            ``n_enhancers``.

    Returns:
        A :class:`PredictionMatrix` with ``scores`` of shape
        ``(n_celltypes, n_enhancers)``.

    Raises:
        ValueError: If ``scores`` is not 2-D or any label length disagrees with
            the score array.
    """
    if hasattr(scores, "detach"):  # torch.Tensor
        scores = scores.detach().cpu().numpy()
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        msg = f"Expected a 2-D (n_enhancers, n_celltypes) score array, got shape {scores.shape}"
        logger.error(msg)
        raise ValueError(msg)
    n_enhancers, n_celltypes = scores.shape
    if len(celltypes) != n_celltypes:
        msg = f"celltypes length {len(celltypes)} != score columns {n_celltypes}"
        logger.error(msg)
        raise ValueError(msg)
    if len(enhancer_ids) != n_enhancers or len(target_labels) != n_enhancers:
        msg = (
            f"enhancer_ids ({len(enhancer_ids)}) and target_labels ({len(target_labels)}) "
            f"must both have length {n_enhancers}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return PredictionMatrix(
        scores=scores.T.copy(),
        celltypes=list(celltypes),
        enhancer_ids=list(enhancer_ids),
        target_labels=list(target_labels),
    )


def sort_celltypes(matrix: PredictionMatrix) -> PredictionMatrix:
    """Return a copy with rows sorted alphabetically by cell type."""
    order = sorted(range(len(matrix.celltypes)), key=lambda i: matrix.celltypes[i])
    return PredictionMatrix(
        scores=matrix.scores[order, :],
        celltypes=[matrix.celltypes[i] for i in order],
        enhancer_ids=matrix.enhancer_ids,
        target_labels=matrix.target_labels,
    )


def order_enhancers_by_target(matrix: PredictionMatrix) -> tuple[PredictionMatrix, list[GroupSpan]]:
    """Sort columns by ``(target_label, enhancer_id)`` and return group spans.

    Returns:
        The reordered matrix and one :class:`GroupSpan` per contiguous run of
        equal target labels, in column order.
    """
    order = sorted(
        range(len(matrix.enhancer_ids)),
        key=lambda i: (matrix.target_labels[i], matrix.enhancer_ids[i]),
    )
    target_labels = [matrix.target_labels[i] for i in order]
    reordered = PredictionMatrix(
        scores=matrix.scores[:, order],
        celltypes=matrix.celltypes,
        enhancer_ids=[matrix.enhancer_ids[i] for i in order],
        target_labels=target_labels,
    )

    spans: list[GroupSpan] = []
    start = 0
    for j in range(1, len(target_labels) + 1):
        if j == len(target_labels) or target_labels[j] != target_labels[start]:
            spans.append(GroupSpan(label=target_labels[start], start=start, end=j))
            start = j
    return reordered, spans


def normalize_scores(scores: np.ndarray, mode: NormalizeMode) -> tuple[np.ndarray, str]:
    """Normalize the heatmap values, returning the array and a colorbar label.

    Modes:
        ``none``: raw predicted scores (no transform).
        ``per_enhancer``: z-score each enhancer column across cell types — makes
            which cell type a model favors per enhancer comparable across
            enhancers with different baseline magnitudes.
        ``per_celltype``: z-score each cell-type row across enhancers.

    Columns/rows with zero variance map to all-zeros to avoid division by zero.
    """
    if mode == "none":
        return scores, "predicted activity"
    if mode == "per_enhancer":
        axis, label = 0, "z-score across cell types (per enhancer)"
    elif mode == "per_celltype":
        axis, label = 1, "z-score across enhancers (per cell type)"
    else:
        msg = f"Unknown normalize mode '{mode}'. Expected one of {NORMALIZE_MODES}."
        logger.error(msg)
        raise ValueError(msg)
    mean = scores.mean(axis=axis, keepdims=True)
    std = scores.std(axis=axis, keepdims=True)
    safe_std = np.where(std > 0, std, 1.0)
    normalized = np.where(std > 0, (scores - mean) / safe_std, 0.0)
    return normalized, label


def matrix_to_dataframe(matrix: PredictionMatrix) -> pd.DataFrame:
    """Return the matrix as a DataFrame with a ``(target_label, enhancer_id)`` column index."""
    columns = pd.MultiIndex.from_arrays(
        [matrix.target_labels, matrix.enhancer_ids],
        names=["target_label", "enhancer_id"],
    )
    return pd.DataFrame(matrix.scores, index=matrix.celltypes, columns=columns)


def plot_prediction_heatmap(
    matrix: PredictionMatrix,
    spans: list[GroupSpan],
    *,
    output_path: Path,
    title: str,
    normalize: NormalizeMode = "none",
    cmap: str | None = None,
    dpi: int = 300,
    max_xticklabels: int = 60,
) -> Path:
    """Render a cell-type x enhancer heatmap to ``output_path``.

    Rows are the model's predicted cell types; columns are enhancers grouped by
    annotated target cell type (drawn as a top axis with white separators).
    Enhancer identifiers are shown on the bottom axis only when there are at
    most ``max_xticklabels`` columns.

    Returns:
        ``output_path``.
    """
    values, cbar_label = normalize_scores(matrix.scores, normalize)
    n_rows, n_cols = values.shape

    fig = plot_heatmap(
        values,
        row_labels=matrix.celltypes,
        col_labels=matrix.enhancer_ids,
        column_groups=[(span.label, span.start, span.end) for span in spans],
        group_xlabel="Target cell type (annotated)",
        kind="sequential" if normalize == "none" else "diverging",
        cmap=cmap,
        colorbar_label=cbar_label,
        ylabel="Predicted cell type (model track)",
        xlabel="Enhancer" if n_cols <= max_xticklabels else f"Enhancer (n={n_cols}, grouped by target cell type)",
        title=title,
        max_tick_labels=max(max_xticklabels, n_rows),
        figsize=(min(40.0, max(6.0, n_cols * 0.04 + 3.0)), max(3.0, n_rows * 0.22 + 2.0)),
    )
    ax = fig.axes[0]
    if n_cols > max_xticklabels:
        ax.set_xticks([])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    logger.info("Wrote heatmap to %s", output_path)
    return output_path
