"""Plotting helpers for accessibility and validated-enhancer evaluation outputs.

Most plots derive from the per-row results table produced by
:func:`regrex.evaluation.validated_enhancers.run_validated_enhancer_eval`.
The cell-type x enhancer prediction-heatmap helpers at the bottom of this module
work directly from a model's per-enhancer score matrix instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.evaluation.accessibility import AccessibilityConfig, AccessibilityCorrelations

logger = setup_logger(__name__)


def plot_accessibility_heatmap(
    result: AccessibilityCorrelations,
    config: AccessibilityConfig,
    out: Path,
    *,
    title: str,
) -> None:
    """Plot measured upper / predicted lower correlations on identical cell-type axes."""
    names = result.per_track["track"].tolist()
    cmap = plt.get_cmap(config.cmap).copy()
    cmap.set_bad("lightgrey")
    fig, ax = plt.subplots(figsize=(config.heatmap_size, config.heatmap_size), layout="constrained")
    try:
        image = ax.imshow(
            np.ma.masked_invalid(result.combined_correlation),
            cmap=cmap,
            vmin=config.vmin,
            vmax=config.vmax,
            interpolation="nearest",
        )
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=config.label_fontsize)
        ax.set_yticks(range(len(names)), names, fontsize=config.label_fontsize)
        transform = "log1p" if config.log_transform else "untransformed"
        ax.set_title(
            f"{title}\nUpper: measured | Lower: predicted | Diagonal: measured vs predicted\n"
            f"{config.correlation_method.capitalize()}, {transform}; {len(result.measured):,} peaks",
            fontsize=config.title_fontsize,
        )
        ax.set_xlabel("Cell type")
        ax.set_ylabel("Cell type")
        fig.colorbar(
            image, ax=ax, shrink=0.7, label=f"{config.correlation_method.capitalize()} correlation", extend="both"
        )
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"correlation_heatmap.{suffix}", dpi=config.dpi)
    finally:
        plt.close(fig)


def _draw_accessibility_scatter(
    ax: plt.Axes,
    measured: np.ndarray,
    predicted: np.ndarray,
    config: AccessibilityConfig,
    rng: np.random.Generator,
    *,
    title: str,
    reporting_space: str,
) -> None:
    n_values = measured.size
    if config.max_scatter_points is not None and n_values > config.max_scatter_points:
        sample = rng.choice(n_values, size=config.max_scatter_points, replace=False)
        measured, predicted = measured[sample], predicted[sample]
    if config.density_indication:
        points = ax.hexbin(
            measured, predicted, gridsize=config.scatter_gridsize, mincnt=1, bins="log", cmap=config.cmap
        )
        ax.figure.colorbar(points, ax=ax, label="Plotted points per hexagon (log scale)")
    else:
        ax.scatter(measured, predicted, s=config.scatter_point_size, alpha=config.scatter_alpha, rasterized=True)
    ax.margins(config.scatter_padding)
    if config.square or config.identity_line:
        # Matplotlib expands constant-valued axes safely; share those limits
        # instead of inventing a signal-scale-dependent minimum range.
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        limits = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
        if config.identity_line:
            ax.plot(limits, limits, "--", color="black", linewidth=1, label="y = x")
            ax.legend(loc="lower right")
        if config.square:
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            ax.set_aspect("equal", adjustable="box")
    scale = f"log1p({reporting_space})" if config.log_transform else reporting_space
    ax.set_xlabel(f"Measured accessibility [{scale}]")
    ax.set_ylabel(f"Predicted accessibility [{scale}]")
    ax.set_title(f"{title}\nPlotted {measured.size:,} / {n_values:,} values", fontsize=config.scatter_fontsize)


def plot_accessibility_scatter(
    result: AccessibilityCorrelations,
    config: AccessibilityConfig,
    out: Path,
    *,
    title: str,
    reporting_space: str,
    seed: int,
) -> None:
    """Plot pooled peak/track values and, optionally, one PDF page per cell type.

    Density uses hexagonal counts of the displayed points, not a KDE. Sampling
    affects rendering only; annotations refer to full-data per-track statistics.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(seed)
    median = result.per_track["pearson"].median()
    fig, ax = plt.subplots(figsize=config.scatter_size, layout="constrained")
    try:
        _draw_accessibility_scatter(
            ax,
            result.measured.reshape(-1),
            result.predicted.reshape(-1),
            config,
            rng,
            title=f"{title}\nMedian per-cell-type Pearson r = {median:.3f} (all retained peaks)",
            reporting_space=reporting_space,
        )
        fig.savefig(out / "scatter.png", dpi=config.dpi)
    finally:
        plt.close(fig)
    if config.scatter_per_track:
        with PdfPages(out / "scatter_per_track.pdf") as pdf:
            for index, (_, row) in enumerate(result.per_track.iterrows()):
                fig, ax = plt.subplots(figsize=config.scatter_size, layout="constrained")
                try:
                    _draw_accessibility_scatter(
                        ax,
                        result.measured[:, index],
                        result.predicted[:, index],
                        config,
                        rng,
                        title=f"{title}\n{row['track']} | Pearson r = {row['pearson']:.3f}, Spearman = {row['spearman']:.3f}",
                        reporting_space=reporting_space,
                    )
                    pdf.savefig(fig, dpi=config.dpi)
                finally:
                    plt.close(fig)


def _ordered_labels(per_row: pd.DataFrame) -> list[str]:
    return sorted(per_row["target_label"].dropna().unique().tolist())


def _annotate_hits(per_row: pd.DataFrame) -> pd.DataFrame:
    df = per_row.copy()
    df["hit"] = [
        pred in set(tracks) for pred, tracks in zip(df["predicted_top1_track"], df["target_tracks"], strict=True)
    ]
    return df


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
    masked = np.ma.array(data, mask=mask)

    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="lightgrey")

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(labels) + 2), max(4, 0.4 * len(labels) + 2)))
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted cell type")
    ax.set_ylabel("Target cell type")
    ax.set_title("Confusion (row-normalized): target → predicted cell type")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="row fraction")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if mask[i, j]:
                continue
            value = data[i, j]
            if value > 0.05:
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.5 else "black",
                    fontsize=7,
                )
    for k in range(len(labels)):
        ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.2))
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_roc_overall(per_row_full: pd.DataFrame, out: Path, model_col: str = "model") -> None:
    """Overall ROC of best_target_score vs is_positive.

    When ``model_col`` is present in ``per_row_full`` and contains more than
    one distinct value, one curve is drawn per model; otherwise a single
    overall curve is drawn. Models (or the full table) with only one class
    present are skipped.
    """
    # Deferred import avoids a module cycle (validated_enhancers imports this module).
    from regrex.evaluation.validated_enhancers import model_output_subdir

    if "is_positive" not in per_row_full.columns:
        logger.warning("Skipping roc_overall: 'is_positive' column missing")
        return

    has_models = model_col in per_row_full.columns and per_row_full[model_col].dropna().nunique() > 1

    if has_models:
        models = sorted(per_row_full[model_col].dropna().unique().tolist())
        cmap = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        plotted = 0
        for i, name in enumerate(models):
            sub = per_row_full[per_row_full[model_col] == name]
            scores = sub["best_target_score"].to_numpy(dtype=float)
            is_pos = sub["is_positive"].to_numpy(dtype=bool).astype(int)
            if not _both_classes(is_pos):
                logger.warning("Skipping %s in roc_overall: only one class present", name)
                continue
            fpr, tpr, _ = roc_curve(is_pos, scores)
            roc_auc = auc(fpr, tpr)
            ax.plot(
                fpr,
                tpr,
                color=cmap(i % 10),
                linewidth=1.8,
                label=f"{model_output_subdir(name)} (AUC={roc_auc:.3f}, n={len(is_pos)})",
            )
            plotted += 1
        if plotted == 0:
            logger.warning("Skipping roc_overall: no model had both classes")
            plt.close(fig)
            return
        title = f"Overall ROC by {model_col} ({plotted} {model_col}{'s' if plotted != 1 else ''})"
    else:
        scores = per_row_full["best_target_score"].to_numpy(dtype=float)
        is_pos = per_row_full["is_positive"].to_numpy(dtype=bool).astype(int)
        if not _both_classes(is_pos):
            logger.warning("Skipping roc_overall: only one class present in is_positive")
            return
        fpr, tpr, _ = roc_curve(is_pos, scores)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, color="purple", linewidth=2.0, label=f"AUC = {roc_auc:.3f}")
        n_pos = int(is_pos.sum())
        n_neg = int(len(is_pos) - n_pos)
        title = f"Overall ROC (n+={n_pos}, n-={n_neg})"

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.001)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8 if has_models else 10)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_roc_per_celltype(per_row_full: pd.DataFrame, out: Path) -> None:
    """Per cell type ROC curves of best_target_score vs is_positive, with overall."""
    labels = _ordered_labels(per_row_full)
    scores = per_row_full["best_target_score"].to_numpy(dtype=float)
    is_pos = per_row_full["is_positive"].to_numpy(dtype=bool).astype(int)
    target_label = per_row_full["target_label"].to_numpy(dtype=object)

    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(7, 7))
    plotted = 0
    for i, label in enumerate(labels):
        mask = target_label == label
        y = is_pos[mask]
        s = scores[mask]
        if not _both_classes(y):
            continue
        fpr, tpr, _ = roc_curve(y, s)
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=cmap(i % 20),
            linewidth=1.2,
            alpha=0.85,
            label=f"{label} (AUC={roc_auc:.2f}, n={int(mask.sum())})",
        )
        plotted += 1

    if _both_classes(is_pos):
        fpr, tpr, _ = roc_curve(is_pos, scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color="black", linewidth=2.2, label=f"overall (AUC={roc_auc:.2f}, n={len(is_pos)})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.001)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC per cell type (best_target_score vs is_positive)\n{plotted} cell types with both classes")
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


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

    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(kept_labels) + 2), 4.5))
    positions = np.arange(len(kept_labels)) + 1
    parts = ax.violinplot(data, positions=positions, showmeans=False, showmedians=True, showextrema=True)
    bodies = parts["bodies"]
    assert isinstance(bodies, list)
    for body in bodies:
        body.set_facecolor("darkorange")
        body.set_edgecolor("black")
        body.set_alpha(0.6)
    rng = np.random.default_rng(0)
    for pos, values in zip(positions, data, strict=True):
        jitter = rng.uniform(-0.15, 0.15, size=values.size)
        ax.scatter(pos + jitter, values, color="black", s=8, alpha=0.5, zorder=3, linewidths=0)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{label}\n(n={n})" for label, n in zip(kept_labels, counts, strict=True)], rotation=45, ha="right"
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.6)
    ax.set_ylabel("min-gap")
    ax.set_title("Per cell type prediction-confidence gap (positives only)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_accuracy_per_celltype_by_model(per_row_full: pd.DataFrame, out: Path, model_col: str = "model") -> None:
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
    """
    # Deferred import avoids a module cycle (validated_enhancers imports this module).
    from regrex.evaluation.validated_enhancers import model_output_subdir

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

    x = np.arange(len(labels))
    n_models = len(models)
    width = 0.8 / n_models
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(labels) + 2), 5))
    for i, model in enumerate(models):
        # Skip NaNs (no rows for this model/label) to avoid matplotlib warnings.
        values = accuracy.loc[model].to_numpy(dtype=float)
        offsets = x + (i - (n_models - 1) / 2) * width
        finite = np.isfinite(values)
        ax.bar(offsets[finite], values[finite], width, color=cmap(i % 10), label=model_output_subdir(model))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{label}\n(n={n})" for label, n in zip(labels, n_per_label.tolist(), strict=True)], rotation=45, ha="right"
    )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("top-1 accuracy")
    ax.set_title(f"Per cell type top-1 accuracy by model ({n_models} model{'s' if n_models != 1 else ''})")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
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
    if cmap is None:
        cmap = "viridis" if normalize == "none" else "RdBu_r"
    n_rows, n_cols = values.shape

    fig_w = min(40.0, max(8.0, n_cols * 0.04 + 3.0))
    fig_h = max(4.0, n_rows * 0.28 + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    if normalize == "none":
        im = ax.imshow(values, aspect="auto", cmap=cmap)
    else:
        vmax = float(np.nanmax(np.abs(values))) or 1.0
        im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(matrix.celltypes, fontsize=8)
    ax.set_ylabel("Predicted cell type (model track)")

    if n_cols <= max_xticklabels:
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(matrix.enhancer_ids, rotation=90, fontsize=6)
        ax.set_xlabel("Enhancer")
    else:
        ax.set_xticks([])
        ax.set_xlabel(f"Enhancer (n={n_cols}, grouped by target cell type)")

    for span in spans[1:]:
        ax.axvline(span.start - 0.5, color="white", linewidth=0.6)

    if spans:
        secax = ax.secondary_xaxis("top")
        secax.set_xticks([(span.start + span.end - 1) / 2 for span in spans])
        secax.set_xticklabels([span.label for span in spans], rotation=90, fontsize=7)
        secax.set_xlabel("Target cell type (annotated)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label(cbar_label)
    ax.set_title(title)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    logger.info("Wrote heatmap to %s", output_path)
    return output_path
