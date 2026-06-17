"""Plotting helpers for validated-enhancer evaluation outputs.

All plots derive from the per-row results table produced by
:func:`enhancerdesigner.evaluation.validated_enhancers.run_validated_enhancer_eval`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend — must be set before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _ordered_labels(per_row: pd.DataFrame) -> list[str]:
    return sorted(per_row["target_label"].dropna().unique().tolist())


def _annotate_hits(per_row: pd.DataFrame) -> pd.DataFrame:
    df = per_row.copy()
    df["hit"] = df.apply(lambda r: r["predicted_top1_track"] in list(r["target_tracks"]), axis=1)
    return df


def _both_classes(y: np.ndarray) -> bool:
    return y.size > 0 and y.min() == 0 and y.max() == 1


def plot_confusion(per_row: pd.DataFrame, out: Path) -> None:
    """Row-normalized confusion heatmap: target label vs predicted target label.

    Both axes use the set of target labels in sorted order. The predicted top-1
    track is mapped to its target label via ``predicted_top1_target_label``
    (populated in :mod:`enhancerdesigner.evaluation.validated_enhancers`); a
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
    from enhancerdesigner.evaluation.validated_enhancers import model_output_subdir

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
