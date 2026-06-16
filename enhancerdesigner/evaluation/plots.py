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

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _ordered_labels(per_row: pd.DataFrame) -> list[str]:
    return sorted(per_row["target_label"].unique().tolist())


def _annotate_hits(per_row: pd.DataFrame) -> pd.DataFrame:
    df = per_row.copy()
    df["hit"] = df.apply(lambda r: r["predicted_top1_track"] in list(r["target_tracks"]), axis=1)
    return df


def plot_top1_accuracy(per_row: pd.DataFrame, out: Path) -> None:
    """Per cell type top-1 accuracy bar plot with overall mean line and per-class n labels."""
    labels = _ordered_labels(per_row)
    grouped = per_row.groupby("target_label")
    acc = [grouped.get_group(label)["hit"].mean() for label in labels]
    counts = [len(grouped.get_group(label)) for label in labels]

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(labels) + 2), 4))
    bars = ax.bar(labels, acc, color="steelblue")
    overall = per_row["hit"].mean()
    ax.axhline(overall, color="black", linestyle="--", linewidth=0.8, label=f"overall = {overall:.2f}")
    for bar, n in zip(bars, counts, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"n={n}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Top-1 accuracy")
    ax.set_title("Per cell type top-1 accuracy")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_gap(per_row: pd.DataFrame, out: Path) -> None:
    """Per cell type confidence gap (top1 - top2): mean bar + min-gap marker."""
    labels = _ordered_labels(per_row)
    grouped = per_row.groupby("target_label")["top1_top2_gap"]
    mean_gap = [grouped.get_group(label).mean() for label in labels]
    min_gap = [grouped.get_group(label).min() for label in labels]

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(labels) + 2), 4))
    x = np.arange(len(labels))
    ax.bar(x, mean_gap, color="darkorange", label="mean gap")
    ax.scatter(x, min_gap, color="black", marker="v", s=30, zorder=3, label="min gap")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Top1 - Top2 score gap")
    ax.set_title("Per cell type prediction confidence (gap to runner-up)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_normalized_rank(per_row: pd.DataFrame, out: Path) -> None:
    """Per cell type mean normalized target rank with std error bars."""
    labels = _ordered_labels(per_row)
    grouped = per_row.groupby("target_label")["target_rank_normalized"]
    mean_rank = np.array([grouped.get_group(label).mean() for label in labels])
    std_rank = np.array([grouped.get_group(label).std(ddof=0) for label in labels])

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(labels) + 2), 4))
    ax.bar(labels, mean_rank, yerr=std_rank, color="seagreen", capsize=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized target rank  (1 = best)")
    ax.set_title("Per cell type target-track ranking quality")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(per_row: pd.DataFrame, out: Path) -> None:
    """Row-normalized confusion heatmap: target label vs predicted top-1 track."""
    targets = sorted(per_row["target_label"].unique().tolist())
    preds = sorted(per_row["predicted_top1_track"].unique().tolist())
    matrix = pd.crosstab(per_row["target_label"], per_row["predicted_top1_track"]).reindex(
        index=targets, columns=preds, fill_value=0
    )
    row_sums = matrix.sum(axis=1).replace(0, 1)
    normalized = matrix.div(row_sums, axis=0)

    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(preds) + 2), max(4, 0.4 * len(targets) + 2)))
    im = ax.imshow(normalized.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(preds)))
    ax.set_xticklabels(preds, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(targets)))
    ax.set_yticklabels(targets)
    ax.set_xlabel("Predicted top-1 track")
    ax.set_ylabel("Target cell type")
    ax.set_title("Confusion (row-normalized): target label → predicted track")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="row fraction")
    for i in range(len(targets)):
        for j in range(len(preds)):
            value = normalized.values[i, j]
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
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_gap_vs_correctness(per_row: pd.DataFrame, out: Path) -> None:
    """Boxplot of confidence gap split by hit / miss."""
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [
        per_row.loc[per_row["hit"], "top1_top2_gap"].values,
        per_row.loc[~per_row["hit"], "top1_top2_gap"].values,
    ]
    ax.boxplot(
        data, tick_labels=[f"hit (n={len(data[0])})", f"miss (n={len(data[1])})"], showfliers=False
    )
    ax.set_ylabel("Top1 - Top2 score gap")
    ax.set_title("Prediction confidence vs correctness")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_validated_enhancer_results(per_row: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate the standard set of validated-enhancer plots from a per-row table.

    Args:
        per_row: DataFrame produced by ``run_validated_enhancer_eval`` (per-row results).
            Must contain columns ``target_label``, ``predicted_top1_track``, ``target_tracks``,
            ``top1_top2_gap``, ``target_rank_normalized``.
        output_dir: Directory where PNGs are written; created if missing.

    Returns:
        Paths of the written PNGs (in deterministic order).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if per_row.empty:
        logger.warning("Skipping validated-enhancer plots: per-row table is empty")
        return []

    df = _annotate_hits(per_row)
    paths = {
        "per_celltype_top1_accuracy.png": plot_top1_accuracy,
        "per_celltype_gap.png": plot_gap,
        "per_celltype_normalized_rank.png": plot_normalized_rank,
        "confusion_target_vs_predicted.png": plot_confusion,
        "gap_vs_correctness.png": plot_gap_vs_correctness,
    }
    written: list[Path] = []
    for name, fn in paths.items():
        out_path = output_dir / name
        fn(df, out_path)
        written.append(out_path)
    logger.info("Wrote %d validated-enhancer plots to %s", len(written), output_dir)
    return written
