"""Visualization utilities for genomic track predictions."""

import os

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def create_track_plot(
    output: np.ndarray,
    target: np.ndarray,
    celltype_names: list,
    sample_idx: int = 0,
    title_prefix: str = "",
    mask: np.ndarray | None = None,
) -> plt.Figure:
    """
    Create a track visualization plot comparing predictions to targets.

    Args:
        output: Model predictions, shape (n_bins, n_celltypes) - numpy array
        target: Ground truth targets, shape (n_bins, n_celltypes) - numpy array
        celltype_names: List of cell type names
        sample_idx: Sample index for the title
        title_prefix: Optional prefix for the title (e.g., species name, epoch)
        mask: Optional boolean supervision mask, shape (n_bins, n_celltypes). Excluded
            bins are left blank in both rows and ignored by the axis limits, so an
            invalid stored value (NaN, Inf) there cannot distort or break the plot.

    Returns:
        matplotlib figure
    """
    n_bins = output.shape[0]
    n_celltypes = len(celltype_names)
    if mask is not None:
        if mask.shape != target.shape:
            logger.error("mask shape %s does not match target shape %s", mask.shape, target.shape)
            raise ValueError(f"mask shape {mask.shape} does not match target shape {target.shape}")
        target = np.where(mask, target, np.nan)
        output = np.where(mask, output, np.nan)

    if n_celltypes == 0:
        logger.error("celltype_names is empty; cannot create track plot with zero cell types")
        raise ValueError("celltype_names must not be empty")

    # Grid layout: adaptive columns based on number of cell types (max 8 per row)
    max_cols = 8
    n_cols = min(n_celltypes, max_cols)
    n_groups = int(np.ceil(n_celltypes / n_cols))
    n_rows = n_groups * 2  # Each group needs 2 rows (target + prediction)

    # Create figure with subplots - adaptive width based on actual columns needed
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 2 * n_rows), sharex=True)

    # Ensure axes is always 2D (matplotlib returns 1D array when n_cols or n_rows is 1)
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    # Create title
    title = f"Sample {sample_idx}"
    if title_prefix:
        title = f"{title_prefix} - {title}"
    fig.suptitle(title, fontsize=14, y=0.99)

    # Plot each celltype
    for idx, celltype in enumerate(celltype_names):
        group = idx // n_cols
        col = idx % n_cols
        row_target = group * 2
        row_pred = group * 2 + 1

        # Format celltype name: replace underscores with spaces
        celltype_display = celltype.replace("_", " ")

        # Target
        ax_target = axes[row_target, col]
        target_data = target[:, idx]
        pred_data = output[:, idx]
        x = np.arange(len(target_data))

        # Shared y-axis range so target and prediction rows are directly comparable;
        # excluded (NaN) bins do not take part.
        shown = np.concatenate([target_data, pred_data])
        shown = shown[np.isfinite(shown)]
        y_max = max(1e-6, float(shown.max()) * 1.1) if shown.size else 1e-6
        ax_target.fill_between(x, 0, target_data, color="royalblue", linewidth=0, alpha=0.8)
        ax_target.set_title(f"{celltype_display} (Target)", fontsize=10, pad=5)
        ax_target.set_xlim(0, n_bins)
        ax_target.set_ylim(0, y_max)
        style_axis(ax_target)

        # Prediction
        ax_pred = axes[row_pred, col]

        ax_pred.fill_between(x, 0, pred_data, color="darkorange", linewidth=0, alpha=0.8)
        ax_pred.set_title("Prediction", fontsize=10, pad=5)
        ax_pred.set_xlim(0, n_bins)
        ax_pred.set_ylim(0, y_max)
        style_axis(ax_pred)

    # Hide unused subplots if n_celltypes is not a multiple of n_cols
    for idx in range(n_celltypes, n_groups * n_cols):
        group = idx // n_cols
        col = idx % n_cols
        row_target = group * 2
        row_pred = group * 2 + 1
        axes[row_target, col].axis("off")
        axes[row_pred, col].axis("off")

    # X-axis labels only on bottom row
    for col in range(n_cols):
        if n_celltypes > (n_groups - 1) * n_cols + col:  # Check if column is used
            axes[-1, col].set_xlabel("Bin position", fontsize=10)
            axes[-1, col].spines["bottom"].set_visible(True)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3, wspace=0.3, top=0.92, bottom=0.02)

    return fig


def style_axis(ax) -> None:
    """Apply consistent styling to axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", length=0)
