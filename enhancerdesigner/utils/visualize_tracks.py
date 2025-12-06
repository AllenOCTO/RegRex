"""Visualization utilities for genomic track predictions."""

import matplotlib.pyplot as plt
import numpy as np


def create_track_plot(
    output: np.ndarray, target: np.ndarray, celltype_names: list, sample_idx: int = 0, title_prefix: str = ""
) -> plt.Figure:
    """
    Create a track visualization plot comparing predictions to targets.

    Args:
        output: Model predictions, shape (n_bins, n_celltypes) - numpy array
        target: Ground truth targets, shape (n_bins, n_celltypes) - numpy array
        celltype_names: List of cell type names
        sample_idx: Sample index for the title
        title_prefix: Optional prefix for the title (e.g., species name, epoch)

    Returns:
        matplotlib figure
    """
    n_bins = output.shape[0]
    n_celltypes = len(celltype_names)

    # Create figure with subplots for each celltype
    fig, axes = plt.subplots(n_celltypes, 2, figsize=(20, n_celltypes * 2), sharex=True, sharey="row")

    if n_celltypes == 1:
        axes = axes.reshape(1, -1)

    # Create title
    title = f"Sample {sample_idx}"
    if title_prefix:
        title = f"{title_prefix} - {title}"
    fig.suptitle(title, fontsize=14, y=0.995)

    # Plot each celltype
    for idx, celltype in enumerate(celltype_names):
        # Target
        ax_target = axes[idx, 0]
        target_data = target[:, idx]
        x = np.arange(len(target_data))

        ax_target.fill_between(x, 0, target_data, color="royalblue", linewidth=0, alpha=0.8)
        ax_target.set_ylabel(f"{celltype}\n(Target)", fontsize=9, rotation=0, ha="right", va="center")
        ax_target.set_xlim(0, n_bins)
        ax_target.set_ylim(0, max(np.max(target_data), np.max(output[:, idx])) * 1.1)
        style_axis(ax_target)

        # Prediction
        ax_pred = axes[idx, 1]
        pred_data = output[:, idx]

        ax_pred.fill_between(x, 0, pred_data, color="darkorange", linewidth=0, alpha=0.8)
        ax_pred.set_ylabel("Prediction", fontsize=9, rotation=0, ha="right", va="center")
        ax_pred.set_xlim(0, n_bins)
        style_axis(ax_pred)

    # X-axis labels only on bottom
    axes[-1, 0].set_xlabel("Bin position", fontsize=10)
    axes[-1, 1].set_xlabel("Bin position", fontsize=10)
    axes[-1, 0].spines["bottom"].set_visible(True)
    axes[-1, 1].spines["bottom"].set_visible(True)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.15, top=0.97)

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
