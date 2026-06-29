"""Utilities for discovering and loading metrics from W&B run directories."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_metrics_from_wandb(
    checkpoint_path: str | Path,
    *,
    wandb_run_dir: str | Path | None = None,
) -> dict[str, float] | None:
    """Load metrics from a W&B summary file associated with a checkpoint.

    Auto-discovers the W&B run directory relative to the checkpoint path
    if ``wandb_run_dir`` is not provided. Expects the standard Hydra/Lightning
    output layout::

        experiment_dir/
            checkpoints/last.ckpt
            wandb/latest-run/files/wandb-summary.json

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the Lightning ``.ckpt`` file.
    wandb_run_dir : str or Path or None
        Explicit path to the W&B run directory. If None, auto-discovers
        relative to the checkpoint.

    Returns
    -------
    dict of str to float or None
        Numeric metrics from the W&B summary, or None if not found.
    """
    summary_path = _find_wandb_summary(checkpoint_path, wandb_run_dir)
    if summary_path is None:
        return None

    logger.info(f"Loading metrics from: {summary_path}")
    with open(summary_path) as f:
        raw: dict[str, Any] = json.load(f)

    # Filter to numeric values only (skip images, _wandb metadata, etc.)
    metrics = {}
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if isinstance(value, (int, float)):
            metrics[key] = value

    if not metrics:
        return None

    return metrics


def _find_wandb_summary(
    checkpoint_path: str | Path,
    wandb_run_dir: str | Path | None = None,
) -> Path | None:
    """Locate the wandb-summary.json file.

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the checkpoint file.
    wandb_run_dir : str or Path or None
        Explicit W&B run directory, or None for auto-discovery.

    Returns
    -------
    Path or None
        Path to wandb-summary.json, or None if not found.
    """
    if wandb_run_dir is not None:
        summary = Path(wandb_run_dir) / "files" / "wandb-summary.json"
        if summary.exists():
            return summary
        logger.warning(f"wandb-summary.json not found at: {summary}")
        return None

    # Auto-discover: checkpoint is at .../checkpoints/X.ckpt
    # wandb dir is at .../wandb/latest-run/files/wandb-summary.json
    checkpoint_path = Path(checkpoint_path)
    experiment_dir = checkpoint_path.parent.parent
    wandb_dir = experiment_dir / "wandb"

    if not wandb_dir.exists():
        logger.debug(f"No wandb directory found at: {wandb_dir}")
        return None

    # Try latest-run symlink first
    latest_run = wandb_dir / "latest-run"
    if latest_run.exists():
        summary = latest_run / "files" / "wandb-summary.json"
        if summary.exists():
            return summary

    # Fallback: find any run-* directory
    run_dirs = sorted(wandb_dir.glob("run-*"))
    if run_dirs:
        summary = run_dirs[-1] / "files" / "wandb-summary.json"
        if summary.exists():
            return summary

    logger.debug(f"wandb-summary.json not found in: {wandb_dir}")
    return None


def classify_metrics(
    metrics: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Split metrics into aggregate and per-track groups.

    Per-track metrics are identified by having 3+ path segments where the
    middle segment indicates a metric type (e.g., ``train/corr/track_name``
    or ``train__corr__track_name``).

    Parameters
    ----------
    metrics : dict of str to float
        All numeric metrics.

    Returns
    -------
    tuple of (dict, dict)
        ``(aggregate_metrics, per_track_metrics)``
    """
    aggregate = {}
    per_track = {}

    for key, value in metrics.items():
        parts = _split_metric_key(key)
        if len(parts) >= 3:
            per_track[key] = value
        else:
            aggregate[key] = value

    return aggregate, per_track


def _split_metric_key(key: str) -> list[str]:
    """Split a metric key by separator (``/`` or ``__``).

    Parameters
    ----------
    key : str
        Metric key string.

    Returns
    -------
    list of str
        Key segments.
    """
    if "__" in key:
        return key.split("__")
    return key.split("/")
