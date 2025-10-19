"""
Metrics tracking for training.
"""

import time

import numpy as np
import torch


def pearson_correlation(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None) -> float:
    """
    Compute Pearson correlation coefficient between predictions and targets.

    Args:
        pred: Predictions tensor
        target: Target tensor
        mask: Optional mask (1=valid, 0=invalid)

    Returns:
        Pearson correlation coefficient as float
    """
    # Flatten tensors
    pred_flat = pred.flatten()
    target_flat = target.flatten()

    if mask is not None:
        mask_flat = mask.flatten().bool()
        pred_flat = pred_flat[mask_flat]
        target_flat = target_flat[mask_flat]

    # Need at least 2 samples for correlation
    if len(pred_flat) < 2:
        return 0.0

    # Convert to numpy for correlation calculation
    pred_np = pred_flat.detach().cpu().numpy()
    target_np = target_flat.detach().cpu().numpy()

    # Handle edge cases
    if np.std(pred_np) == 0 or np.std(target_np) == 0:
        return 0.0

    try:
        corr = np.corrcoef(pred_np, target_np)[0, 1]
        return float(corr) if not np.isnan(corr) else 0.0
    except Exception:
        return 0.0


class MetricsAccumulator:
    """Accumulates training metrics across batches."""

    def __init__(self, keys: list[str]):
        """
        Args:
            keys: List of metric keys to track (e.g., species names or ['total'])
        """

        self.keys = keys
        self.losses = {k: 0.0 for k in keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.counts = {k: 0 for k in keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.

        # Additional metrics
        self.correlations = {k: [] for k in keys}  # Store correlations per batch
        self.pred_stats = {k: {"min": [], "max": [], "mean": [], "std": []} for k in keys}
        self.target_stats = {k: {"min": [], "max": [], "mean": [], "std": []} for k in keys}

        self.start_time = time.time()

    def update(
        self,
        key: str,
        loss: float,
        batch_size: int,
        pred: torch.Tensor = None,
        target: torch.Tensor = None,
        mask: torch.Tensor = None,
    ):
        """Update metrics for a given key."""
        if key not in self.losses:
            raise ValueError(f"Key {key} not in tracked keys: {self.keys}")
        self.losses[key] += loss * batch_size
        self.counts[key] += batch_size

        # Compute additional metrics if pred and target are provided
        if pred is not None and target is not None:
            self._update_additional_metrics(key, pred, target, mask)

    def _update_additional_metrics(self, key: str, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None):
        """Update correlation and distribution statistics."""
        # Compute Pearson correlation
        corr = pearson_correlation(pred, target, mask)
        self.correlations[key].append(corr)

        # Compute distribution statistics
        if mask is not None:
            pred_masked = pred[mask.bool()]
            target_masked = target[mask.bool()]
        else:
            pred_masked = pred.flatten()
            target_masked = target.flatten()

        if len(pred_masked) > 0:
            # Prediction stats
            self.pred_stats[key]["min"].append(float(pred_masked.min()))
            self.pred_stats[key]["max"].append(float(pred_masked.max()))
            self.pred_stats[key]["mean"].append(float(pred_masked.mean()))
            self.pred_stats[key]["std"].append(float(pred_masked.std()))

            # Target stats
            self.target_stats[key]["min"].append(float(target_masked.min()))
            self.target_stats[key]["max"].append(float(target_masked.max()))
            self.target_stats[key]["mean"].append(float(target_masked.mean()))
            self.target_stats[key]["std"].append(float(target_masked.std()))

    def _update_additional_metrics(self, key: str, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None):
        """Update correlation and distribution statistics."""
        # Compute Pearson correlation
        corr = pearson_correlation(pred, target, mask)
        self.correlations[key].append(corr)

        # Compute distribution statistics
        if mask is not None:
            pred_masked = pred[mask.bool()]
            target_masked = target[mask.bool()]
        else:
            pred_masked = pred.flatten()
            target_masked = target.flatten()

        if len(pred_masked) > 0:
            # Prediction stats
            self.pred_stats[key]["min"].append(float(pred_masked.min()))
            self.pred_stats[key]["max"].append(float(pred_masked.max()))
            self.pred_stats[key]["mean"].append(float(pred_masked.mean()))
            self.pred_stats[key]["std"].append(float(pred_masked.std()))

            # Target stats
            self.target_stats[key]["min"].append(float(target_masked.min()))
            self.target_stats[key]["max"].append(float(target_masked.max()))
            self.target_stats[key]["mean"].append(float(target_masked.mean()))
            self.target_stats[key]["std"].append(float(target_masked.std()))

    def get_average(self, key: str | None = None) -> dict[str, float] | float:
        """
        Get average loss(es).

        Args:
            key: If provided, return average for this key only.
                 Otherwise return dict of all averages.
        """
        if key is not None:
            return self.losses[key] / self.counts[key] if self.counts[key] > 0 else 0.0

        return {k: self.losses[k] / self.counts[k] for k in self.keys if self.counts[k] > 0}

    def get_correlation(self, key: str | None = None) -> dict[str, float] | float:
        """Get average correlation coefficient(s)."""
        if key is not None:
            corrs = self.correlations[key]
            return np.mean(corrs) if corrs else 0.0

        return {k: np.mean(v) if v else 0.0 for k, v in self.correlations.items()}

    def get_distribution_stats(self) -> dict:
        """Get distribution statistics summary."""
        stats = {}
        for key in self.keys:
            if self.pred_stats[key]["mean"]:  # Check if we have any data
                stats[key] = {
                    "pred": {
                        "min": np.mean(self.pred_stats[key]["min"]),
                        "max": np.mean(self.pred_stats[key]["max"]),
                        "mean": np.mean(self.pred_stats[key]["mean"]),
                        "std": np.mean(self.pred_stats[key]["std"]),
                    },
                    "target": {
                        "min": np.mean(self.target_stats[key]["min"]),
                        "max": np.mean(self.target_stats[key]["max"]),
                        "mean": np.mean(self.target_stats[key]["mean"]),
                        "std": np.mean(self.target_stats[key]["std"]),
                    },
                }
        return stats

    def get_total_samples(self) -> int:
        """Get total number of samples processed."""
        return sum(self.counts.values())

    def get_throughput(self) -> float:
        """Get samples per second."""
        elapsed = time.time() - self.start_time
        total_samples = self.get_total_samples()
        return total_samples / elapsed if elapsed > 0 else 0.0

    def reset(self):
        """Reset all metrics."""
        self.losses = {k: 0.0 for k in self.keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.
        self.counts = {k: 0 for k in self.keys}  # noqa: C420  bc dict.fromkeys() creates a dictionary where all keys point to the same object in memory.

        # Reset additional metrics
        self.correlations = {k: [] for k in self.keys}
        self.pred_stats = {k: {"min": [], "max": [], "mean": [], "std": []} for k in self.keys}
        self.target_stats = {k: {"min": [], "max": [], "mean": [], "std": []} for k in self.keys}

        self.start_time = time.time()
