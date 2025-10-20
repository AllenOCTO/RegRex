"""
Metrics tracking for training.
"""

import time

import numpy as np
import torch


def pearson_correlation(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None) -> float:
    """
    Compute Pearson correlation coefficient between predictions and targets.
    Uses PyTorch operations to avoid GPU-CPU transfers.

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

    # Compute correlation using PyTorch (stays on GPU)
    pred_mean = pred_flat.mean()
    target_mean = target_flat.mean()

    pred_centered = pred_flat - pred_mean
    target_centered = target_flat - target_mean

    numerator = (pred_centered * target_centered).sum()
    pred_std = pred_centered.pow(2).sum().sqrt()
    target_std = target_centered.pow(2).sum().sqrt()

    # Handle edge cases
    if pred_std == 0 or target_std == 0:
        return 0.0

    corr = numerator / (pred_std * target_std)

    # Convert to float and handle NaN
    try:
        corr_float = float(corr.item())
        return corr_float if not np.isnan(corr_float) else 0.0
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

        # Efficient correlation tracking (running average)
        self.correlation_sum = {k: 0.0 for k in keys}  # noqa: C420
        self.correlation_count = {k: 0 for k in keys}  # noqa: C420

        # Only track prediction stats (targets don't change)
        self.pred_min = {k: float("inf") for k in keys}
        self.pred_max = {k: float("-inf") for k in keys}
        self.pred_sum = {k: 0.0 for k in keys}  # noqa: C420
        self.pred_sum_sq = {k: 0.0 for k in keys}  # noqa: C420
        self.pred_n_samples = {k: 0 for k in keys}  # noqa: C420

        # Target stats (computed once per epoch)
        self.target_stats_computed = {k: False for k in keys}  # noqa: C420
        self.target_stats = {k: {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0} for k in keys}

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
        """Update correlation and distribution statistics efficiently."""
        # Apply mask if provided
        if mask is not None:
            pred_masked = pred[mask.bool()]
            target_masked = target[mask.bool()]
        else:
            pred_masked = pred.flatten()
            target_masked = target.flatten()

        if len(pred_masked) == 0:
            return

        # Compute Pearson correlation (only if we have enough samples)
        if len(pred_masked) >= 2:
            corr = pearson_correlation(pred_masked.view(-1), target_masked.view(-1))
            if not np.isnan(corr):
                self.correlation_sum[key] += corr
                self.correlation_count[key] += 1

        # Update prediction statistics efficiently
        pred_flat = pred_masked.flatten()
        n_samples = len(pred_flat)

        self.pred_min[key] = min(self.pred_min[key], float(pred_flat.min()))
        self.pred_max[key] = max(self.pred_max[key], float(pred_flat.max()))
        self.pred_sum[key] += float(pred_flat.sum())
        self.pred_sum_sq[key] += float((pred_flat**2).sum())
        self.pred_n_samples[key] += n_samples

        # Compute target stats only once per key
        if not self.target_stats_computed[key]:
            target_flat = target_masked.flatten()
            self.target_stats[key] = {
                "min": float(target_flat.min()),
                "max": float(target_flat.max()),
                "mean": float(target_flat.mean()),
                "std": float(target_flat.std()) if len(target_flat) > 1 else 0.0,
            }
            self.target_stats_computed[key] = True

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
            if self.correlation_count[key] > 0:
                return self.correlation_sum[key] / self.correlation_count[key]
            return 0.0

        return {
            k: (self.correlation_sum[k] / self.correlation_count[k] if self.correlation_count[k] > 0 else 0.0)
            for k in self.keys
        }

    def get_distribution_stats(self) -> dict:
        """Get distribution statistics summary."""
        stats = {}
        for key in self.keys:
            if self.pred_n_samples[key] > 0:  # Check if we have any data
                # Compute prediction stats from running sums
                pred_mean = self.pred_sum[key] / self.pred_n_samples[key]
                pred_var = (self.pred_sum_sq[key] / self.pred_n_samples[key]) - (pred_mean**2)
                pred_std = np.sqrt(max(0, pred_var))  # Ensure non-negative

                stats[key] = {
                    "pred": {
                        "min": self.pred_min[key],
                        "max": self.pred_max[key],
                        "mean": pred_mean,
                        "std": pred_std,
                    },
                    "target": self.target_stats[key],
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
        self.correlation_sum = {k: 0.0 for k in self.keys}  # noqa: C420
        self.correlation_count = {k: 0 for k in self.keys}  # noqa: C420

        self.pred_min = {k: float("inf") for k in self.keys}  # noqa: C420
        self.pred_max = {k: float("-inf") for k in self.keys}  # noqa: C420
        self.pred_sum = {k: 0.0 for k in self.keys}  # noqa: C420
        self.pred_sum_sq = {k: 0.0 for k in self.keys}  # noqa: C420
        self.pred_n_samples = {k: 0 for k in self.keys}  # noqa: C420

        self.target_stats_computed = {k: False for k in self.keys}  # noqa: C420
        self.target_stats = {k: {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0} for k in self.keys}  # noqa: C420

        self.start_time = time.time()
