"""
Metrics tracking for training.
"""

import time
from typing import Literal

import numpy as np
import torch


def pearson_correlation_per_sample_per_celltype(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation for each (sample, cell_type) pair using vectorized operations.

    Args:
        pred: Predictions tensor [B, L, C]
        target: Target tensor [B, L, C]
        mask: Optional mask [B, L, C]

    Returns:
        correlations: [B, C] correlation for each (sample, celltype) pair
    """
    # Handle masked case
    if mask is not None:
        mask_bool = mask.bool()
        pred_masked = pred * mask
        target_masked = target * mask
        n_valid = mask_bool.sum(dim=1).clamp(min=1)  # [B, C]

        # Compute means
        pred_mean = pred_masked.sum(dim=1) / n_valid  # [B, C]
        target_mean = target_masked.sum(dim=1) / n_valid  # [B, C]

        # Center the data
        pred_centered = (pred - pred_mean.unsqueeze(1)) * mask  # [B, L, C]
        target_centered = (target - target_mean.unsqueeze(1)) * mask  # [B, L, C]

    # Handle unmasked case (faster path)
    else:
        pred_mean = pred.mean(dim=1, keepdim=True)  # [B, 1, C]
        target_mean = target.mean(dim=1, keepdim=True)  # [B, 1, C]

        pred_centered = pred - pred_mean  # [B, L, C]
        target_centered = target - target_mean  # [B, L, C]

    # Compute correlation components
    covariance = (pred_centered * target_centered).sum(dim=1)  # [B, C]
    pred_std = (pred_centered**2).sum(dim=1).sqrt()  # [B, C]
    target_std = (target_centered**2).sum(dim=1).sqrt()  # [B, C]

    # Compute correlation with safe division
    denominator = pred_std * target_std
    correlations = torch.where(denominator > 1e-8, covariance / denominator, torch.zeros_like(covariance))

    # Handle NaN values
    return torch.nan_to_num(correlations, nan=0.0)  # [B, C]


def compute_loss_per_celltype(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor = None,
    loss_type: Literal["mse", "poisson"] = "poisson",
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Compute loss for each cell type, averaged over batch and sequence.

    Args:
        pred: [B, L, C]
        target: [B, L, C]
        mask: [B, L, C]
        loss_type: 'mse' or 'poisson'
        epsilon: Small constant for numerical stability

    Returns:
        losses: [C] loss for each celltype
    """
    if loss_type == "mse":
        pointwise_loss = (pred - target) ** 2
    elif loss_type == "poisson":
        pointwise_loss = pred - target * torch.log(pred + epsilon)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    # Average over batch and sequence dimensions, keep celltype
    if mask is not None:
        loss_sum = (pointwise_loss * mask).sum(dim=(0, 1))  # [C]
        valid_count = mask.sum(dim=(0, 1)).clamp(min=1)  # [C]
        return loss_sum / valid_count
    else:
        return pointwise_loss.mean(dim=(0, 1))  # [C]


class MetricsAccumulator:
    """
    Accumulates training metrics across batches.

    Philosophy: Track statistics for logging/monitoring. Training loss is computed
    separately for backpropagation, then passed here as a scalar for tracking.
    """

    def __init__(self, keys: list[str]):
        """
        Args:
            keys: List of metric keys to track (e.g., species names or ['total'])
        """
        self.keys = keys

        # Aggregated metrics
        self.batch_count = dict.fromkeys(keys, 0)
        self.sample_count = dict.fromkeys(keys, 0)

        # Loss tracking (scalar)
        self.loss_sum = dict.fromkeys(keys, 0.0)

        # Per-celltype tracking (initialized on first update)
        self.celltype_corr_sum = {}
        self.celltype_loss_sum = {}

        # Distribution statistics
        self.pred_min = {k: float("inf") for k in keys}
        self.pred_max = {k: float("-inf") for k in keys}
        self.target_min = {k: float("inf") for k in keys}
        self.target_max = {k: float("-inf") for k in keys}

        self.start_time = time.time()

    def update(
        self,
        key: str,
        loss: float,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor = None,
        track_celltype_loss: bool = True,
        loss_type: Literal["mse", "poisson"] = "poisson",
    ):
        """
        Update metrics.

        Args:
            key: Metric key (e.g., species name)
            loss: Scalar loss value (already computed for training)
            pred: [B, L, C] predictions
            target: [B, L, C] targets
            mask: [B, L, C] optional mask
            track_celltype_loss: Whether to compute per-celltype loss for analysis
            loss_type: Loss type to use for per-celltype tracking
        """
        if key not in self.keys:
            raise ValueError(f"Key {key} not in tracked keys: {self.keys}")

        B, L, C = pred.shape

        # Initialize per-celltype tracking on first update
        if key not in self.celltype_corr_sum:
            self.celltype_corr_sum[key] = np.zeros(C)
            self.celltype_loss_sum[key] = np.zeros(C)

        # Accumulate training loss
        self.loss_sum[key] += loss * B
        self.batch_count[key] += 1
        self.sample_count[key] += B

        with torch.no_grad():
            # correlation, compute per-sample then averaged over batch
            corrs_bc = pearson_correlation_per_sample_per_celltype(pred, target, mask)  # [B, C]
            corr_per_celltype = corrs_bc.mean(dim=0)  # [C]
            self.celltype_corr_sum[key] += corr_per_celltype.detach().cpu().numpy()

            # per-celltype loss, this can be expensive
            if track_celltype_loss:
                loss_per_celltype = compute_loss_per_celltype(pred, target, mask, loss_type)  # [C]
                self.celltype_loss_sum[key] += loss_per_celltype.detach().cpu().numpy()

            # Update distribution stats
            self._update_distribution_stats(key, pred, target, mask)

    def _update_distribution_stats(self, key: str, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None):
        """Update min/max statistics for monitoring."""
        if mask is not None:
            pred_masked = pred[mask.bool()]
            target_masked = target[mask.bool()]
        else:
            pred_masked = pred.flatten()
            target_masked = target.flatten()

        if len(pred_masked) > 0:
            self.pred_min[key] = min(self.pred_min[key], float(pred_masked.min()))
            self.pred_max[key] = max(self.pred_max[key], float(pred_masked.max()))

        if len(target_masked) > 0:
            self.target_min[key] = min(self.target_min[key], float(target_masked.min()))
            self.target_max[key] = max(self.target_max[key], float(target_masked.max()))

    def get_metrics(self, key: str = None, aggregation: Literal["celltype", "overall"] = "overall") -> dict:
        """
        Get metrics with flexible aggregation.

        Args:
            key: If provided, return metrics for this key only. Otherwise all keys.
            aggregation: 'celltype' returns per-celltype arrays, 'overall' returns scalars

        Returns:
            Dictionary with 'loss', 'correlation', and optionally 'loss_per_celltype' keys
        """
        if key is not None:
            return self._get_metrics_for_key(key, aggregation)

        # Return for all keys
        result = {}
        for k in self.keys:
            if self.batch_count[k] > 0:
                result[k] = self._get_metrics_for_key(k, aggregation)
        return result

    def _get_metrics_for_key(self, key: str, aggregation: str) -> dict:
        """Get metrics for a single key."""
        if self.batch_count[key] == 0:
            return {"loss": 0.0, "correlation": 0.0}

        # Average loss over samples
        avg_loss = self.loss_sum[key] / self.sample_count[key]

        # Check if we have celltype data
        if key in self.celltype_corr_sum:
            # Average correlation over batches
            avg_corr_per_celltype = self.celltype_corr_sum[key] / self.batch_count[key]

            if aggregation == "celltype":
                result = {
                    "loss": avg_loss,
                    "correlation": avg_corr_per_celltype,  # [C] array
                }
                # Add per-celltype loss if tracked
                if np.any(self.celltype_loss_sum[key] != 0):
                    avg_loss_per_celltype = self.celltype_loss_sum[key] / self.batch_count[key]
                    result["loss_per_celltype"] = avg_loss_per_celltype  # [C] array
                return result

            elif aggregation == "overall":
                result = {
                    "loss": avg_loss,
                    "correlation": float(avg_corr_per_celltype.mean()),
                }
                # Add mean per-celltype loss if tracked
                if np.any(self.celltype_loss_sum[key] != 0):
                    avg_loss_per_celltype = self.celltype_loss_sum[key] / self.batch_count[key]
                    result["loss_per_celltype_mean"] = float(avg_loss_per_celltype.mean())
                return result
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")
        else:
            # No data yet
            return {"loss": avg_loss, "correlation": 0.0}

    def get_distribution_stats(self, key: str = None) -> dict:
        """Get distribution statistics (min/max)."""
        if key is not None:
            return {
                "pred": {"min": self.pred_min[key], "max": self.pred_max[key]},
                "target": {"min": self.target_min[key], "max": self.target_max[key]},
            }

        result = {}
        for k in self.keys:
            if self.batch_count[k] > 0:
                result[k] = {
                    "pred": {"min": self.pred_min[k], "max": self.pred_max[k]},
                    "target": {"min": self.target_min[k], "max": self.target_max[k]},
                }
        return result

    def get_total_samples(self) -> int:
        """Get total number of samples processed."""
        return sum(self.sample_count.values())

    def get_throughput(self) -> float:
        """Get samples per second."""
        elapsed = time.time() - self.start_time
        total_samples = self.get_total_samples()
        return total_samples / elapsed if elapsed > 0 else 0.0

    def reset(self):
        """Reset all metrics."""
        self.batch_count = dict.fromkeys(self.keys, 0)
        self.sample_count = dict.fromkeys(self.keys, 0)
        self.loss_sum = dict.fromkeys(self.keys, 0.0)

        self.celltype_corr_sum = {}
        self.celltype_loss_sum = {}

        self.pred_min = {k: float("inf") for k in self.keys}
        self.pred_max = {k: float("-inf") for k in self.keys}
        self.target_min = {k: float("inf") for k in self.keys}
        self.target_max = {k: float("-inf") for k in self.keys}

        self.start_time = time.time()
