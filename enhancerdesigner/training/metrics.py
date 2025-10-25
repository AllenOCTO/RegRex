"""
Metrics tracking for training.
"""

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
