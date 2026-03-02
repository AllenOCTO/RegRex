"""
Metrics tracking for training.
"""

import torch


def pearson_correlation_across_batch(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation across samples (batch dimension) for each celltype.
    
    Use this for scalar outputs (L=1) where correlation per-sample is undefined.
    Computes correlation between predicted and actual values across all samples
    in the batch for each celltype separately.

    Args:
        pred: Predictions tensor [B, L, C]
        target: Target tensor [B, L, C]
        mask: Optional mask [B, L, C]

    Returns:
        correlations: [C] correlation for each celltype across the batch
    """
    # Flatten batch and length dimensions: [B*L, C]
    pred_flat = pred.reshape(-1, pred.shape[-1])  # [B*L, C]
    target_flat = target.reshape(-1, target.shape[-1])  # [B*L, C]
    
    if mask is not None:
        mask_flat = mask.reshape(-1, mask.shape[-1]).bool()  # [B*L, C]
    else:
        mask_flat = None
    
    # Compute correlation for each celltype across all samples
    correlations = []
    for c in range(pred_flat.shape[-1]):
        pred_c = pred_flat[:, c]
        target_c = target_flat[:, c]
        
        if mask_flat is not None:
            mask_c = mask_flat[:, c]
            pred_c = pred_c[mask_c]
            target_c = target_c[mask_c]
        
        # Need at least 2 samples for correlation
        if len(pred_c) < 2:
            correlations.append(torch.tensor(0.0, device=pred.device))
            continue
        
        # Compute Pearson correlation
        pred_mean = pred_c.mean()
        target_mean = target_c.mean()
        
        pred_centered = pred_c - pred_mean
        target_centered = target_c - target_mean
        
        covariance = (pred_centered * target_centered).sum()
        pred_std = (pred_centered**2).sum().sqrt()
        target_std = (target_centered**2).sum().sqrt()
        
        denominator = pred_std * target_std
        if denominator > 1e-8:
            corr = covariance / denominator
        else:
            corr = torch.tensor(0.0, device=pred.device)
        
        correlations.append(corr)
    
    correlations_tensor = torch.stack(correlations)
    return torch.nan_to_num(correlations_tensor, nan=0.0)  # [C]


def pearson_correlation_per_sample_per_celltype(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation for each (sample, cell_type) pair using vectorized operations.
    
    Use this for multi-bin outputs where you want correlation across bins for each sample.
    For scalar outputs (L=1), use pearson_correlation_across_batch instead.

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
