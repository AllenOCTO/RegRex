"""
Loss functions for multi-species Enformer training.

Includes conservation-weighted losses for leveraging cross-species alignments.
"""

from typing import Literal

import torch
import torch.nn as nn

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ==============================================================================
# Conservation Weighting Utilities
# ==============================================================================
def compute_conservation_weight(
    similarity_scores: torch.Tensor,
    mode: Literal["adaptive", "threshold", "linear", "none"] = "adaptive",
    threshold: float = 60.0,
    temperature: float = 10.0,
) -> torch.Tensor:
    """
    Convert cross-species similarity scores to sample weights.

    Args:
        similarity_scores: (B, S) tensor of alignment percentages (0-100)
                          where S is number of other species
        mode: Weighting strategy
            - "adaptive": Sigmoid-based smooth weighting (recommended)
            - "threshold": Binary above/below threshold
            - "linear": Direct proportional to similarity
            - "none": All weights = 1.0 (no weighting)
        threshold: Threshold for "adaptive" and "threshold" modes (default: 60%)
        temperature: Temperature for sigmoid in "adaptive" mode (default: 10.0)
                    Higher = sharper transition at threshold

    Returns:
        weights: (B,) tensor of sample weights in range [0.1, 1.0]

    Example:
        >>> sim = torch.tensor([[70, 80], [30, 40], [90, 95]])  # 3 samples, 2 other species
        >>> weights = compute_conservation_weight(sim, mode="adaptive")
        >>> # High conservation (>60%) → weight ≈ 1.0
        >>> # Low conservation (<60%) → weight ≈ 0.1
    """
    # Average similarity across other species
    mean_sim = similarity_scores.mean(dim=1)  # (B,)

    if mode == "none":
        # No weighting - all samples equal
        return torch.ones_like(mean_sim)

    elif mode == "adaptive":
        # Sigmoid-based smooth weighting centered at threshold
        # sigmoid((x - threshold) / temperature)
        # High similarity → 1.0, Low similarity → 0.0
        weights = torch.sigmoid((mean_sim - threshold) / temperature)
        # Scale to [0.1, 1.0] so low-similarity samples still contribute
        weights = 0.1 + 0.9 * weights

    elif mode == "threshold":
        # Binary weighting: above threshold = 1.0, below = 0.1
        weights = (mean_sim > threshold).float()
        weights = 0.1 + 0.9 * weights

    elif mode == "linear":
        # Direct proportional: similarity% / 100
        weights = mean_sim / 100.0
        # Clamp to [0.1, 1.0]
        weights = weights.clamp(min=0.1, max=1.0)

    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: adaptive, threshold, linear, none")

    return weights


class PoissonLoss(nn.Module):
    """
    Poisson loss for count data (standard for genomics applications).

    Loss = mean(prediction - target * log(prediction + epsilon))

    This is the standard loss used in Enformer and similar models.
    """

    def __init__(self, epsilon: float = 1e-6, reduction: str = "mean"):
        """
        Args:
            epsilon: Small constant for numerical stability
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute Poisson loss.

        Args:
            pred: (B, T, C) predictions
            target: (B, T, C) targets
            mask: (B, T, C) optional mask (1=valid, 0=invalid)

        Returns:
            loss: scalar if reduction != 'none', else (B,) per-sample losses
        """
        # Poisson loss: pred - target * log(pred + eps)
        loss = pred - target * torch.log(pred + self.epsilon)

        # Apply mask if provided
        if mask is not None:
            loss = loss * mask
            # Normalize by number of valid elements
            if self.reduction == "mean":
                return loss.sum() / (mask.sum() + self.epsilon)
            elif self.reduction == "sum":
                return loss.sum()
            else:  # none
                # Per-sample loss
                return loss.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) + self.epsilon)
        else:
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:  # none
                return loss.mean(dim=(1, 2))


class MSELoss(nn.Module):
    """
    Masked Mean Squared Error loss.

    Alternative to Poisson loss, sometimes used for continuous predictions.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute MSE loss.

        Args:
            pred: (B, T, C) predictions
            target: (B, T, C) targets
            mask: (B, T, C) optional mask

        Returns:
            loss: scalar if reduction != 'none', else (B,) per-sample losses
        """
        loss = (pred - target) ** 2

        if mask is not None:
            loss = loss * mask
            if self.reduction == "mean":
                return loss.sum() / (mask.sum() + 1e-6)
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss.sum(dim=(1, 2)) / (mask.sum(dim=(1, 2)) + 1e-6)
        else:
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            else:
                return loss.mean(dim=(1, 2))


# ==============================================================================
# Conservation-Weighted Loss
# ==============================================================================
class ConservationWeightedLoss(nn.Module):
    """
    Wrapper that applies conservation weighting to any base loss.

    Use this for experiment #3: multi-specie training with similarity weighting.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        weight_mode: Literal["adaptive", "threshold", "linear", "none"] = "adaptive",
        threshold: float = 60.0,
        temperature: float = 10.0,
    ):
        """
        Args:
            base_loss: Base loss function (e.g., PoissonLoss)
            weight_mode: How to compute weights from similarity scores
            threshold: Threshold for adaptive/threshold modes (%)
            temperature: Temperature for sigmoid in adaptive mode
        """
        super().__init__()
        self.base_loss = base_loss
        self.weight_mode = weight_mode
        self.threshold = threshold
        self.temperature = temperature

        logger.info(f"ConservationWeightedLoss: mode={weight_mode}, threshold={threshold}")

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        similarity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute conservation-weighted loss.

        Args:
            pred: (B, T, C) predictions
            target: (B, T, C) targets
            mask: (B, T, C) optional mask
            similarity: (B, S) similarity scores (0-100) or None
                       If None, falls back to unweighted loss

        Returns:
            loss: scalar weighted loss
        """
        # Compute base loss per sample (reduction='none')
        base_loss_fn = self.base_loss

        # Temporarily set reduction to 'none' to get per-sample losses
        original_reduction = base_loss_fn.reduction
        base_loss_fn.reduction = "none"

        sample_losses = base_loss_fn(pred, target, mask)  # (B,)

        # Restore original reduction
        base_loss_fn.reduction = original_reduction

        # Apply conservation weighting if similarity provided
        if similarity is not None and self.weight_mode != "none":
            weights = compute_conservation_weight(
                similarity,
                mode=self.weight_mode,
                threshold=self.threshold,
                temperature=self.temperature,
            )  # (B,)

            # Weighted average of losses
            weighted_loss = (sample_losses * weights).sum() / weights.sum()
            return weighted_loss
        else:
            # No weighting - simple average
            return sample_losses.mean()


# ==============================================================================
# Multi-Specie Loss Aggregation
# ==============================================================================
def aggregate_multispecie_losses(
    losses: dict[str, torch.Tensor],
    strategy: Literal["mean", "sum", "weighted"] = "mean",
    specie_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """
    Aggregate losses across multiple species.

    Args:
        losses: Dict mapping specie name to loss tensor
                e.g., {"human": loss_human, "mouse": loss_mouse, "rat": loss_rat}
        strategy: How to aggregate
            - "mean": Simple average across species
            - "sum": Sum of all losses
            - "weighted": Weighted average using specie_weights
        specie_weights: Dict mapping specie to weight (only used if strategy="weighted")

    Returns:
        total_loss: Aggregated scalar loss

    Example:
        >>> losses = {"human": torch.tensor(0.5), "mouse": torch.tensor(0.3)}
        >>> total = aggregate_multispecie_losses(losses, strategy="mean")
        >>> # total = 0.4
    """
    if not losses:
        raise ValueError("No losses provided")

    if strategy == "mean":
        return torch.stack(list(losses.values())).mean()

    elif strategy == "sum":
        return torch.stack(list(losses.values())).sum()

    elif strategy == "weighted":
        if specie_weights is None:
            raise ValueError("specie_weights required for weighted strategy")

        weighted_sum = 0.0
        total_weight = 0.0

        for specie, loss in losses.items():
            weight = specie_weights.get(specie, 1.0)
            weighted_sum += loss * weight
            total_weight += weight

        return weighted_sum / total_weight

    else:
        raise ValueError(f"Unknown strategy '{strategy}'")


# ==============================================================================
# Convenience Functions
# ==============================================================================
def create_loss_fn(
    loss_type: Literal["poisson", "mse"] = "poisson",
    use_conservation_weighting: bool = False,
    weight_mode: Literal["adaptive", "threshold", "linear", "none"] = "adaptive",
    threshold: float = 60.0,
    temperature: float = 10.0,
    reduction: str = "mean",
) -> nn.Module:
    """
    Factory function to create loss function.

    Args:
        loss_type: Base loss type
        use_conservation_weighting: Whether to wrap with conservation weighting
        weight_mode: Conservation weight computation mode
        threshold: Threshold for conservation weighting (%)
        temperature: Temperature for sigmoid
        reduction: Reduction strategy for base loss

    Returns:
        loss_fn: Loss function module

    Example:
        # Experiment 1 & 2: No conservation weighting
        loss_fn = create_loss_fn(loss_type="poisson", use_conservation_weighting=False)

        # Experiment 3: With conservation weighting
        loss_fn = create_loss_fn(
            loss_type="poisson",
            use_conservation_weighting=True,
            weight_mode="adaptive"
        )
    """
    # Create base loss
    if loss_type == "poisson":
        base_loss = PoissonLoss(reduction=reduction)
    elif loss_type == "mse":
        base_loss = MSELoss(reduction=reduction)
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'")

    # Wrap with conservation weighting if requested
    if use_conservation_weighting:
        return ConservationWeightedLoss(
            base_loss=base_loss,
            weight_mode=weight_mode,
            threshold=threshold,
            temperature=temperature,
        )
    else:
        return base_loss
