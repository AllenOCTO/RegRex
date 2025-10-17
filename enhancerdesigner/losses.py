"""
Loss functions for single and multi-species Enformer training.
"""

from typing import Literal

import torch
import torch.nn as nn

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ==============================================================================
# Base losses
# ==============================================================================
class PoissonLoss(nn.Module):
    """Poisson loss for count data (standard for genomics)."""

    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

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
            Scalar loss
        """
        # Poisson loss: pred - target * log(pred + eps)
        loss = pred - target * torch.log(pred + self.epsilon)

        # Apply mask if provided
        if mask is not None:
            loss = loss * mask
            return loss.sum() / (mask.sum() + self.epsilon)
        else:
            return loss.mean()


class MSELoss(nn.Module):
    """Masked Mean Squared Error loss."""

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute MSE loss."""
        loss = (pred - target) ** 2

        if mask is not None:
            loss = loss * mask
            return loss.sum() / (mask.sum() + 1e-6)
        else:
            return loss.mean()


# ==============================================================================
# Multi-Head predicting same target with conservation weighting
# ==============================================================================
class MultiHeadConservationLoss(nn.Module):
    """
    Loss for Mode 3: Multi-species with ALL heads.

    Computes loss for each head and weights by phylogenetic conservation.
    """

    def __init__(
        self,
        base_loss: nn.Module,
        species_list: list[str],
        weight_mode: Literal["adaptive", "linear", "threshold"] = "adaptive",
        threshold: float = 60.0,
        temperature: float = 10.0,
    ):
        """
        Args:
            base_loss: Base loss function (e.g., PoissonLoss)
            species_list: List of species
            weight_mode: How to compute weights from similarity scores
            threshold: Threshold for adaptive/threshold modes (%)
            temperature: Temperature for sigmoid in adaptive mode
        """
        super().__init__()
        self.base_loss = base_loss
        self.species_list = species_list
        self.weight_mode = weight_mode
        self.threshold = threshold
        self.temperature = temperature

        logger.info(f"MultiHeadConservationLoss: mode={weight_mode}, threshold={threshold}, species={species_list}")

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor,
        input_species: str,
        similarity_scores: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Compute conservation-weighted loss across all heads.

        Args:
            predictions: Dict mapping species -> [B, T, C] predictions
            target: [B, T, C] target (from input species)
            mask: [B, T, C] mask
            input_species: Name of input species
            similarity_scores: Dict mapping species -> [B] similarity scores
                             If None, uses default weights

        Returns:
            Scalar weighted loss
        """
        head_losses = []
        head_weights = []

        for output_species in self.species_list:
            if output_species not in predictions:
                continue

            pred = predictions[output_species]

            # Compute base loss for this head
            loss = self.base_loss(pred, target, mask)
            head_losses.append(loss)

            # Compute weight for this head
            if output_species == input_species:
                # Same species - always full weight
                weight = 1.0
            elif similarity_scores and output_species in similarity_scores:
                # Different species - use conservation weighting
                sim = similarity_scores[output_species]
                weight = self._compute_weight(sim).mean().item()
            else:
                # No similarity info - should not happen, error on safe side
                msg = f"No similarity score for species '{output_species}'"
                logger.warning(msg)
                raise ValueError(msg)

            head_weights.append(weight)

        # Weighted sum of losses
        total_loss = sum(weight * loss for weight, loss in zip(head_weights, head_losses, strict=False))
        return total_loss

    def _compute_weight(self, similarity: torch.Tensor) -> torch.Tensor:
        """Compute conservation weight from similarity score."""
        if self.weight_mode == "adaptive":
            # Sigmoid: high similarity → high weight
            centered = (similarity - self.threshold) / self.temperature
            return torch.sigmoid(centered)
        elif self.weight_mode == "linear":
            # Linear scaling
            return similarity / 100.0
        elif self.weight_mode == "threshold":
            # Binary threshold
            return torch.where(
                similarity > self.threshold,
                torch.ones_like(similarity),
                torch.ones_like(similarity) * 0.1,
            )
        else:
            raise ValueError(f"Unknown weight mode: {self.weight_mode}")


# ==============================================================================
# Cross-species conservation loss NOT IMPLEMENTED YET
# ==============================================================================
class CrossSpeciesConservationLoss(nn.Module):
    """
    Loss for Mode 4: Multi-species with orthologous targets.

    TODO: Implement when orthologous target data is available.
    Each input gets targets from multiple species at orthologous positions,
    weighted by conservation.
    """

    def __init__(self, base_loss: nn.Module, species_list: list[str]):
        super().__init__()
        self.base_loss = base_loss
        self.species_list = species_list
        raise NotImplementedError("Mode 4 not implemented yet - requires orthologous targets in data")

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],  # Multiple targets!
        masks: dict[str, torch.Tensor],
        similarity_scores: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        TODO: Compute loss across all head-target pairs weighted by conservation.

        Args:
            predictions: Dict[species, [B, T, C]] predictions from all heads
            targets: Dict[species, [B, T, C]] orthologous targets for each species
            masks: Dict[species, [B, T, C]] masks for each target
            similarity_scores: Dict[species_pair, [B]] conservation scores
        """
        raise NotImplementedError()


# ==============================================================================
# Multi-specie loss aggregation
# ==============================================================================
def aggregate_multispecie_losses(
    losses: dict[str, torch.Tensor],
    strategy: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """
    Aggregate losses across multiple species.

    Args:
        losses: Dict mapping specie name to loss tensor
        strategy: 'mean' or 'sum'

    Returns:
        Aggregated scalar loss
    """
    if not losses:
        raise ValueError("No losses provided")

    if strategy == "mean":
        return torch.stack(list(losses.values())).mean()
    elif strategy == "sum":
        return torch.stack(list(losses.values())).sum()
    else:
        raise ValueError(f"Unknown strategy '{strategy}'")


# ==============================================================================
# Factory function
# ==============================================================================
def create_loss_fn(
    loss_type: Literal["poisson", "mse"] = "poisson",
    mode: Literal["single", "multi", "multi_all_heads", "multi_cross_species"] = "single",
    species_list: list[str] | None = None,
    conservation_weight_mode: str | None = "adaptive",
    conservation_threshold: float | None = 60.0,
    conservation_temperature: float | None = 10.0,
) -> nn.Module:
    """
    Factory function to create loss function.

    Args:
        loss_type: Base loss type ('poisson' or 'mse')
        mode: Training mode
        species_list: List of species (required for multi_all_heads mode)
        conservation_weight_mode: Conservation weight mode for multi_all_heads
        conservation_threshold: Threshold for conservation weighting
        conservation_temperature: Temperature for sigmoid

    Returns:
        Loss function module
    """
    # Create base loss
    if loss_type == "poisson":
        base_loss = PoissonLoss()
    elif loss_type == "mse":
        base_loss = MSELoss()
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'")

    # Mode 1 & 2: Simple loss
    if mode in ["single", "multi"]:
        return base_loss

    # Mode 3: Conservation-weighted multi-head loss
    elif mode == "multi_all_heads":
        if not species_list:
            raise ValueError("species_list required for multi_all_heads mode")

        return MultiHeadConservationLoss(
            base_loss=base_loss,
            species_list=species_list,
            weight_mode=conservation_weight_mode,
            threshold=conservation_threshold,
            temperature=conservation_temperature,
        )
    # Mode 4: Cross-species conservation loss (not implemented)
    elif mode == "multi_cross_species":
        if not species_list:
            msg = "species_list required for multi_cross_species mode"
            logger.error(msg)
            raise ValueError(msg)

        msg = (
            "Mode 'multi_cross_species' requires orthologous targets in dataset. "
            "Data loader needs to be modified to fetch aligned targets from all species."
        )
        logger.error(msg)
        raise NotImplementedError(msg)
        # Future implementation:
        # return CrossSpeciesConservationLoss(
        #     base_loss=base_loss,
        #     species_list=species_list,
        #     weight_mode=conservation_weight_mode,
        #     threshold=conservation_threshold,
        #     temperature=conservation_temperature,
        # )

    else:
        msg = f"Unknown mode '{mode}'"
        logger.error(msg)
        raise ValueError(msg)
