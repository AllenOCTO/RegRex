"""
Training callbacks for additional metrics and logging.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class Callback(ABC):
    """Base class for training callbacks."""

    @abstractmethod
    def on_epoch_end(self, epoch: int, logs: dict[str, Any]) -> None:
        """Called at the end of each epoch."""
        pass

    def on_train_epoch_end(self, epoch: int, logs: dict[str, Any]) -> None:
        """Called at the end of each training epoch."""
        pass

    def on_validation_epoch_end(self, epoch: int, logs: dict[str, Any]) -> None:
        """Called at the end of each validation epoch."""
        pass


class PearsonCorrelationCallback(Callback):
    """
    Callback to compute Pearson correlation between predictions and targets.

    This callback accumulates predictions and targets during validation,
    then computes Pearson correlation at the end of each epoch.
    """

    def __init__(
        self,
        wandb_run=None,
        compute_per_target: bool = True,
        target_names: list | None = None,
        log_to_console: bool = True,
    ):
        """
        Args:
            wandb_run: WandB run object for logging
            compute_per_target: Whether to compute correlation per target/cell type
            target_names: Names of targets/cell types for logging
            log_to_console: Whether to log correlations to console
        """
        self.wandb_run = wandb_run
        self.compute_per_target = compute_per_target
        self.target_names = target_names
        self.log_to_console = log_to_console

        # Storage for accumulating predictions and targets
        self.reset()

    def reset(self):
        """Reset accumulated data."""
        self.predictions = []
        self.targets = []
        self.masks = []
        self.species_info = []  # For multi-species tracking

    def accumulate_batch(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        species: str = "total",
    ):
        """
        Accumulate a batch of predictions and targets.

        Args:
            predictions: Model predictions [batch, seq_len, num_targets]
            targets: Ground truth targets [batch, seq_len, num_targets]
            mask: Mask tensor [batch, seq_len, num_targets]
            species: Species name for multi-species tracking
        """
        # Move to CPU and detach to save memory
        pred_cpu = predictions.detach().cpu()
        target_cpu = targets.detach().cpu()
        mask_cpu = mask.detach().cpu()

        self.predictions.append(pred_cpu)
        self.targets.append(target_cpu)
        self.masks.append(mask_cpu)
        self.species_info.extend([species] * pred_cpu.size(0))

    def compute_correlations(self) -> dict[str, float]:
        """
        Compute Pearson correlations from accumulated data.

        Returns:
            Dictionary of correlation metrics
        """
        if not self.predictions:
            return {}

        # Concatenate all accumulated data
        all_preds = torch.cat(self.predictions, dim=0)  # [total_samples, seq_len, num_targets]
        all_targets = torch.cat(self.targets, dim=0)
        all_masks = torch.cat(self.masks, dim=0)

        # Apply mask - only use valid positions
        valid_mask = all_masks.bool()
        masked_preds = all_preds[valid_mask].numpy()
        masked_targets = all_targets[valid_mask].numpy()

        correlations = {}

        # Overall correlation across all valid positions
        if len(masked_preds) > 1:  # Need at least 2 points for correlation
            try:
                overall_corr, _ = pearsonr(masked_preds, masked_targets)  # skip p-value logging
                correlations["corr/overall"] = overall_corr
                # correlations["pval/overall"] = overall_p
            except Exception as e:
                logger.warning(f"Failed to compute overall correlation: {e}")
                correlations["corr/overall"] = 0.0

        # Per-target correlations if requested
        if self.compute_per_target and all_preds.size(-1) > 1:
            num_targets = all_preds.size(-1)
            for target_idx in range(num_targets):
                target_mask = all_masks[:, :, target_idx].bool()
                if target_mask.sum() > 1:  # Need valid data points
                    try:
                        target_preds = all_preds[:, :, target_idx][target_mask].numpy()
                        target_targets = all_targets[:, :, target_idx][target_mask].numpy()

                        corr, _ = pearsonr(target_preds, target_targets)  # skip p-value logging

                        target_name = f"target_{target_idx}"
                        if self.target_names and target_idx < len(self.target_names):
                            target_name = self.target_names[target_idx]

                        correlations[f"corr/{target_name}"] = corr
                        # correlations[f"pval/{target_name}"] = p_val

                    except Exception as e:
                        logger.warning(f"Failed to compute correlation for target {target_idx}: {e}")

        return correlations

    def on_validation_epoch_end(self, epoch: int, logs: dict[str, Any]) -> None:
        """Compute and log correlations at the end of validation."""
        correlations = self.compute_correlations()

        if correlations:
            # Log to console
            if self.log_to_console:
                logger.info(f"Epoch {epoch} Validation Correlations:")
                for metric_name, value in correlations.items():
                    if not metric_name.endswith("_pvalue"):  # Don't spam with p-values
                        logger.info(f"  {metric_name}: {value:.4f}")

            # Log to wandb
            if self.wandb_run:
                wandb_logs = {}
                for metric_name, value in correlations.items():
                    sanitized_name = metric_name.replace('/', '_')
                    wandb_logs[f"val/pearson_{sanitized_name}"] = value
                wandb_logs["epoch"] = epoch
                self.wandb_run.log(wandb_logs)

            # Add to logs dict for other callbacks/trainer
            logs.update({f"pearson_{k}": v for k, v in correlations.items()})

        # Reset for next epoch
        self.reset()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any]) -> None:
        """Called at end of each epoch - validation callback handles the work."""
        pass


class MultiSpeciesPearsonCallback(PearsonCorrelationCallback):
    """
    Extended Pearson correlation callback for multi-species training.

    Computes correlations per species and overall.
    """

    def __init__(self, species_list: list, **kwargs):
        """
        Args:
            species_list: List of species names
            **kwargs: Passed to parent PearsonCorrelationCallback
        """
        super().__init__(**kwargs)
        self.species_list = species_list

    def compute_correlations(self) -> dict[str, float]:
        """Compute correlations per species and overall."""
        if not self.predictions:
            return {}

        all_correlations = {}

        # Get overall correlations first
        overall_corr = super().compute_correlations()
        all_correlations.update(overall_corr)

        # Per-species correlations
        species_info = np.array(self.species_info)
        all_preds = torch.cat(self.predictions, dim=0)
        all_targets = torch.cat(self.targets, dim=0)
        all_masks = torch.cat(self.masks, dim=0)

        for species in self.species_list:
            species_mask = species_info == species
            if not species_mask.any():
                continue

            species_preds = all_preds[species_mask]
            species_targets = all_targets[species_mask]
            species_masks = all_masks[species_mask]

            if species_preds.size(0) == 0:
                continue

            # Apply mask for this species
            valid_mask = species_masks.bool()
            if not valid_mask.any():
                continue

            masked_preds = species_preds[valid_mask].numpy()
            masked_targets = species_targets[valid_mask].numpy()

            if len(masked_preds) > 1:
                try:
                    corr, _ = pearsonr(masked_preds, masked_targets)  # skip p-value logging
                    all_correlations[f"{species}_overall"] = corr
                    # all_correlations[f"{species}_overall_pvalue"] = p_val

                    # Per-target for this species
                    if self.compute_per_target and species_preds.size(-1) > 1:
                        num_targets = species_preds.size(-1)
                        for target_idx in range(num_targets):
                            target_mask = species_masks[:, :, target_idx].bool()
                            if target_mask.sum() > 1:
                                try:
                                    target_preds = species_preds[:, :, target_idx][target_mask].numpy()
                                    target_targets = species_targets[:, :, target_idx][target_mask].numpy()

                                    target_corr, target_p = pearsonr(target_preds, target_targets)

                                    target_name = f"target_{target_idx}"
                                    if self.target_names and target_idx < len(self.target_names):
                                        target_name = self.target_names[target_idx]

                                    all_correlations[f"{species}_corr_{target_name}"] = target_corr
                                    # all_correlations[f"{species}_pval_{target_name}"] = target_p

                                except Exception as e:
                                    logger.warning(
                                        f"Failed to compute correlation for {species} target {target_idx}: {e}"
                                    )
                except Exception as e:
                    logger.warning(f"Failed to compute correlation for species {species}: {e}")

        return all_correlations


class CallbackManager:
    """Manages multiple callbacks during training."""

    def __init__(self, callbacks: list | None = None):
        """
        Args:
            callbacks: List of callback instances
        """
        self.callbacks = callbacks or []

    def add_callback(self, callback: Callback):
        """Add a callback to the manager."""
        self.callbacks.append(callback)

    def on_epoch_end(self, epoch: int, logs: dict[str, Any]):
        """Call on_epoch_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, logs)

    def on_train_epoch_end(self, epoch: int, logs: dict[str, Any]):
        """Call on_train_epoch_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_train_epoch_end(epoch, logs)

    def on_validation_epoch_end(self, epoch: int, logs: dict[str, Any]):
        """Call on_validation_epoch_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_validation_epoch_end(epoch, logs)
