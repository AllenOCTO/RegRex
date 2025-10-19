"""
Training callbacks for metrics tracking and logging.
"""

import torch

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class CallbackManager:
    """Manages multiple callbacks during training."""

    def __init__(self, callbacks=None):
        self.callbacks = callbacks or []

    def on_train_batch_end(self, batch_idx, outputs, batch):
        """Called at the end of each training batch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_train_batch_end"):
                callback.on_train_batch_end(batch_idx, outputs, batch)

    def on_train_epoch_end(self, epoch, logs):
        """Called at the end of training epoch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_train_epoch_end"):
                callback.on_train_epoch_end(epoch, logs)

    def on_validation_batch_end(self, batch_idx, outputs, batch):
        """Called at the end of each validation batch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_validation_batch_end"):
                callback.on_validation_batch_end(batch_idx, outputs, batch)

    def on_validation_epoch_end(self, epoch, logs):
        """Called at the end of validation epoch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_validation_epoch_end"):
                callback.on_validation_epoch_end(epoch, logs)


class PearsonCorrelationCallback:
    """
    Base Pearson correlation callback for single-species training.
    Uses numerically stable correlation computation similar to Enformer.
    """

    def __init__(
        self,
        wandb_run=None,
        compute_per_target: bool = True,
        target_names: list[str] | None = None,
        log_to_console: bool = True,
        rank: int = 0,
        track_train: bool = True,
        train_sample_frequency: int = 10,
    ):
        """
        Args:
            wandb_run: WandB run object for logging
            compute_per_target: Whether to compute per-target correlations
            target_names: Names of targets (cell types)
            log_to_console: Whether to log to console
            rank: DDP rank (only rank 0 logs)
            track_train: Whether to track correlations during training
            train_sample_frequency: How often to sample batches during training (1 = every batch)
        """
        self.wandb_run = wandb_run
        self.compute_per_target = compute_per_target
        self.target_names = target_names
        self.log_to_console = log_to_console
        self.rank = rank
        self.track_train = track_train
        self.train_sample_frequency = train_sample_frequency
        self.logger = setup_logger(__name__)

        # Initialize statistics storage
        self.val_stats = self._init_stats()
        self.train_stats = self._init_stats()
        self.train_batch_counter = 0

    def _init_stats(self):
        """Initialize statistics dictionary for correlation computation."""
        return {
            "product": None,
            "true": None,
            "true_squared": None,
            "pred": None,
            "pred_squared": None,
            "count": None,
        }

    def accumulate_batch(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        species: str = None,  # Kept for API compatibility, not used in single-species
        phase: str = "val",
    ):
        """
        Accumulate predictions and targets for a batch using running statistics.

        Args:
            predictions: Model predictions [batch_size, seq_len, num_targets]
            targets: Ground truth targets [batch_size, seq_len, num_targets]
            mask: Mask tensor [batch_size, seq_len, num_targets]
            species: Species name (unused in single-species, kept for API compatibility)
            phase: 'train' or 'val'
        """
        # Skip some training batches based on sample frequency
        if phase == "train":
            if self.train_batch_counter % self.train_sample_frequency != 0:
                self.train_batch_counter += 1
                return
            self.train_batch_counter += 1

        # Apply mask
        predictions = predictions * mask
        targets = targets * mask

        # Select the appropriate stats storage
        stats = self.val_stats if phase == "val" else self.train_stats

        # Reduce over batch and sequence dimensions (0, 1), keep target dimension
        reduce_dims = (0, 1)

        # Compute statistics for this batch
        batch_product = torch.sum(predictions * targets, dim=reduce_dims)
        batch_true = torch.sum(targets, dim=reduce_dims)
        batch_true_squared = torch.sum(torch.square(targets), dim=reduce_dims)
        batch_pred = torch.sum(predictions, dim=reduce_dims)
        batch_pred_squared = torch.sum(torch.square(predictions), dim=reduce_dims)
        batch_count = torch.sum(mask, dim=reduce_dims)

        # Move to CPU to save GPU memory
        batch_product = batch_product.detach().cpu()
        batch_true = batch_true.detach().cpu()
        batch_true_squared = batch_true_squared.detach().cpu()
        batch_pred = batch_pred.detach().cpu()
        batch_pred_squared = batch_pred_squared.detach().cpu()
        batch_count = batch_count.detach().cpu()

        # Accumulate statistics
        if stats["product"] is None:
            # Initialize
            stats["product"] = batch_product
            stats["true"] = batch_true
            stats["true_squared"] = batch_true_squared
            stats["pred"] = batch_pred
            stats["pred_squared"] = batch_pred_squared
            stats["count"] = batch_count
        else:
            # Accumulate
            stats["product"] += batch_product
            stats["true"] += batch_true
            stats["true_squared"] += batch_true_squared
            stats["pred"] += batch_pred
            stats["pred_squared"] += batch_pred_squared
            stats["count"] += batch_count

    def _compute_correlation_from_stats(self, stats: dict):
        """
        Compute Pearson correlation from accumulated statistics.
        Uses the numerically stable formula from Enformer.

        Args:
            stats: Dictionary containing accumulated statistics

        Returns:
            overall_corr: Mean correlation across all targets
            per_target_corr: Per-target correlations (if compute_per_target=True)
        """
        if stats["product"] is None or stats["count"] is None:
            return 0.0, None

        # Check for zero or very small counts
        if (stats["count"] < 1e-6).any():
            self.logger.warning("Some targets have very low counts, correlation may be unreliable")

        # Compute correlation using the numerically stable formula
        true_mean = stats["true"] / stats["count"].clamp(min=1e-8)
        pred_mean = stats["pred"] / stats["count"].clamp(min=1e-8)

        covariance = (
            stats["product"]
            - true_mean * stats["pred"]
            - pred_mean * stats["true"]
            + stats["count"] * true_mean * pred_mean
        )

        true_var = stats["true_squared"] - stats["count"] * torch.square(true_mean)
        pred_var = stats["pred_squared"] - stats["count"] * torch.square(pred_mean)

        # Clamp variances to avoid negative values due to numerical errors
        true_var = true_var.clamp(min=0.0)
        pred_var = pred_var.clamp(min=0.0)

        # Avoid division by zero
        tp_var = torch.sqrt(true_var.clamp(min=1e-8)) * torch.sqrt(pred_var.clamp(min=1e-8))
        correlation = covariance / tp_var.clamp(min=1e-8)

        # Clamp correlation to valid range [-1, 1] (numerical stability)
        correlation = correlation.clamp(min=-1.0, max=1.0)

        # Check for NaN or Inf
        if torch.isnan(correlation).any() or torch.isinf(correlation).any():
            self.logger.warning("NaN or Inf detected in correlation computation")
            correlation = torch.nan_to_num(correlation, nan=0.0, posinf=1.0, neginf=-1.0)

        # Store per-target correlations if requested
        per_target_corr = correlation if self.compute_per_target else None

        # Compute mean correlation across all targets
        overall_corr = correlation.mean().item()

        return overall_corr, per_target_corr

    def compute_correlations(self, phase: str = "val"):
        """
        Compute Pearson correlations from accumulated statistics.

        Args:
            phase: 'train' or 'val'

        Returns:
            overall_corr: Mean correlation across all targets
            per_target_corr: Per-target correlations (if compute_per_target=True)
        """
        stats = self.val_stats if phase == "val" else self.train_stats
        return self._compute_correlation_from_stats(stats)

    def _log_correlations(self, epoch: int, overall_corr: float, per_target_corr, phase: str, logs: dict):
        """
        Log correlations to console and wandb.

        Args:
            epoch: Current epoch number
            overall_corr: Overall correlation value
            per_target_corr: Per-target correlation tensor (or None)
            phase: 'train' or 'val'
            logs: Dictionary to store metrics
        """
        if self.rank != 0:
            return

        # Log to console
        if self.log_to_console:
            phase_name = "Training" if phase == "train" else "Validation"
            self.logger.info(f"{phase_name} Correlations:")
            self.logger.info(f"  Overall Correlation: {overall_corr:.4f}")

        # Add to logs dict
        prefix = "train" if phase == "train" else "val"
        logs[f"{prefix}/correlation_overall"] = overall_corr

        # Log to wandb if available
        if self.wandb_run:
            wandb_prefix = "train/epoch" if phase == "train" else "val"
            wandb_log = {"epoch": epoch, f"{wandb_prefix}/correlation_overall": overall_corr}

            # Log per-target correlations if available
            if per_target_corr is not None and self.target_names:
                for i, target_name in enumerate(self.target_names[: len(per_target_corr)]):
                    corr_value = per_target_corr[i].item()
                    logs[f"{prefix}/correlation_{target_name}"] = corr_value
                    wandb_log[f"{wandb_prefix}/correlation_{target_name}"] = corr_value

            self.wandb_run.log(wandb_log)

    def on_train_epoch_end(self, epoch: int, logs: dict):
        """Called at the end of training epoch."""
        if not self.track_train:
            return

        overall_corr, per_target_corr = self.compute_correlations(phase="train")
        self._log_correlations(epoch, overall_corr, per_target_corr, "train", logs)

        # Reset for next epoch
        self.train_stats = self._init_stats()
        self.train_batch_counter = 0

    def on_validation_epoch_end(self, epoch: int, logs: dict):
        """Called at the end of validation epoch."""
        overall_corr, per_target_corr = self.compute_correlations(phase="val")
        self._log_correlations(epoch, overall_corr, per_target_corr, "val", logs)

        # Reset for next epoch
        self.val_stats = self._init_stats()

    def on_train_batch_end(self, batch_idx: int, outputs: dict, batch: dict):
        """Not used - we use accumulate_batch instead."""
        pass

    def on_validation_batch_end(self, batch_idx: int, outputs: dict, batch: dict):
        """Not used - we use accumulate_batch instead."""
        pass


class MultiSpeciesPearsonCallback(PearsonCorrelationCallback):
    """
    Pearson correlation callback for multi-species training.
    Computes correlations per species and aggregates them.
    Inherits numerically stable correlation computation from base class.
    """

    def __init__(self, species_list: list[str], **kwargs):
        """
        Args:
            species_list: List of species names
            **kwargs: Additional arguments passed to PearsonCorrelationCallback
        """
        super().__init__(**kwargs)
        self.species_list = species_list

        # Override single stats with per-species stats
        self.val_stats_by_species = {species: self._init_stats() for species in species_list}
        self.train_stats_by_species = {species: self._init_stats() for species in species_list}

    def accumulate_batch(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        species: str,
        phase: str = "val",
    ):
        """
        Accumulate predictions and targets for a batch using running statistics.

        Args:
            predictions: Model predictions [batch_size, seq_len, num_targets]
            targets: Ground truth targets [batch_size, seq_len, num_targets]
            mask: Mask tensor [batch_size, seq_len, num_targets]
            species: Species name for this batch
            phase: 'train' or 'val'
        """
        # Skip some training batches based on sample frequency
        if phase == "train":
            if self.train_batch_counter % self.train_sample_frequency != 0:
                self.train_batch_counter += 1
                return
            self.train_batch_counter += 1

        # Apply mask
        predictions = predictions * mask
        targets = targets * mask

        # Select the appropriate stats storage
        stats_by_species = self.val_stats_by_species if phase == "val" else self.train_stats_by_species

        # Reduce over batch and sequence dimensions (0, 1), keep target dimension
        reduce_dims = (0, 1)

        # Compute statistics for this batch
        batch_product = torch.sum(predictions * targets, dim=reduce_dims)
        batch_true = torch.sum(targets, dim=reduce_dims)
        batch_true_squared = torch.sum(torch.square(targets), dim=reduce_dims)
        batch_pred = torch.sum(predictions, dim=reduce_dims)
        batch_pred_squared = torch.sum(torch.square(predictions), dim=reduce_dims)
        batch_count = torch.sum(mask, dim=reduce_dims)

        # Move to CPU to save GPU memory
        batch_product = batch_product.detach().cpu()
        batch_true = batch_true.detach().cpu()
        batch_true_squared = batch_true_squared.detach().cpu()
        batch_pred = batch_pred.detach().cpu()
        batch_pred_squared = batch_pred_squared.detach().cpu()
        batch_count = batch_count.detach().cpu()

        # Accumulate statistics for this species
        stats = stats_by_species[species]
        if stats["product"] is None:
            # Initialize
            stats["product"] = batch_product
            stats["true"] = batch_true
            stats["true_squared"] = batch_true_squared
            stats["pred"] = batch_pred
            stats["pred_squared"] = batch_pred_squared
            stats["count"] = batch_count
        else:
            # Accumulate
            stats["product"] += batch_product
            stats["true"] += batch_true
            stats["true_squared"] += batch_true_squared
            stats["pred"] += batch_pred
            stats["pred_squared"] += batch_pred_squared
            stats["count"] += batch_count

    def compute_correlations(self, phase: str = "val"):
        """
        Compute Pearson correlations per species using accumulated statistics.

        Args:
            phase: 'train' or 'val'

        Returns:
            overall_corr: Mean correlation across all species
            species_correlations: Dict of correlations per species
            per_target_correlations: Dict of per-target correlations per species (if compute_per_target=True)
        """
        # Select the appropriate stats storage
        stats_by_species = self.val_stats_by_species if phase == "val" else self.train_stats_by_species

        species_correlations = {}
        per_target_correlations = {}

        for species in self.species_list:
            stats = stats_by_species[species]

            # Check if we have any data for this species
            if stats["product"] is None or stats["count"] is None:
                if self.rank == 0 and self.log_to_console:
                    self.logger.warning(f"No predictions for species {species} in {phase}")
                continue

            # Use base class method to compute correlation from stats
            species_corr, per_target_corr = self._compute_correlation_from_stats(stats)
            species_correlations[species] = species_corr

            if per_target_corr is not None:
                per_target_correlations[species] = per_target_corr

        # Compute overall correlation as mean across species
        if len(species_correlations) > 0:
            overall_corr = sum(species_correlations.values()) / len(species_correlations)
        else:
            overall_corr = 0.0

        return overall_corr, species_correlations, per_target_correlations

    def _log_correlations(
        self,
        epoch: int,
        overall_corr: float,
        species_correlations: dict,
        per_target_correlations: dict,
        phase: str,
        logs: dict,
    ):
        """
        Log multi-species correlations to console and wandb.

        Args:
            epoch: Current epoch number
            overall_corr: Overall correlation value
            species_correlations: Dict of per-species correlations
            per_target_correlations: Dict of per-target correlations per species
            phase: 'train' or 'val'
            logs: Dictionary to store metrics
        """
        if self.rank != 0:
            return

        # Log to console
        if self.log_to_console:
            phase_name = "Training" if phase == "train" else "Validation"
            self.logger.info(f"{phase_name} Correlations:")
            for species, corr in species_correlations.items():
                self.logger.info(f"  {species} Correlation: {corr:.4f}")
            self.logger.info(f"  Overall Correlation: {overall_corr:.4f}")

        # Add to logs dict
        prefix = "train" if phase == "train" else "val"
        for species, corr in species_correlations.items():
            logs[f"{prefix}/correlation_{species}"] = corr
        logs[f"{prefix}/correlation_overall"] = overall_corr

        # Log to wandb if available
        if self.wandb_run:
            wandb_prefix = "train/epoch" if phase == "train" else "val"
            wandb_log = {"epoch": epoch}

            for species, corr in species_correlations.items():
                wandb_log[f"{wandb_prefix}/correlation_{species}"] = corr
            wandb_log[f"{wandb_prefix}/correlation_overall"] = overall_corr

            # Log per-target correlations if available
            if per_target_correlations and self.target_names:
                for species, corr_per_target in per_target_correlations.items():
                    # Handle both dict and list target_names
                    if isinstance(self.target_names, dict):
                        # Target names might be stored per species or globally
                        # Skip per-target logging for now if it's a dict
                        pass
                    elif isinstance(self.target_names, (list, tuple)):
                        # List of target names - use first N targets
                        num_targets = len(corr_per_target)
                        for i in range(min(num_targets, len(self.target_names))):
                            target_name = self.target_names[i]
                            wandb_log[f"{wandb_prefix}/correlation_{species}_{target_name}"] = corr_per_target[i].item()

            self.wandb_run.log(wandb_log)

    def on_train_epoch_end(self, epoch: int, logs: dict):
        """Called at the end of training epoch."""
        if not self.track_train:
            return

        overall_corr, species_correlations, per_target_correlations = self.compute_correlations(phase="train")
        self._log_correlations(epoch, overall_corr, species_correlations, per_target_correlations, "train", logs)

        # Reset for next epoch
        self.train_stats_by_species = {species: self._init_stats() for species in self.species_list}
        self.train_batch_counter = 0

    def on_validation_epoch_end(self, epoch: int, logs: dict):
        """Called at the end of validation epoch."""
        overall_corr, species_correlations, per_target_correlations = self.compute_correlations(phase="val")
        self._log_correlations(epoch, overall_corr, species_correlations, per_target_correlations, "val", logs)

        # Reset for next epoch
        self.val_stats_by_species = {species: self._init_stats() for species in self.species_list}
