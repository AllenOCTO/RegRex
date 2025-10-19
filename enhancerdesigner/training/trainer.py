"""
Trainer class for sequence-to-function models (Enformer, Borzoi, etc.)
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch.amp import autocast

from enhancerdesigner.losses import aggregate_multispecie_losses
from enhancerdesigner.training.callbacks.manager import CallbackManager
from enhancerdesigner.training.metrics import MetricsAccumulator
from enhancerdesigner.training.utils import (
    log_batch,
    log_epoch,
    process_multi_batch,
    process_multi_batch_all_heads,
    # process_multi_batch_cross_species,
    process_single_batch,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class SequenceToFunctionTrainer:
    """
    Generic trainer for sequence-to-function models.

    Supports:
    - Single-species and multi-species training
    - DDP (via model wrapper)
    - Conservation weighting
    - Checkpointing
    - WandB logging
    """

    MULTI_MODES = ["multi", "multi_all_heads", "multi_cross_species"]
    MODES = ["single"] + MULTI_MODES

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn,
        device: torch.device,
        rank: int = 0,
        mode: Literal["single", "multi", "multi_all_heads", "multi_cross_species"] = "single",
        species_list: list[str] | None = None,
        is_distributed: bool = False,
        conservation_weight_fn: Callable | None = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        use_amp: bool = False,
        max_grad_norm: float | None = None,
        callbacks: list | None = None,
    ):
        """
        Args:
            model: PyTorch model (wrapped in DDP if distributed)
            optimizer: Optimizer
            loss_fn: Loss function
            device: Device to train on
            rank: DDP rank (0 for main process)
            mode: Training mode
            species_list: List of species (for multi-species mode)
            is_distributed: Whether using DDP
            conservation_weight_fn: Optional function to compute conservation weights
            scheduler: Optional learning rate scheduler
            use_amp: Whether to use automatic mixed precision
            max_grad_norm: Optional gradient clipping norm threshold.
            callbacks: List of callback instances for custom metrics/logging
        """
        # validate mode, raise not implemented yet for multi_all_heads and multi_cross_species
        if mode not in self.MODES:
            msg = f"Unsupported mode: {mode}"
            logger.error(msg)
            raise ValueError(msg)

        if mode in ["multi_cross_species"]:
            msg = f"Mode {mode} not implemented yet."
            logger.error(msg)
            raise NotImplementedError(msg)

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.rank = rank
        self.mode = mode
        self.species_list = species_list or ["total"]
        self.is_distributed = is_distributed
        self.conservation_weight_fn = conservation_weight_fn
        self.scheduler = scheduler
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler() if use_amp else None
        self.max_grad_norm = max_grad_norm

        # Initialize callback manager
        self.callback_manager = CallbackManager(callbacks)

    def train_epoch(
        self,
        loader,
        epoch: int,
        log_interval: int = 10,
        wandb_run=None,
        global_step: int | None = None,
    ) -> tuple[float, int | None]:
        """Train for one epoch."""
        self.model.train()

        metrics = MetricsAccumulator(keys=self.species_list if self.mode in self.MULTI_MODES else ["total"])
        epoch_start = time.time()

        for batch_idx, batch_data in enumerate(loader):
            batch_start = time.time()

            self.optimizer.zero_grad()

            # Process batch based on mode
            current_batch_size = 0

            if self.use_amp:
                with autocast("cuda"):
                    loss, current_batch_size = self._process_batch(
                        batch_data, metrics, phase="val"
                    )  # Changed back to "val" for loss computation

                # Scaled backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.max_grad_norm is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss, current_batch_size = self._process_batch(
                    batch_data, metrics, phase="val"
                )  # Changed back to "val"
                loss.backward()

                # Gradient clipping
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.optimizer.step()

            # Step scheduler after optimizer step
            if self.scheduler is not None:
                self.scheduler.step()

            # NEW: Collect callback data during training (no_grad, eval mode, sampled)
            self._collect_train_callback_data(batch_data, batch_idx)

            global_step = global_step + 1 if global_step is not None else None

            # Logging
            if batch_idx % log_interval == 0:
                log_batch(
                    batch_idx,
                    len(loader),
                    epoch,
                    metrics,
                    time.time() - batch_start,
                    current_batch_size,
                    wandb_run,
                    self.rank,
                    global_step,
                )

        # Call training epoch end callbacks
        callback_logs = {}
        self.callback_manager.on_train_epoch_end(epoch, callback_logs)

        # Epoch summary
        epoch_time = time.time() - epoch_start
        log_epoch(epoch, metrics, epoch_time, "train", wandb_run, self.rank)

        # Return average loss
        avg_losses = metrics.get_average()
        if isinstance(avg_losses, dict):
            return sum(avg_losses.values()) / len(avg_losses), global_step
        return avg_losses, global_step

    def _collect_train_callback_data(self, batch_data, batch_idx):
        """
        Collect data for callbacks during training.
        Uses eval mode and no_grad for correlation computation.

        Args:
            batch_data: Batch data
            batch_idx: Current batch index
        """
        # Check if any callbacks need training data
        needs_train_data = any(hasattr(cb, "track_train") and cb.track_train for cb in self.callback_manager.callbacks)

        if not needs_train_data:
            return

        # Temporarily switch to eval mode for correlation computation
        was_training = self.model.training
        self.model.eval()

        with torch.no_grad():
            if self.mode == "single":
                seq = batch_data["seq"].to(self.device, non_blocking=True)
                target = batch_data["target"].to(self.device, non_blocking=True)
                mask = batch_data["mask"].to(self.device, non_blocking=True)

                output = self.model(seq)

                if output.size(1) < target.size(1):
                    from enhancerdesigner.training.utils import center_crop_target

                    target, mask = center_crop_target(target, mask, output.size(1))

                for callback in self.callback_manager.callbacks:
                    if hasattr(callback, "accumulate_batch"):
                        callback.accumulate_batch(output, target, mask, "total", phase="train")

            elif self.mode == "multi":
                for specie in self.species_list:
                    if specie not in batch_data:
                        continue

                    batch = batch_data[specie]
                    seq = batch["seq"].to(self.device, non_blocking=True)
                    target = batch["target"].to(self.device, non_blocking=True)
                    mask = batch["mask"].to(self.device, non_blocking=True)

                    output = self.model(seq)[specie]

                    if output.size(1) < target.size(1):
                        from enhancerdesigner.training.utils import center_crop_target

                        target, mask = center_crop_target(target, mask, output.size(1))

                    for callback in self.callback_manager.callbacks:
                        if hasattr(callback, "accumulate_batch"):
                            callback.accumulate_batch(output, target, mask, specie, phase="train")

            elif self.mode == "multi_all_heads":
                for specie in self.species_list:
                    if specie not in batch_data:
                        continue

                    batch = batch_data[specie]
                    seq = batch["seq"].to(self.device, non_blocking=True)
                    target = batch["target"].to(self.device, non_blocking=True)
                    mask = batch.get("mask", torch.ones_like(target)).to(self.device, non_blocking=True)

                    all_outputs = self.model(seq)
                    output = all_outputs[specie]

                    if output.size(1) < target.size(1):
                        from enhancerdesigner.training.utils import center_crop_target

                        target, mask = center_crop_target(target, mask, output.size(1))

                    for callback in self.callback_manager.callbacks:
                        if hasattr(callback, "accumulate_batch"):
                            callback.accumulate_batch(output, target, mask, specie, phase="train")

        # Restore training mode
        if was_training:
            self.model.train()

    def _process_batch(self, batch_data, metrics, phase="val"):  # Remove phase usage for callbacks
        """Helper method to process batch - keeps code DRY for AMP."""
        current_batch_size = 0

        if self.mode == "single":
            loss = process_single_batch(batch_data, self.model, self.loss_fn, self.device)
            current_batch_size = batch_data["seq"].size(0)
            metrics.update("total", loss.item(), current_batch_size)

        elif self.mode == "multi":
            specie_losses = process_multi_batch(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(specie, specie_loss.item(), batch_size)
                current_batch_size += batch_size

            loss = aggregate_multispecie_losses(specie_losses, strategy="mean")

        elif self.mode == "multi_all_heads":
            specie_losses = process_multi_batch_all_heads(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(specie, specie_loss.item(), batch_size)
                current_batch_size += batch_size

            loss = aggregate_multispecie_losses(specie_losses, strategy="mean")

        elif self.mode == "multi_cross_species":
            raise NotImplementedError("Mode 'multi_cross_species' not implemented yet.")

        return loss, current_batch_size

    @torch.no_grad()
    def validate(self, loader, epoch: int, wandb_run=None) -> float:
        """
        Validate on validation set.

        Args:
            loader: Validation DataLoader
            epoch: Current epoch number
            wandb_run: WandB run object (optional)

        Returns:
            Average validation loss
        """
        self.model.eval()

        metrics = MetricsAccumulator(keys=self.species_list if self.mode in self.MULTI_MODES else ["total"])
        val_start = time.time()

        # Collect callback logs
        callback_logs = {}

        for batch_data in loader:
            if self.use_amp:
                with autocast("cuda"):
                    self._process_batch_val_with_callbacks(batch_data, metrics)
            else:
                self._process_batch_val_with_callbacks(batch_data, metrics)

        # Call validation callbacks
        self.callback_manager.on_validation_epoch_end(epoch, callback_logs)

        # Log validation summary
        val_time = time.time() - val_start
        log_epoch(epoch, metrics, val_time, "val", wandb_run, self.rank)

        # Return average loss
        avg_losses = metrics.get_average()
        if isinstance(avg_losses, dict):
            return sum(avg_losses.values()) / len(avg_losses)
        return avg_losses

    def _process_batch_val_with_callbacks(self, batch_data, metrics) -> None:
        """Helper method for validation batch processing with callback data collection."""

        if self.mode == "single":
            loss = process_single_batch(batch_data, self.model, self.loss_fn, self.device)
            batch_size = batch_data["seq"].size(0)
            metrics.update("total", loss.item(), batch_size)

            # For callbacks - get predictions
            seq = batch_data["seq"].to(self.device, non_blocking=True)
            target = batch_data["target"].to(self.device, non_blocking=True)
            mask = batch_data["mask"].to(self.device, non_blocking=True)

            output = self.model(seq)

            # Center crop if needed
            if output.size(1) < target.size(1):
                from enhancerdesigner.training.utils import center_crop_target

                target, mask = center_crop_target(target, mask, output.size(1))

            # Store for callbacks
            for callback in self.callback_manager.callbacks:
                if hasattr(callback, "accumulate_batch"):
                    callback.accumulate_batch(output, target, mask, "total", phase="val")

        elif self.mode == "multi":
            specie_losses = process_multi_batch(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(specie, specie_loss.item(), batch_size)

                # For callbacks - get predictions for this species
                batch = batch_data[specie]
                seq = batch["seq"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)
                mask = batch["mask"].to(self.device, non_blocking=True)

                output = self.model(seq)[specie]

                # Center crop if needed
                if output.size(1) < target.size(1):
                    from enhancerdesigner.training.utils import center_crop_target

                    target, mask = center_crop_target(target, mask, output.size(1))

                # Store for callbacks
                for callback in self.callback_manager.callbacks:
                    if hasattr(callback, "accumulate_batch"):
                        callback.accumulate_batch(output, target, mask, specie, phase="val")

        elif self.mode == "multi_all_heads":
            specie_losses = process_multi_batch_all_heads(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(specie, specie_loss.item(), batch_size)

                # For callbacks
                batch = batch_data[specie]
                seq = batch["seq"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)
                mask = batch.get("mask", torch.ones_like(target)).to(self.device, non_blocking=True)

                all_outputs = self.model(seq)
                output = all_outputs[specie]

                # Center crop if needed
                if output.size(1) < target.size(1):
                    from enhancerdesigner.training.utils import center_crop_target

                    target, mask = center_crop_target(target, mask, output.size(1))

                # Store for callbacks
                for callback in self.callback_manager.callbacks:
                    if hasattr(callback, "accumulate_batch"):
                        callback.accumulate_batch(output, target, mask, specie, phase="val")

        elif self.mode == "multi_cross_species":
            raise NotImplementedError("Mode 'multi_cross_species' not implemented yet.")

    def save_checkpoint(
        self,
        epoch: int,
        checkpoint_path: Path,
        train_loss: float,
        val_loss: float,
        config: dict,
        is_best: bool = False,
    ):
        """
        Save the current model, optimizer, and training state to disk as a checkpoint.
        Parameters
        ----------
        epoch : int
            The current epoch number.
        checkpoint_path : Path
            The file path where the checkpoint will be saved.
        train_loss : float
            The training loss value for the current epoch.
        val_loss : float
            The validation loss value for the current epoch.
        config : dict
            The configuration dictionary containing model and training parameters.
        is_best : bool, optional
            If True, also saves a copy of the checkpoint as 'best.pt' in the same directory.
        Notes
        -----
        The checkpoint includes the model state dict, optimizer state dict, scheduler state dict (if present),
        current epoch, training and validation loss, and the configuration dictionary.
        If `is_best` is True, the checkpoint is also saved as 'best.pt' for easy retrieval of the best model.
        """
        # Only allow rank 0 to save checkpoints to avoid race conditions in distributed training
        if hasattr(self, "rank") and self.is_distributed and self.rank != 0:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.module.state_dict() if self.is_distributed else self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "config": config,
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"{'Best checkpoint' if is_best else 'Checkpoint'} saved: {checkpoint_path}")
