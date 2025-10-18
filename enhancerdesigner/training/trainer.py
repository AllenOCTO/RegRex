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

    def train_epoch(
        self,
        loader,
        epoch: int,
        log_interval: int = 10,
        wandb_run=None,
        global_step: int | None = None,
    ) -> tuple[float, int | None]:
        """
        Train for one epoch.

        Args:
            loader: DataLoader
            epoch: Current epoch number
            log_interval: Log every N batches
            wandb_run: WandB run object (optional)

        Returns:
            Average loss for epoch
        """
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
                    loss, current_batch_size = self._process_batch(batch_data, metrics)

                # Scaled backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.max_grad_norm is not None:
                    self.scaler.unscale_(self.optimizer)  # Unscale before clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss, current_batch_size = self._process_batch(batch_data, metrics)
                loss.backward()

                # Gradient clipping
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.optimizer.step()

            # Step scheduler after optimizer step
            if self.scheduler is not None:
                self.scheduler.step()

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

        # Epoch summary
        epoch_time = time.time() - epoch_start
        log_epoch(epoch, metrics, epoch_time, "train", wandb_run, self.rank)

        # Return average loss
        avg_losses = metrics.get_average()
        if isinstance(avg_losses, dict):
            return sum(avg_losses.values()) / len(avg_losses), global_step
        return avg_losses, global_step

    def _process_batch(self, batch_data, metrics):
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

    def save_checkpoint(
        self,
        epoch: int,
        checkpoint_path: Path,
        train_loss: float,
        val_loss: float,
        config: dict,
        is_best: bool = False,
    ):
        """Save checkpoint to disk."""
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

        # If this is the best model, also save as best.pt
        if is_best:
            best_path = checkpoint_path.parent / "best.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved: {best_path}")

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

        metrics = MetricsAccumulator(keys=self.species_list if self.mode == "multi" else ["total"])
        val_start = time.time()

        for batch_data in loader:
            if self.use_amp:
                with autocast("cuda"):
                    self._process_batch_val(batch_data, metrics)
            else:
                self._process_batch_val(batch_data, metrics)

        # Log validation summary
        val_time = time.time() - val_start
        log_epoch(epoch, metrics, val_time, "val", wandb_run, self.rank)

        # Return average loss
        avg_losses = metrics.get_average()
        if isinstance(avg_losses, dict):
            return sum(avg_losses.values()) / len(avg_losses)
        return avg_losses

    def _process_batch_val(self, batch_data, metrics):
        """Helper method for validation batch processing."""
        if self.mode == "single":
            loss = process_single_batch(batch_data, self.model, self.loss_fn, self.device)
            metrics.update("total", loss.item(), batch_data["seq"].size(0))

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

        elif self.mode == "multi_cross_species":
            raise NotImplementedError("Mode 'multi_cross_species' not implemented yet.")

    def save_checkpoint(
        self,
        epoch: int,
        checkpoint_path: Path,
        train_loss: float,
        val_loss: float,
        config: dict | None = None,
    ):
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch
            checkpoint_path: Path to save checkpoint
            train_loss: Training loss
            val_loss: Validation loss
            config: Optional config dict to save
        """
        if self.rank != 0:
            return  # Only save on main process

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        # Get model state (unwrap DDP if needed)
        model_state = self.model.module.state_dict() if self.is_distributed else self.model.state_dict()

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        }

        if config:
            checkpoint["config"] = config

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")
