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
        species_list: list[str],
        rank: int = 0,
        mode: Literal["single", "multi", "multi_all_heads", "multi_cross_species"] = "single",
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

        # check if species_list length matches mode
        if not isinstance(species_list, list):
            msg = "species_list must be a list of species names."
            logger.error(msg)
            raise ValueError(msg)
        # check if list is not empty
        if len(species_list) == 0:
            msg = "species_list must contain at least one species."
            logger.error(msg)
            raise ValueError(msg)
        # check if elements are strings
        if not all(isinstance(specie, str) for specie in species_list):
            msg = "All elements in species_list must be strings."
            logger.error(msg)
            raise ValueError(msg)
        # check species_list length for single mode
        if mode == "single" and len(species_list) != 1:
            msg = "For 'single' mode, species_list must contain exactly one species."
            logger.error(msg)
            raise ValueError(msg)

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.rank = rank
        self.mode = mode
        self.species_list = species_list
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
        # if loader empty, raise working and do nothing
        if len(loader) == 0:
            msg = "DataLoader is empty. Cannot train epoch."
            logger.warning(msg)
            raise ValueError(msg)

        self.model.train()

        metrics = MetricsAccumulator(keys=self.species_list)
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
                    batch_idx=batch_idx,
                    total_batches=len(loader),
                    epoch=epoch,
                    metrics=metrics,
                    batch_time=time.time() - batch_start,
                    current_batch_size=current_batch_size,
                    wandb_run=wandb_run,
                    rank=self.rank,
                    global_step=global_step,
                    current_lr=self.optimizer.param_groups[0]["lr"] if self.optimizer else None,
                )

        # Epoch summary
        epoch_time = time.time() - epoch_start
        log_epoch(
            epoch=epoch,
            metrics=metrics,
            epoch_time=epoch_time,
            phase="train",
            wandb_run=wandb_run,
            rank=self.rank,
            log_per_celltype=True,
            celltype_names=self.model.target_names,
        )

        # Return average loss
        metrics_dict = metrics.get_metrics(aggregation="overall")
        if isinstance(metrics_dict, dict):
            avg_loss = sum(v["loss"] for v in metrics_dict.values()) / len(metrics_dict)
            return avg_loss, global_step
        else:
            msg = "Expected metrics_dict to be a dict when computing average loss."
            logger.error(msg)
            raise ValueError(msg)

    def _process_batch(self, batch_data, metrics):
        """Helper method to process batch - keeps code DRY for AMP."""
        current_batch_size = 0

        if self.mode == "single":
            loss, output, target, mask = process_single_batch(batch_data, self.model, self.loss_fn, self.device)
            current_batch_size = batch_data["seq"].size(0)
            metrics.update(key=self.species_list[0], loss=loss.item(), pred=output, target=target, mask=mask)

        elif self.mode == "multi":
            specie_losses, outputs, targets, masks = process_multi_batch(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(
                    key=specie,
                    loss=specie_loss.item(),
                    pred=outputs[specie],
                    target=targets[specie],
                    mask=masks[specie],
                )
                current_batch_size += batch_size

            loss = aggregate_multispecie_losses(specie_losses, strategy="mean")

        elif self.mode == "multi_all_heads":
            specie_losses, outputs, targets, masks = process_multi_batch_all_heads(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                batch_size = batch_data[specie]["seq"].size(0)
                metrics.update(
                    key=specie,
                    loss=specie_loss.item(),
                    pred=outputs[specie],
                    target=targets[specie],
                    mask=masks[specie],
                )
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

        metrics = MetricsAccumulator(keys=self.species_list)
        val_start = time.time()

        for batch_data in loader:
            if self.use_amp:
                with autocast("cuda"):
                    self._process_batch_val(batch_data, metrics)
            else:
                self._process_batch_val(batch_data, metrics)

        # Log validation summary
        val_time = time.time() - val_start
        log_epoch(
            epoch=epoch,
            metrics=metrics,
            epoch_time=val_time,
            phase="val",
            wandb_run=wandb_run,
            rank=self.rank,
            log_per_celltype=True,
            celltype_names=self.model.target_names,
        )

        # Return average loss
        metrics_dict = metrics.get_metrics(aggregation="overall")
        if isinstance(metrics_dict, dict):
            avg_loss = sum(v["loss"] for v in metrics_dict.values()) / len(metrics_dict)
            return avg_loss
        else:
            msg = "Expected metrics_dict to be a dict when computing average loss."
            logger.error(msg)
            raise ValueError(msg)

    def _process_batch_val(self, batch_data, metrics):
        """Helper method for validation batch processing."""
        if self.mode == "single":
            loss, output, target, mask = process_single_batch(batch_data, self.model, self.loss_fn, self.device)
            metrics.update(key=self.species_list[0], loss=loss.item(), pred=output, target=target, mask=mask)

        elif self.mode == "multi":
            specie_losses, outputs, targets, masks = process_multi_batch(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                metrics.update(
                    key=specie,
                    loss=specie_loss.item(),
                    pred=outputs[specie],
                    target=targets[specie],
                    mask=masks[specie],
                )

        elif self.mode == "multi_all_heads":
            specie_losses, outputs, targets, masks = process_multi_batch_all_heads(
                batch_data,
                self.model,
                self.loss_fn,
                self.device,
                self.species_list,
            )

            for specie, specie_loss in specie_losses.items():
                metrics.update(
                    key=specie,
                    loss=specie_loss.item(),
                    pred=outputs[specie],
                    target=targets[specie],
                    mask=masks[specie],
                )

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
        global_step: int = 0,
        best_val_loss: float = float("inf"),
        best_epoch: int = -1,
        epochs_without_improvement: int = 0,
        wandb_run_id: str | None = None,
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
        global_step : int, optional
            The global training step count.
        best_val_loss : float, optional
            The best validation loss achieved so far.
        best_epoch : int, optional
            The epoch at which the best validation loss was achieved.
        epochs_without_improvement : int, optional
            Number of epochs without improvement for early stopping.
        wandb_run_id : str, optional
            The W&B run ID for continuing the same run when resuming.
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
            "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "wandb_run_id": wandb_run_id,
            "config": config,
        }

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"{'Best checkpoint' if is_best else 'Checkpoint'} saved: {checkpoint_path}")

    def load_checkpoint(
        self,
        checkpoint_path: Path,
        map_location: torch.device | None = None,
        strict: bool = True,
    ) -> dict:
        """
        Load a checkpoint and restore model, optimizer, and training state.

        Parameters
        ----------
        checkpoint_path : Path
            Path to the checkpoint file to load.
        map_location : torch.device, optional
            Device to map tensors to. If None, uses self.device.
        strict : bool, optional
            Whether to strictly enforce that the keys in state_dict match the keys
            returned by the model's state_dict() function.

        Returns
        -------
        dict
            Dictionary containing the loaded training state including epoch, losses,
            global_step, etc. Use this to restore training loop state.

        Notes
        -----
        This method loads the model weights, optimizer state, scheduler state (if present),
        and scaler state (if using mixed precision) from the checkpoint.
        """
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if map_location is None:
            map_location = self.device

        logger.info(f"Loading checkpoint from: {checkpoint_path}")

        try:
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            raise

        # Load model state
        if self.is_distributed:
            # For DDP, load into the underlying module
            self.model.module.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=strict)

        # Load optimizer state
        if "optimizer_state_dict" in checkpoint and checkpoint["optimizer_state_dict"] is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                logger.info("Optimizer state loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load optimizer state: {e}")
                logger.warning("Continuing with fresh optimizer state")

        # Load scheduler state
        if (
            self.scheduler is not None
            and "scheduler_state_dict" in checkpoint
            and checkpoint["scheduler_state_dict"] is not None
        ):
            try:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                logger.info("Scheduler state loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load scheduler state: {e}")
                logger.warning("Continuing with fresh scheduler state")

        # Load scaler state for mixed precision
        if (
            self.scaler is not None
            and "scaler_state_dict" in checkpoint
            and checkpoint["scaler_state_dict"] is not None
        ):
            try:
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
                logger.info("Mixed precision scaler state loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load scaler state: {e}")
                logger.warning("Continuing with fresh scaler state")

        # Extract training state for caller to use
        training_state = {
            "epoch": checkpoint.get("epoch", 0),
            "train_loss": checkpoint.get("train_loss", float("inf")),
            "val_loss": checkpoint.get("val_loss", float("inf")),
            "global_step": checkpoint.get("global_step", 0),
            "best_val_loss": checkpoint.get("best_val_loss", float("inf")),
            "best_epoch": checkpoint.get("best_epoch", -1),
            "epochs_without_improvement": checkpoint.get("epochs_without_improvement", 0),
            "wandb_run_id": checkpoint.get("wandb_run_id", None),
            "config": checkpoint.get("config", {}),
        }

        logger.info("Checkpoint loaded successfully:")
        logger.info(f"  Epoch: {training_state['epoch']}")
        logger.info(f"  Train Loss: {training_state['train_loss']:.6f}")
        logger.info(f"  Val Loss: {training_state['val_loss']:.6f}")
        logger.info(f"  Global Step: {training_state['global_step']}")
        logger.info(f"  Best Val Loss: {training_state['best_val_loss']:.6f} (epoch {training_state['best_epoch']})")

        return training_state
