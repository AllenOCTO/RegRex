"""
Base Lightning module for all sequence-to-function models.

All model architectures (Enformer, DilatedCNN, etc.) use this single
Lightning module.  The underlying ``nn.Module`` is built via
``hydra.utils.instantiate`` on the ``model_config`` dict, which must
contain a ``_target_`` key pointing to the model factory function.
"""

import copy
from typing import Literal

import hydra
import lightning as L
import torch
from omegaconf import ListConfig
from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from enhancerdesigner.training.metrics import (
    pearson_correlation_across_batch,
    pearson_correlation_per_sample_per_celltype,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class BaseLightningModule(L.LightningModule):
    """
    Shared Lightning module for training any sequence-to-function model.

    Handles single-species and multi-species modes.
    The underlying ``nn.Module`` is built via ``hydra.utils.instantiate``
    on the ``model_config`` dict, which must contain a ``_target_`` key
    pointing to the model factory function.
    """

    def __init__(
        self,
        mode: Literal["single-species", "multi-species", "cross-species"],
        species: str | list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
        optimizer_config: dict,
        scheduler_config: dict,
        loss_fn_config: dict,
        learning_rate: float,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.mode = mode
        self.species = species if isinstance(species, (list, ListConfig)) else [species]

        # Build the underlying model via Hydra instantiate.
        # The model_config must contain _target_ pointing to the factory.
        # target_names (and species_list for Enformer) are injected as overrides.
        # _convert_="all" ensures Hydra passes plain Python dicts/lists,
        # not OmegaConf DictConfig/ListConfig, to the factory function.
        # _recursive_=False prevents Hydra from eagerly instantiating nested
        # _target_ dicts (e.g. BatchNorm1d, Dropout configs in DilatedCNN)
        # before the factory can inject required args like num_features.
        self.model = hydra.utils.instantiate(
            model_config,
            target_names=target_names,
            species_list=self.species,
            _convert_="all",
            _recursive_=False,
        )

        # Copy configs so Hydra doesn't mutate them later
        self.optimizer_config = copy.deepcopy(optimizer_config)
        self.scheduler_config = copy.deepcopy(scheduler_config)

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, seq):
        return self.model(seq)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        if self.mode == "single-species":
            return self._single_species_step(batch, prefix="train")
        elif self.mode == "multi-species":
            return self._multi_species_step(batch, prefix="train")
        else:
            msg = f"{self.mode} training not yet implemented."
            logger.error(msg)
            raise NotImplementedError(msg)

    def validation_step(self, batch, batch_idx):
        if self.mode == "single-species":
            return self._single_species_step(batch, prefix="val")
        elif self.mode == "multi-species":
            return self._multi_species_step(batch, prefix="val")
        else:
            msg = f"{self.mode} validation not yet implemented."
            logger.error(msg)
            raise NotImplementedError(msg)

    # ------------------------------------------------------------------
    # Shared step helpers
    # ------------------------------------------------------------------

    def _single_species_step(self, batch, prefix: str):
        loss, output, target, mask = process_single_batch(batch, self.model, self.loss_fn, self.device)

        is_train = prefix == "train"
        self.log(
            f"{prefix}__loss",
            loss,
            prog_bar=True,
            on_step=is_train,
            on_epoch=True,
            sync_dist=True,
        )

        # Choose correlation metric based on output shape
        # For scalar outputs (L=1), compute correlation across batch
        # For multi-bin outputs (L>1), compute correlation per sample
        is_scalar_output = output.shape[1] == 1
        
        if is_scalar_output:
            # Correlation across batch: [C]
            # Note: sync_dist=False because correlation values should not be averaged across GPUs
            # For distributed training, each GPU computes correlation on its local batch
            corr = pearson_correlation_across_batch(output, target, mask)
            
            # Debug: log correlation computation
            if prefix == "train" and is_train:
                logger.debug(f"Scalar output correlation: {corr}, mean: {corr.mean()}")
            
            # Per-track correlation
            names = self.model.target_names
            if isinstance(names, list):
                for i, name in enumerate(names):
                    self.log(
                        f"{prefix}__corr__{name}",
                        corr[i],
                        prog_bar=False,
                        on_step=is_train,
                        on_epoch=True,
                        sync_dist=False,  # Don't average correlations across GPUs
                    )
            
            self.log(
                f"{prefix}__corr",
                corr.mean(),
                prog_bar=True,
                on_step=is_train,
                on_epoch=True,
                sync_dist=False,  # Don't average correlations across GPUs
            )
        else:
            # Correlation per sample: [B, C]
            corr = pearson_correlation_per_sample_per_celltype(output, target, mask)
            
            # Per-track correlation
            names = self.model.target_names
            if isinstance(names, list):
                for i, name in enumerate(names):
                    self.log(
                        f"{prefix}__corr__{name}",
                        corr[:, i].mean(),
                        prog_bar=False,
                        on_step=is_train,
                        on_epoch=True,
                        sync_dist=True,
                    )
            
            self.log(
                f"{prefix}__corr",
                corr.mean(),
                prog_bar=True,
                on_step=is_train,
                on_epoch=True,
                sync_dist=True,
            )
        
        return loss

    def _multi_species_step(self, batch, prefix: str):
        losses, outputs, targets, masks = process_multi_batch(
            batch, self.model, self.loss_fn, self.device, self.species
        )

        is_train = prefix == "train"
        total_loss = torch.tensor(0.0, device=self.device)
        for sp, loss_val in losses.items():
            self.log(
                f"{prefix}__loss__{sp}",
                loss_val,
                prog_bar=False,
                on_step=is_train,
                on_epoch=True,
                sync_dist=True,
            )
            total_loss = total_loss + loss_val

            # Choose correlation metric based on output shape
            is_scalar_output = outputs[sp].shape[1] == 1
            
            if is_scalar_output:
                # Correlation across batch: [C]
                # Note: sync_dist=False because correlation values should not be averaged across GPUs
                corr = pearson_correlation_across_batch(outputs[sp], targets[sp], masks[sp])
                names = (
                    self.model.target_names[sp] if isinstance(self.model.target_names, dict) else self.model.target_names
                )
                for i, name in enumerate(names):
                    self.log(
                        f"{prefix}__corr__{sp}__{name}",
                        corr[i],
                        prog_bar=False,
                        on_step=is_train,
                        on_epoch=True,
                        sync_dist=False,  # Don't average correlations across GPUs
                    )
                self.log(
                    f"{prefix}__corr__{sp}",
                    corr.mean(),
                    prog_bar=True,
                    on_step=is_train,
                    on_epoch=True,
                    sync_dist=False,  # Don't average correlations across GPUs
                )
            else:
                # Correlation per sample: [B, C]
                corr = pearson_correlation_per_sample_per_celltype(outputs[sp], targets[sp], masks[sp])
                names = (
                    self.model.target_names[sp] if isinstance(self.model.target_names, dict) else self.model.target_names
                )
                for i, name in enumerate(names):
                    self.log(
                        f"{prefix}__corr__{sp}__{name}",
                        corr[:, i].mean(),
                        prog_bar=False,
                        on_step=is_train,
                        on_epoch=True,
                        sync_dist=True,
                    )
                self.log(
                    f"{prefix}__corr__{sp}",
                    corr.mean(),
                    prog_bar=True,
                    on_step=is_train,
                    on_epoch=True,
                    sync_dist=True,
                )

        avg_loss = total_loss / len(losses)
        self.log(
            f"{prefix}__loss",
            avg_loss,
            prog_bar=True,
            on_step=is_train,
            on_epoch=True,
            sync_dist=True,
        )
        return avg_loss

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        if isinstance(self.optimizer_config, dict):
            self.optimizer_config["lr"] = self.learning_rate

        optimizer = hydra.utils.instantiate(self.optimizer_config, params=self.parameters())
        scheduler = hydra.utils.instantiate(self.scheduler_config, optimizer=optimizer)

        if isinstance(scheduler, ReduceLROnPlateau):
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val__loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
