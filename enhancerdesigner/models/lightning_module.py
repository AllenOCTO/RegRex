"""
Base Lightning module for all sequence-to-function models.

Extracts the shared training / validation / optimizer logic that was
previously copy-pasted across EnformerLightningModule, DilatedCNNLightningModule,
and EnformerFinetuningModule.
"""

import copy
from typing import Literal

import hydra
import lightning as L
import torch
from omegaconf import ListConfig
from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.models.dilated_cnn import create_dilated_cnn
from enhancerdesigner.models.enformer import create_model as create_enformer
from enhancerdesigner.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from enhancerdesigner.training.metrics import pearson_correlation_per_sample_per_celltype
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class BaseLightningModule(L.LightningModule):
    """
    Shared Lightning module for training any sequence-to-function model.

    Handles single-species and multi-species modes.
    The underlying ``nn.Module`` is built via a factory keyed on
    ``model_name`` (``'enformer'`` | ``'dilated_cnn'``).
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
        model_name: str = "enformer",
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.mode = mode
        self.species = species if isinstance(species, (list, ListConfig)) else [species]

        # Build the underlying model
        self.model = self._build_model(model_name, self.species, target_names, model_config)

        # Copy configs so Hydra doesn't mutate them later
        self.optimizer_config = copy.deepcopy(optimizer_config)
        self.scheduler_config = copy.deepcopy(scheduler_config)

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

    # ------------------------------------------------------------------
    # Model factory
    # ------------------------------------------------------------------

    @staticmethod
    def _build_model(
        model_name: str,
        species_list: list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: dict,
    ):
        """Dispatch to the right model constructor."""
        if model_name == "enformer":
            return create_enformer(
                species_list=species_list,
                target_names=target_names,
                **model_config,
            )
        elif model_name == "dilated_cnn":
            return create_dilated_cnn(
                target_names=target_names,
                **model_config,
            )
        else:
            raise ValueError(f"Unknown model_name: {model_name!r}. Supported: 'enformer', 'dilated_cnn'.")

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
