from typing import Literal

import hydra
from omegaconf import ListConfig

import lightning as L

from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.models.dilated_cnn import DilatedCNN, DilatedCNNConfig

from enhancerdesigner.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from enhancerdesigner.training.metrics import pearson_correlation_per_sample_per_celltype
from enhancerdesigner.utils.logger import setup_logger


logger = setup_logger(__name__)


class DilatedCNNLightningModule(L.LightningModule):
    def __init__(
        self,
        mode: Literal["single-species", "multi-species", "cross-species"],
        species: str | list[str],
        target_names: list[str] | dict[str, list[str]],
        model_config: DilatedCNNConfig,
        optimizer_config: dict,
        scheduler_config: dict,
        loss_fn_config: dict,
        learning_rate: float,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate

        self.mode = mode
        self.species = species if isinstance(
            species, list | ListConfig) else [species]

        # Create the model
        self.model = DilatedCNN(model_config)

        # Store configs for later instantiation
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

    def forward(self, seq):
        return self.model(seq)

    # TODO
    # this is taken from lightning_enformer.py (copy-pasted)
    # we should consider adding a base class for shared functionality
    # if we add more models
    def configure_optimizers(self):
        # replace the learning rate with the one set to be updated with lr_finder
        self.optimizer_config.lr = self.learning_rate
        optimizer = hydra.utils.instantiate(
            self.optimizer_config, params=self.parameters())

        scheduler = hydra.utils.instantiate(
            self.scheduler_config, optimizer=optimizer)

        if isinstance(scheduler, ReduceLROnPlateau):
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        else:
            # For step-based schedulers like the warmup or cosine annealing
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1,
                },
            }

    # taken directly from lightning_enformer.py (copy-pasted)
    def training_step(self, batch, batch_idx):
        if self.mode == "single-species":
            loss, output, target, mask = process_single_batch(
                batch, self.model, self.loss_fn, self.device)
            self.log("train/loss", loss, prog_bar=True,
                     on_step=True, on_epoch=True, sync_dist=True)

            # Calculate correlation
            corr = pearson_correlation_per_sample_per_celltype(
                output, target, mask)
            for i, celltype_name in enumerate(self.model.target_names):
                self.log(f"train/corr/{celltype_name}",
                         corr[:, i].mean(), prog_bar=False, sync_dist=True)
            self.log(
                "train/corr",
                corr.mean(),
                prog_bar=True,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

            return loss

        elif self.mode == "multi-species":
            losses, outputs, targets, masks = process_multi_batch(
                batch, self.model, self.loss_fn, self.device, self.species
            )

            # Log per-species metrics
            total_loss = 0
            for species, loss in losses.items():
                self.log(f"train/loss/{species}", loss, prog_bar=False,
                         on_step=True, on_epoch=True, sync_dist=True)
                total_loss += loss

                corr = pearson_correlation_per_sample_per_celltype(
                    outputs[species], targets[species], masks[species])
                # Log per-celltype correlation
                for i, celltype_name in enumerate(self.model.target_names[species]):
                    self.log(
                        f"train/corr/{species}/{celltype_name}",
                        corr[:, i].mean(),
                        prog_bar=False,
                        sync_dist=True,
                        on_step=True,
                        on_epoch=True,
                    )
                self.log(
                    f"train/corr/{species}", corr.mean(), prog_bar=True, on_step=True, on_epoch=True, sync_dist=True
                )

            avg_loss = total_loss / len(losses)
            self.log("train/loss", avg_loss, prog_bar=True,
                     on_step=True, on_epoch=True, sync_dist=True)
            return avg_loss

        elif self.mode == "cross-species":
            # process_cross_species_batch...
            msg = "Cross-species training not yet implemented in LightningModule."
            logger.error(msg)
            raise NotImplementedError(msg)

    # taken directly from lightning_enformer.py (copy-pasted)
    def validation_step(self, batch, batch_idx):
        if self.mode == "single-species":
            loss, output, target, mask = process_single_batch(
                batch, self.model, self.loss_fn, self.device)
            self.log("val/loss", loss, prog_bar=True,
                     on_epoch=True, sync_dist=True)

            # Calculate correlation
            corr = pearson_correlation_per_sample_per_celltype(
                output, target, mask)
            for i, celltype_name in enumerate(self.model.target_names):
                self.log(
                    f"val/corr/{celltype_name}",
                    corr[:, i].mean(),
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
            self.log("val/corr", corr.mean(), prog_bar=True,
                     on_epoch=True, sync_dist=True)

            return loss

        elif self.mode == "multi-species":
            losses, outputs, targets, masks = process_multi_batch(
                batch, self.model, self.loss_fn, self.device, self.species
            )

            # Log per-species metrics
            total_loss = 0
            for species, loss in losses.items():
                self.log(f"val/loss/{species}", loss,
                         sync_dist=True, on_epoch=True, prog_bar=True)
                total_loss += loss

                corr = pearson_correlation_per_sample_per_celltype(
                    outputs[species], targets[species], masks[species])
                # Log per-celltype correlation
                for i, celltype_name in enumerate(self.model.target_names[species]):
                    self.log(
                        f"val/corr/{species}/{celltype_name}",
                        corr[:, i].mean(),
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                    )
                self.log(f"val/corr/{species}", corr.mean(),
                         prog_bar=True, on_epoch=True, sync_dist=True)
            avg_loss = total_loss / len(losses)
            self.log("val/loss", avg_loss, prog_bar=True,
                     on_epoch=True, sync_dist=True)
            return avg_loss

        elif self.mode == "cross_species":
            # process_cross_species_batch...
            msg = "Cross-species training not yet implemented in LightningModule."
            logger.error(msg)
            raise NotImplementedError(msg)
