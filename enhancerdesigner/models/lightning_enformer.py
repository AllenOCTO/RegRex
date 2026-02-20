from typing import Literal

import hydra
import lightning as L
from omegaconf import ListConfig
from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.models.enformer import create_enformer
from enhancerdesigner.training.batch_utils import (
    process_multi_batch,
    process_single_batch,
)
from enhancerdesigner.training.metrics import pearson_correlation_per_sample_per_celltype
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerLightningModule(L.LightningModule):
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
        self.species = species if isinstance(species, list | ListConfig) else [species]

        # Create the model
        self.model = create_enformer(species_list=self.species, target_names=target_names, **model_config)

        # Store configs for later instantiation
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

    def forward(self, seq):
        return self.model(seq)

    def training_step(self, batch, batch_idx):
        if self.mode == "single-species":
            loss, output, target, mask = process_single_batch(batch, self.model, self.loss_fn, self.device)
            self.log("train__loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)

            # Calculate correlation
            corr = pearson_correlation_per_sample_per_celltype(output, target, mask)
            if isinstance(self.model.target_names, list):
                for i, celltype_name in enumerate(self.model.target_names):
                    self.log(f"train__corr__{celltype_name}", corr[:, i].mean(), prog_bar=False, sync_dist=True)
            self.log(
                "train__corr",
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
            total_loss = 0.0
            for species, loss in losses.items():
                self.log(f"train__loss__{species}", loss, prog_bar=False, on_step=True, on_epoch=True, sync_dist=True)
                total_loss = total_loss + loss  # type: ignore[assignment]

                # Only log per-celltype correlations if we have target names
                if isinstance(self.model.target_names, dict) and species in self.model.target_names:
                    corr = pearson_correlation_per_sample_per_celltype(
                        outputs[species], targets[species], masks[species]
                    )
                    # Log per-celltype correlation
                    for i, celltype_name in enumerate(self.model.target_names[species]):
                        self.log(
                            f"train__corr__{species}__{celltype_name}",
                            corr[:, i].mean(),
                            prog_bar=False,
                            sync_dist=True,
                            on_step=True,
                            on_epoch=True,
                        )
                    self.log(
                        f"train__corr__{species}",
                        corr.mean(),
                        prog_bar=True,
                        on_step=True,
                        on_epoch=True,
                        sync_dist=True,
                    )

            avg_loss = total_loss / len(losses)
            self.log("train__loss", avg_loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            return avg_loss

        elif self.mode == "cross-species":
            # process_cross_species_batch...
            msg = "Cross-species training not yet implemented in LightningModule."
            logger.error(msg)
            raise NotImplementedError(msg)

    def validation_step(self, batch, batch_idx):
        if self.mode == "single-species":
            loss, output, target, mask = process_single_batch(batch, self.model, self.loss_fn, self.device)
            self.log("val__loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

            # Calculate correlation
            corr = pearson_correlation_per_sample_per_celltype(output, target, mask)
            if isinstance(self.model.target_names, list):
                for i, celltype_name in enumerate(self.model.target_names):
                    self.log(
                        f"val__corr__{celltype_name}",
                        corr[:, i].mean(),
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                    )
            self.log("val__corr", corr.mean(), prog_bar=True, on_epoch=True, sync_dist=True)

            return loss

        elif self.mode == "multi-species":
            losses, outputs, targets, masks = process_multi_batch(
                batch, self.model, self.loss_fn, self.device, self.species
            )

            # Log per-species metrics
            total_loss = 0.0
            for species, loss in losses.items():
                self.log(f"val__loss__{species}", loss, sync_dist=True, on_epoch=True, prog_bar=True)
                total_loss = total_loss + loss  # type: ignore[assignment]

                # Only log per-celltype correlations if we have target names
                if isinstance(self.model.target_names, dict) and species in self.model.target_names:
                    corr = pearson_correlation_per_sample_per_celltype(
                        outputs[species], targets[species], masks[species]
                    )
                    # Log per-celltype correlation
                    for i, celltype_name in enumerate(self.model.target_names[species]):
                        self.log(
                            f"val__corr__{species}__{celltype_name}",
                            corr[:, i].mean(),
                            prog_bar=False,
                            on_step=False,
                            on_epoch=True,
                            sync_dist=True,
                        )
                    self.log(f"val__corr__{species}", corr.mean(), prog_bar=True, on_epoch=True, sync_dist=True)
            avg_loss = total_loss / len(losses)
            self.log("val__loss", avg_loss, prog_bar=True, on_epoch=True, sync_dist=True)
            return avg_loss

        elif self.mode == "cross_species":
            # process_cross_species_batch...
            msg = "Cross-species training not yet implemented in LightningModule."
            logger.error(msg)
            raise NotImplementedError(msg)

    def configure_optimizers(self):
        # replace the learning rate with the one set to be updated with lr_finder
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
