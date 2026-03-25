"""
Lightning module for finetuning pretrained Borzoi models.

Uses BorzoiAdapter from enhancerdesigner.models.head_adapters to add new prediction heads
while optionally freezing the pretrained backbone.

.. note::
    This module still uses inline correlation functions instead of the
    config-driven ``train_metrics`` / ``val_metrics`` system used in
    :class:`BaseLightningModule`.  A future refactor should accept
    ``train_metrics_config`` / ``val_metrics_config`` and use the same
    TorchMetrics wrappers from ``enhancerdesigner.training.metrics``.
"""

import hydra
import lightning as L
from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.models.borzoi import BorzoiWrapper
from enhancerdesigner.models.head_adapters import BorzoiAdapter
from enhancerdesigner.training.batch_utils import process_finetune_batch
from enhancerdesigner.training.metrics import (
    pearson_correlation_across_batch,
    pearson_correlation_per_sample_per_celltype,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def freeze_all_but_last_n_transformer_layers_(model, n: int = 2):
    """
    Freeze all transformer layers except the last n layers in a Borzoi model.
    
    Args:
        model: Borzoi model instance
        n: Number of transformer layers from the end to keep trainable
    """
    if not hasattr(model, "_transformer"):
        logger.warning("Model does not have _transformer attribute, skipping layer freezing")
        return
    
    transformer = model._transformer
    if not hasattr(transformer, "layers"):
        logger.warning("Transformer does not have layers attribute, skipping layer freezing")
        return
    
    total_layers = len(transformer.layers)
    freeze_until = max(0, total_layers - n)
    
    # Freeze all layers up to freeze_until
    for i, layer in enumerate(transformer.layers):
        if i < freeze_until:
            for param in layer.parameters():
                param.requires_grad = False
            logger.debug(f"Frozen transformer layer {i}")
        else:
            logger.debug(f"Keeping transformer layer {i} trainable")
    
    logger.info(f"Frozen {freeze_until} out of {total_layers} transformer layers (keeping last {n} trainable)")


class BorzoiFinetuningModule(L.LightningModule):
    """
    Lightning module for finetuning pretrained Borzoi models.

    This module:
    1. Loads a pretrained Borzoi model
    2. Wraps it with BorzoiAdapter for new prediction tasks
    3. Optionally freezes backbone layers
    4. Handles channels-first/channels-last conversion for borzoi_pytorch compatibility
    """

    def __init__(
        self,
        target_names: list[str],
        model_config: dict,
        optimizer_config: dict,
        scheduler_config: dict,
        loss_fn_config: dict,
        learning_rate: float,
        mode: str,
        species: str | list[str],
    ):
        """
        Initialize finetuning module.

        Args:
            target_names: List of target/celltype names for logging
            model_config: Model configuration dict with keys:
                - pretrained_model_name: HuggingFace model name or path
                - freeze_n_layers: Number of transformer layers from end to keep trainable (default: 2)
                - use_checkpointing: Enable gradient checkpointing (default: True)
                - freeze_backbone: Freeze entire backbone including conv tower (default: True)
            optimizer_config: Hydra config for optimizer
            scheduler_config: Hydra config for learning rate scheduler
            loss_fn_config: Hydra config for loss function
            learning_rate: Learning rate
            mode: Training mode ("single-species" or "multi-species")
            species: Species name(s) for the dataset
        """
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.target_names = target_names
        self.mode = mode
        self.species = species if isinstance(species, list) else [species]
        num_tracks = len(target_names)

        # Extract model config parameters
        pretrained_model_name = model_config.get("pretrained_model_name", "johahi/borzoi-replicate-0")
        freeze_n_layers = model_config.get("freeze_n_layers", 2)
        use_checkpointing = model_config.get("use_checkpointing", True)
        freeze_backbone = model_config.get("freeze_backbone", True)

        logger.info(f"Loading pretrained model: {pretrained_model_name}")

        # Load pretrained Borzoi
        borzoi_wrapper = BorzoiWrapper.from_pretrained(
            model_name=pretrained_model_name,
        )

        # Enable checkpointing if requested
        if use_checkpointing and hasattr(borzoi_wrapper.model, "use_checkpointing"):
            borzoi_wrapper.model.use_checkpointing = True
            logger.info("Enabled gradient checkpointing")

        # Determine which species to use
        # For single-species finetuning, use the first species
        finetune_species = self.species[0] if len(self.species) == 1 else "human"
        logger.info(f"Finetuning for species: {finetune_species}")

        # Freeze layers before creating adapter
        if freeze_backbone:
            if freeze_n_layers > 0:
                logger.info(f"Freezing all but last {freeze_n_layers} transformer layers of Borzoi backbone")
                freeze_all_but_last_n_transformer_layers_(borzoi_wrapper.model, n=freeze_n_layers)
            else:
                logger.info("freeze_n_layers=0: freezing entire backbone")
                for param in borzoi_wrapper.model.parameters():
                    param.requires_grad = False
        else:
            logger.info("All layers will be trainable (no freezing)")

        # Wrap with BorzoiAdapter
        logger.info(f"Creating BorzoiAdapter with {num_tracks} output tracks")
        self.model = BorzoiAdapter(
            model=borzoi_wrapper,
            num_tracks=num_tracks,
            species=finetune_species,
            freeze_backbone=False,  # We already handled freezing above
        )

        # Store configs for later instantiation
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

        logger.info(f"Finetuning module initialized with {num_tracks} tracks for species '{finetune_species}'")

    def forward(self, seq):
        """Forward pass - handled by batch processing utilities."""
        return self.model(seq)

    def training_step(self, batch, batch_idx):
        loss, output, target, mask = process_finetune_batch(batch, self.model, self.loss_fn, self.device)
        self.log("train__loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)

        # Choose correlation metric based on output shape
        is_scalar_output = output.shape[1] == 1

        if is_scalar_output:
            # Correlation across batch: [C]
            # Note: sync_dist=False because correlation values should not be averaged across GPUs
            corr = pearson_correlation_across_batch(output, target, mask)
            for i, celltype_name in enumerate(self.target_names):
                self.log(f"train__corr__{celltype_name}", corr[i], prog_bar=False, sync_dist=False)
        else:
            # Correlation per sample: [B, C]
            corr = pearson_correlation_per_sample_per_celltype(output, target, mask)
            for i, celltype_name in enumerate(self.target_names):
                self.log(f"train__corr__{celltype_name}", corr[:, i].mean(), prog_bar=False, sync_dist=True)

        self.log(
            "train__corr",
            corr.mean(),
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=False if is_scalar_output else True,  # Don't average correlations for scalar outputs
        )

        return loss

    def validation_step(self, batch, batch_idx):
        loss, output, target, mask = process_finetune_batch(batch, self.model, self.loss_fn, self.device)
        self.log("val__loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

        # Choose correlation metric based on output shape
        is_scalar_output = output.shape[1] == 1

        if is_scalar_output:
            # Correlation across batch: [C]
            # Note: sync_dist=False because correlation values should not be averaged across GPUs
            corr = pearson_correlation_across_batch(output, target, mask)
            for i, celltype_name in enumerate(self.target_names):
                self.log(
                    f"val__corr__{celltype_name}",
                    corr[i],
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,  # Don't average correlations across GPUs
                )
        else:
            # Correlation per sample: [B, C]
            corr = pearson_correlation_per_sample_per_celltype(output, target, mask)
            for i, celltype_name in enumerate(self.target_names):
                self.log(
                    f"val__corr__{celltype_name}",
                    corr[:, i].mean(),
                    prog_bar=False,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )

        self.log("val__corr", corr.mean(), prog_bar=True, on_epoch=True, sync_dist=False if is_scalar_output else True)

        return loss

    def configure_optimizers(self):
        # Replace the learning rate with the one set to be updated with lr_finder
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
