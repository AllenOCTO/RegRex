"""
Lightning module for finetuning pretrained Enformer models.

Uses HeadAdapterWrapper from enformer_pytorch.finetune to add new prediction heads
while optionally freezing the pretrained backbone.

.. deprecated::
    :class:`EnformerFinetuningModule` is deprecated and retained only for
    backward-compatible loading of legacy checkpoints.  New fine-tuning runs
    should use :class:`~enhancerdesigner.models.lightning_module.BaseLightningModule`
    with a ``finetuning_config``.

.. note::
    This module still uses inline correlation functions instead of the
    config-driven ``train_metrics`` / ``val_metrics`` system used in
    :class:`BaseLightningModule`.  A future refactor should accept
    ``train_metrics_config`` / ``val_metrics_config`` and use the same
    TorchMetrics wrappers from ``enhancerdesigner.training.metrics``.
"""

import warnings

import hydra
import lightning as L
import torch
from enformer_pytorch.finetune import HeadAdapterWrapper, freeze_all_but_last_n_layers_
from torch.optim.lr_scheduler import ReduceLROnPlateau

from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.training.batch_utils import process_finetune_batch
from enhancerdesigner.training.metrics import (
    pearson_correlation_across_batch,
    pearson_correlation_per_sequence_per_target,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerFinetuningModule(L.LightningModule):
    """
    Lightning module for finetuning pretrained Enformer models.

    .. deprecated::
        Retained only for backward-compatible loading of legacy checkpoints.
        New fine-tuning runs should use
        :class:`~enhancerdesigner.models.lightning_module.BaseLightningModule`
        with a ``finetuning_config``.

    This module:
    1. Loads a pretrained Enformer model
    2. Wraps it with HeadAdapterWrapper for new prediction tasks
    3. Optionally freezes backbone layers
    4. Handles one-hot encoding conversion for enformer_pytorch compatibility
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
                - freeze_n_layers: Number of layers from end to keep trainable (default: 2)
                - use_checkpointing: Enable gradient checkpointing (default: True)
                - post_transformer_embed: Use embeddings after transformer (default: False)
            optimizer_config: Hydra config for optimizer
            scheduler_config: Hydra config for learning rate scheduler
            loss_fn_config: Hydra config for loss function
            learning_rate: Learning rate
            mode: Training mode ("single-species" or "multi-species")
            species: Species name(s) for the dataset
        """
        warnings.warn(
            "EnformerFinetuningModule is deprecated and will be removed in a future release. "
            "Use BaseLightningModule with a finetuning_config for new fine-tuning runs. "
            "This class is retained only for loading legacy checkpoints.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__()
        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.target_names = target_names
        self.mode = mode
        self.species = species if isinstance(species, list) else [species]
        num_tracks = len(target_names)

        # Extract model config parameters
        pretrained_model_name = model_config.get("pretrained_model_name", "EleutherAI/enformer-official-rough")
        freeze_n_layers = model_config.get("freeze_n_layers", 2)
        use_checkpointing = model_config.get("use_checkpointing", True)
        post_transformer_embed = model_config.get("post_transformer_embed", False)

        logger.info(f"Loading pretrained model: {pretrained_model_name}")

        # Load pretrained Enformer
        enformer_wrapper = EnformerWrapper.from_pretrained(
            model_name=pretrained_model_name,
            use_tf_gamma=True,
        )

        # Enable checkpointing if requested
        if use_checkpointing and hasattr(enformer_wrapper.model, "use_checkpointing"):
            enformer_wrapper.model.use_checkpointing = True
            logger.info("Enabled gradient checkpointing")

        # Freeze layers
        if freeze_n_layers > 0:
            logger.info(f"Freezing all but last {freeze_n_layers} layers of Enformer backbone")
            freeze_all_but_last_n_layers_(enformer_wrapper.model, n=freeze_n_layers)
        else:
            logger.info("All layers will be trainable (no freezing)")

        # Wrap with HeadAdapterWrapper
        logger.info(f"Creating HeadAdapterWrapper with {num_tracks} output tracks")
        self.model = HeadAdapterWrapper(
            enformer=enformer_wrapper.model,
            num_tracks=num_tracks,
            post_transformer_embed=post_transformer_embed,
        )

        # Store configs for later instantiation
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

        # Instantiate loss function
        self.loss_fn = hydra.utils.instantiate(loss_fn_config)

        logger.info(f"Finetuning module initialized with {num_tracks} tracks")

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing for interpretability tools (e.g., DeepLIFT/SHAP).

        Gradient checkpointing is incompatible with attribution methods that require
        multiple backward passes through the same activations.
        """
        if hasattr(self.model, "enformer"):
            enformer = self.model.enformer
            if hasattr(enformer, "use_checkpointing"):
                enformer.use_checkpointing = False
                logger.info("Disabled use_checkpointing on Enformer")
            if hasattr(enformer, "_trunk") and hasattr(enformer._trunk, "_transformer"):
                for block in enformer._trunk._transformer:
                    if hasattr(block, "use_checkpointing"):
                        block.use_checkpointing = False
        logger.info("Gradient checkpointing disabled on EnformerFinetuningModule")

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Forward pass through the adapter-wrapped Enformer.

        Args:
            seq: Input sequence tensor.

        Returns:
            Model predictions ``(B, T, C)``.
        """
        return self.model(seq)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Run one training step with inline correlation logging.

        Returns:
            Scalar training loss.
        """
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
            corr = pearson_correlation_per_sequence_per_target(output, target, mask)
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

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        """Run one validation step with inline correlation logging.

        Returns:
            Scalar validation loss.
        """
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
            corr = pearson_correlation_per_sequence_per_target(output, target, mask)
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

    def configure_optimizers(self) -> dict:  # type: ignore[override]
        """Build optimizer and LR scheduler from Hydra configs.

        Returns:
            Dict with ``"optimizer"`` and ``"lr_scheduler"`` entries.
        """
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
