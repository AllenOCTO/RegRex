"""
Main training script using PyTorch Lightning and Hydra.

This module provides a modular training pipeline that supports both training from scratch
and finetuning pretrained models. The mode is determined automatically by the presence of
a ``finetuning`` section in the config:

* **Training from scratch** (default): uses ``conf/config_train.yaml``. Models are
  instantiated via a factory function referenced by ``_target_`` in the model config.
* **Finetuning**: pass ``--config-name config_finetune`` (or any config with a
  ``finetuning`` section). The pretrained model is loaded, an adapter head is applied,
  and parameter groups are selectively frozen according to the config.

To add a new model for training from scratch:

1. Create a factory function (e.g., ``create_my_model(target_names, ...)``)
2. Create a config file in ``conf/model/my_model.yaml`` with ``_target_:`` pointing to the factory
3. Use it: ``uv run python enhancerdesigner/train.py model=my_model``

To finetune a pretrained model::

    uv run python enhancerdesigner/train.py --config-name config_finetune
    uv run python enhancerdesigner/train.py --config-name config_finetune_borzoi
"""

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, ListConfig, OmegaConf

from enhancerdesigner.models.lightning_module import BaseLightningModule
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

latin_to_common = {"Homo_sapiens": "human", "Callithrix_jacchus": "marmoset", "Macaca_mulatta": "macaque"}


def species_str(species: str | list[str]) -> str:
    """Convert species identifiers to a sorted, underscore-joined common-name string.

    Args:
        species: Latin or common species name, or list thereof.

    Returns:
        Common-name string, e.g. ``"human_macaque"``.
    """
    if isinstance(species, list | ListConfig):
        return "_".join(sorted(latin_to_common.get(s, s) for s in species))

    return latin_to_common.get(species, species)


OmegaConf.register_new_resolver("species_str", species_str)


@hydra.main(version_base=None, config_path="../conf", config_name="config_train")
def main(cfg: DictConfig):
    """Main entry point for training and finetuning."""

    is_finetuning = cfg.get("finetuning") is not None

    hydra_cfg = HydraConfig.get()
    # The "model" defaults key is only present in training configs, not finetuning ones.
    model_choice = hydra_cfg.runtime.choices.get("model") if not is_finetuning else None

    # Print config for debugging
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # if cfg.matmul not none sets matmul precision
    if cfg.matmul_precision is not None:
        hydra.utils.instantiate(cfg.matmul_precision)

    # Set seed for reproducibility
    L.seed_everything(cfg.seed, workers=True)

    # Instantiate datamodule
    logger.info("Initializing data module...")
    datamodule = hydra.utils.instantiate(cfg.data)

    # Setup data to get target_names for model initialization
    datamodule.setup(stage="train")
    target_names = datamodule.train_dataset.celltype_names

    # Use target_names from model config if explicitly set (training only)
    if not is_finetuning and cfg.model.get("target_names") is not None:
        target_names = cfg.model.target_names
        logger.info(f"Using target_names from model config ({len(target_names)} tracks)")
    else:
        logger.info(f"Using target_names from data module ({len(target_names)} tracks)")

    if is_finetuning:
        logger.info(
            f"Finetuning for {len(target_names)} tracks: "
            f"{target_names[:5]}{'...' if len(target_names) > 5 else ''}"
        )
        logger.info("Initializing model for finetuning...")
        logger.info("Finetuning configuration:")
        if "pretrained_model" in cfg.finetuning:
            pretrained_cfg = cfg.finetuning.pretrained_model
            if "model_name" in pretrained_cfg:
                logger.info(f"  Pretrained model: {pretrained_cfg.model_name}")
            elif "checkpoint_path" in pretrained_cfg:
                logger.info(f"  Checkpoint: {pretrained_cfg.checkpoint_path}")
        if "adapter" in cfg.finetuning:
            logger.info(f"  Adapter type: {cfg.finetuning.adapter.get('model_type', 'generic')}")
        if "freezing" in cfg.finetuning:
            if "freeze_groups" in cfg.finetuning.freezing:
                logger.info(f"  Freeze groups: {cfg.finetuning.freezing.freeze_groups}")
            elif "unfreeze_groups" in cfg.finetuning.freezing:
                logger.info(f"  Unfreeze groups: {cfg.finetuning.freezing.unfreeze_groups}")
        model_config = cfg.get("model_config", {})
    else:
        logger.info(f"Initializing {model_choice} model in {cfg.mode} mode...")
        model_config = cfg.model

    model = BaseLightningModule(
        mode=cfg.mode,
        species=cfg.data.species,
        target_names=target_names,
        model_config=model_config,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
        train_metrics_config=cfg.metrics.train_metrics,
        val_metrics_config=cfg.metrics.val_metrics,
        finetuning_config=cfg.get("finetuning"),
    )

    # Instantiate callbacks
    logger.info("Setting up callbacks...")
    callbacks = []
    if "callbacks" in cfg:
        for callback_name, callback_cfg in cfg.callbacks.items():
            if callback_cfg is not None:  # Allow disabling callbacks with null
                callbacks.append(hydra.utils.instantiate(callback_cfg))
                logger.info(f"  Added callback: {callback_name}")

    # Instantiate logger
    lightning_logger = None
    if cfg.get("logger"):
        logger.info("Setting up logger...")
        lightning_logger = hydra.utils.instantiate(cfg.logger)

        # Log hyperparameters
        if lightning_logger:
            lightning_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    # Instantiate trainer
    logger.info("Initializing trainer...")
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=lightning_logger,
    )

    # Log configuration summary
    logger.info(f"{'Finetuning' if is_finetuning else 'Training'} configuration:")
    logger.info(f"  Max epochs: {trainer.max_epochs}")
    logger.info(f"  Devices: {trainer.num_devices}")
    logger.info(f"  Accelerator: {trainer.accelerator}")
    logger.info(f"  Precision: {trainer.precision}")
    if cfg.matmul_precision is not None:
        logger.info(f"  Matmul precision: {cfg.matmul_precision}")
    logger.info(f"  Gradient clip: {trainer.gradient_clip_val}")
    logger.info(f"  Seed: {cfg.seed}")
    logger.info(f"  Learning rate: {cfg.learning_rate}")
    logger.info(f"  Batch size: {cfg.data.batch_size}")

    # Log dataset sizes
    logger.info("Dataset sizes:")
    if datamodule.train_dataset is not None:
        logger.info(f"  Train dataset size: {len(datamodule.train_dataset)}")
    if datamodule.val_dataset is not None:
        logger.info(f"  Validation dataset size: {len(datamodule.val_dataset)}")
    if datamodule.test_dataset is not None:
        logger.info(f"  Test dataset size: {len(datamodule.test_dataset)}")

    # Fit
    logger.info(f"Starting {'finetuning' if is_finetuning else 'training'}...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.get("resume_from_checkpoint", None),
    )

    # Test on best model if test dataset exists
    if hasattr(datamodule, "test_dataloader") and datamodule.test_dataloader() is not None:
        logger.info("Running test...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")

    logger.info(f"{'Finetuning' if is_finetuning else 'Training'} complete!")

    # Log final checkpoint paths
    if trainer.checkpoint_callback:
        logger.info(f"Best model checkpoint: {trainer.checkpoint_callback.best_model_path}")
        logger.info(f"Last checkpoint: {trainer.checkpoint_callback.last_model_path}")


if __name__ == "__main__":
    main()
