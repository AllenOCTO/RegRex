"""
Main training script using PyTorch Lightning and Hydra.

This module provides a modular training pipeline that supports multiple model architectures.
Models are instantiated through ``BaseLightningModule`` which dispatches to the right
model constructor based on the ``model_name`` (inferred from the Hydra model config choice).

To add a new model:
1. Add a factory branch in ``BaseLightningModule._build_model``
2. Create a config file in ``conf/model/my_model.yaml``
3. Use it: ``uv run python enhancerdesigner/train.py model=my_model``
"""

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, ListConfig, OmegaConf

from enhancerdesigner.models.lightning_module import BaseLightningModule
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

latin_to_common = {"Homo_sapiens": "human", "Callithrix_jacchus": "marmoset", "Macaca_mulatta": "macaque"}


def species_str(species):
    if isinstance(species, list | ListConfig):
        return "_".join(sorted(latin_to_common.get(s, s) for s in species))

    return latin_to_common.get(species, species)


OmegaConf.register_new_resolver("species_str", species_str)


def create_model(
    model_name: str,
    mode: str,
    species: str | list[str],
    target_names: list[str] | dict[str, list[str]],
    model_config: DictConfig,
    optimizer_config: DictConfig,
    scheduler_config: DictConfig,
    loss_fn_config: DictConfig,
    learning_rate: float,
) -> L.LightningModule:
    """
    Factory function to create the appropriate Lightning model.

    Delegates to ``BaseLightningModule`` which dispatches to the right
    model constructor based on ``model_name``.
    """
    return BaseLightningModule(
        mode=mode,
        species=species,
        target_names=target_names,
        model_config=model_config,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
        loss_fn_config=loss_fn_config,
        learning_rate=learning_rate,
        model_name=model_name,
    )


@hydra.main(version_base=None, config_path="../conf", config_name="config_train")
def main(cfg: DictConfig):
    """Main training function."""

    # TODO not sure if this is a bad practice w/ hydra
    hydra_cfg = HydraConfig.get()
    model_name = hydra_cfg.runtime.choices.model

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

    # Instantiate model using the factory function
    logger.info(f"Initializing {model_name} model in {cfg.mode} mode...")
    model = create_model(
        model_name=model_name,
        mode=cfg.mode,
        species=cfg.data.species,
        target_names=target_names,
        model_config=cfg.model,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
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

    # Log trainer info
    logger.info("Training configuration:")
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

    # log size of datasets
    logger.info("Dataset sizes:")
    if datamodule.train_dataset is not None:
        logger.info(f"  Train dataset size: {len(datamodule.train_dataset)}")
    if datamodule.val_dataset is not None:
        logger.info(f"  Validation dataset size: {len(datamodule.val_dataset)}")
    if datamodule.test_dataset is not None:
        logger.info(f"  Test dataset size: {len(datamodule.test_dataset)}")

    # Train
    logger.info("Starting training...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.get("resume_from_checkpoint", None),
    )

    # Test on best model if test dataset exists
    if hasattr(datamodule, "test_dataloader") and datamodule.test_dataloader() is not None:
        logger.info("Running test...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")

    logger.info("Training complete!")

    # Log final checkpoint path
    if trainer.checkpoint_callback:
        logger.info(f"Best model checkpoint: {trainer.checkpoint_callback.best_model_path}")
        logger.info(f"Last checkpoint: {trainer.checkpoint_callback.last_model_path}")


if __name__ == "__main__":
    main()
