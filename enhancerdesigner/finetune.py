"""
Main finetuning script using PyTorch Lightning and Hydra.

Finetunes pretrained Enformer models on new datasets using HeadAdapterWrapper.
"""

import hydra
import lightning as L
from dotenv import load_dotenv
from omegaconf import DictConfig, ListConfig, OmegaConf

from enhancerdesigner.models.lightning_enformer_finetune import EnformerFinetuningModule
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


@hydra.main(version_base=None, config_path="../conf", config_name="config_finetune")
def main(cfg: DictConfig):
    """Main finetuning function."""
    load_dotenv()

    # Print config for debugging
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # Set matmul precision if specified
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
    num_tracks = len(target_names)

    logger.info(f"Finetuning for {num_tracks} tracks: {target_names[:5]}{'...' if len(target_names) > 5 else ''}")

    # Instantiate finetuning model
    logger.info("Initializing finetuning module...")
    logger.info(f"  Pretrained model: {cfg.model.pretrained_model_name}")
    logger.info(f"  Freeze last N layers: {cfg.model.freeze_n_layers}")
    logger.info(f"  Use checkpointing: {cfg.model.use_checkpointing}")

    model = EnformerFinetuningModule(
        target_names=target_names,
        model_config=cfg.model,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
        mode=cfg.data.mode,
        species=cfg.data.species,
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
    logger.info("Finetuning configuration:")
    logger.info(f"  Max epochs: {trainer.max_epochs}")
    logger.info(f"  Devices: {trainer.num_devices}")
    logger.info(f"  Accelerator: {trainer.accelerator}")
    logger.info(f"  Precision: {trainer.precision}")
    if cfg.matmul_precision is not None:
        logger.info(f"  Matmul precision: {cfg.matmul_precision}")
    logger.info(f"  Gradient clip: {trainer.gradient_clip_val}")
    logger.info(f"  Seed: {cfg.seed}")
    logger.info(f"  Learning rate: {cfg.learning_rate}")

    # Finetune
    logger.info("Starting finetuning...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.get("resume_from_checkpoint", None),
    )

    # Test on best model if test dataset exists
    if hasattr(datamodule, "test_dataloader") and datamodule.test_dataloader() is not None:
        logger.info("Running test...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")

    logger.info("Finetuning complete!")

    # Log final checkpoint path
    if trainer.checkpoint_callback:
        logger.info(f"Best model checkpoint: {trainer.checkpoint_callback.best_model_path}")
        logger.info(f"Last checkpoint: {trainer.checkpoint_callback.last_model_path}")


if __name__ == "__main__":
    main()
