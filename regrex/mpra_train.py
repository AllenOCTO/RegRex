"""
Main training script for MPRA activity prediction.

Uses PyTorch Lightning and Hydra.  Data is loaded from a CSV file via
:class:`~enhancerdesigner.mpra.lightning_datamodule.MPRADataModule`; the model
is assembled inside
:class:`~enhancerdesigner.mpra.lightning_mpra.MPRALightningModule` using a
pretrained sequence feature extractor.

Default config: ``conf/config_mpra_train.yaml``

Usage::

    uv run python enhancerdesigner/mpra_train.py
    uv run python enhancerdesigner/mpra_train.py \\
        data.csv_path=/path/to/mpra.csv \\
        learning_rate=5e-4
"""

import hydra
import lightning as L
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.mpra.lightning_mpra import MPRALightningModule
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@hydra.main(
    version_base=None,
    config_path="../conf",
    config_name="config_mpra_train",
)
def main(cfg: DictConfig) -> None:
    """Main MPRA training function."""

    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    if cfg.matmul_precision is not None:
        hydra.utils.instantiate(cfg.matmul_precision)

    L.seed_everything(cfg.seed, workers=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    logger.info("Initializing data module...")
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="train")

    target_names = datamodule.train_dataset.target_names
    logger.info(
        f"Training on {len(target_names)} tracks: {target_names[:5]}"
        + ("..." if len(target_names) > 5 else "")
    )
    logger.info(f"  Train size : {len(datamodule.train_dataset)}")
    logger.info(f"  Val size   : {len(datamodule.val_dataset)}")
    if datamodule.test_dataset is not None:
        logger.info(f"  Test size  : {len(datamodule.test_dataset)}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    logger.info("Initializing model...")
    model = MPRALightningModule(
        target_names=target_names,
        model_config=cfg.model,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    callbacks = []
    if "callbacks" in cfg:
        for name, cb_cfg in cfg.callbacks.items():
            if cb_cfg is not None:
                callbacks.append(hydra.utils.instantiate(cb_cfg))
                logger.info(f"  Added callback: {name}")

    # ------------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------------
    lightning_logger = None
    if cfg.get("logger"):
        logger.info("Setting up experiment logger...")
        lightning_logger = hydra.utils.instantiate(cfg.logger)
        if lightning_logger:
            lightning_logger.log_hyperparams(
                OmegaConf.to_container(cfg, resolve=True)
            )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    logger.info("Initializing trainer...")
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=lightning_logger,
    )

    logger.info(
        f"Training: max_epochs={trainer.max_epochs}, "
        f"lr={cfg.learning_rate}, batch_size={cfg.data.batch_size}"
    )

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    logger.info("Starting training...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=cfg.get("resume_from_checkpoint", None),
    )

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------
    if datamodule.test_dataset is not None:
        logger.info("Running test with best checkpoint...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")

    logger.info("Training complete!")
    if trainer.checkpoint_callback:
        logger.info(
            f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}"
        )


if __name__ == "__main__":
    main()
