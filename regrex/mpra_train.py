"""
Main training script for MPRA activity prediction.

Uses PyTorch Lightning and Hydra.  Data is loaded from a CSV file via
:class:`~regrex.mpra.lightning_datamodule.MPRADataModule`; the model
is assembled inside
:class:`~regrex.mpra.lightning_mpra.MPRALightningModule` using a
pretrained sequence feature extractor.

Default config: ``conf/config_mpra_train.yaml``

Usage::

    uv run python regrex/mpra_train.py
    uv run python regrex/mpra_train.py \\
        data.csv_path=/path/to/mpra.csv \\
        learning_rate=5e-4
"""

import hydra
import lightning as L
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.mpra.lightning_mpra import MPRALightningModule
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _build_callbacks(cfg: DictConfig, ckpt_subdir: str | None = None) -> list:
    """Instantiate callbacks; optionally nest the checkpoint dir in a per-stage subdir."""
    callbacks = []
    for name, cb_cfg in (cfg.get("callbacks") or {}).items():
        if cb_cfg is None:
            continue
        if ckpt_subdir and name == "model_checkpoint" and cb_cfg.get("dirpath"):
            cb_cfg = OmegaConf.merge(cb_cfg, {"dirpath": f"{cb_cfg.dirpath}/{ckpt_subdir}"})
        callbacks.append(hydra.utils.instantiate(cb_cfg))
        logger.info(f"  Added callback: {name}{f' (-> {ckpt_subdir})' if ckpt_subdir else ''}")
    return callbacks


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
    # stage=None builds every split, including test — the test phase below is gated on
    # datamodule.test_dataset, so setup(stage="train") would silently skip test evaluation.
    datamodule.setup()

    target_names = datamodule.train_dataset.target_names
    logger.info(
        f"Training on {len(target_names)} tracks: {target_names[:5]}" + ("..." if len(target_names) > 5 else "")
    )
    logger.info(f"  Train size : {len(datamodule.train_dataset)}")
    logger.info(f"  Val size   : {len(datamodule.val_dataset)}")
    if datamodule.test_dataset is not None:
        logger.info(f"  Test size  : {len(datamodule.test_dataset)}")

    # ------------------------------------------------------------------
    # Two-stage? Stage 1 freezes the backbone (probe the head), Stage 2 loads the
    # best Stage-1 weights, unfreezes the encoder, and fine-tunes at second_stage_lr.
    # ------------------------------------------------------------------
    ts_cfg = cfg.get("two_stage")
    two_stage = ts_cfg is not None and ts_cfg.get("enabled", False)

    # For Stage 1 (or a probing single-stage run) the backbone is frozen.
    model_cfg = OmegaConf.merge(cfg.model, {"freeze_backbone": True}) if two_stage else cfg.model

    logger.info("Initializing model...")
    model = MPRALightningModule(
        target_names=target_names,
        model_config=model_cfg,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
    )

    # ------------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------------
    lightning_logger = None
    # Only build a logger when an instantiable config is present. Selecting
    # `logger=none` (empty group option) leaves only the inline `logger.name`
    # override — no ``_target_`` — which means "disable logging".
    logger_cfg = cfg.get("logger")
    if logger_cfg is not None and logger_cfg.get("_target_"):
        logger.info("Setting up experiment logger...")
        lightning_logger = hydra.utils.instantiate(logger_cfg)
        if lightning_logger:
            lightning_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    # ------------------------------------------------------------------
    # Stage 1 (or the only stage)
    # ------------------------------------------------------------------
    stage1_subdir = "stage1" if two_stage else None
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=_build_callbacks(cfg, ckpt_subdir=stage1_subdir),
        logger=lightning_logger,
    )
    logger.info(
        f"{'Stage 1 (frozen backbone)' if two_stage else 'Training'}: "
        f"max_epochs={trainer.max_epochs}, lr={cfg.learning_rate}, batch_size={cfg.data.batch_size}"
    )
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("resume_from_checkpoint", None))

    # ------------------------------------------------------------------
    # Stage 2: load best Stage-1 weights, unfreeze the encoder, fine-tune
    # ------------------------------------------------------------------
    if two_stage:
        best_ckpt = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else ""
        if best_ckpt:
            logger.info(f"Loading best Stage-1 checkpoint: {best_ckpt}")
            state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            model.load_state_dict(state)
        model.model.unfreeze_backbone()
        model.learning_rate = ts_cfg.get("second_stage_lr", cfg.learning_rate)
        second_stage_epochs = ts_cfg.get("second_stage_epochs", 50)

        trainer = hydra.utils.instantiate(
            cfg.trainer,
            max_epochs=second_stage_epochs,
            callbacks=_build_callbacks(cfg, ckpt_subdir="stage2"),
            logger=lightning_logger,
        )
        logger.info(f"Stage 2 (unfrozen encoder): max_epochs={second_stage_epochs}, lr={model.learning_rate}")
        trainer.fit(model=model, datamodule=datamodule)

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------
    if datamodule.test_dataset is not None:
        logger.info("Running test with best checkpoint...")
        # Load best weights explicitly (weights_only=False) rather than via
        # trainer.test(ckpt_path="best"): the checkpoint carries OmegaConf configs in its
        # hyperparameters, which Lightning's restore path (torch>=2.6 weights_only=True)
        # refuses to unpickle. Mirrors the Stage-2 reload above.
        best_ckpt = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else ""
        if best_ckpt:
            state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["state_dict"]
            model.load_state_dict(state)
        trainer.test(model=model, datamodule=datamodule)

    logger.info("Training complete!")
    if trainer.checkpoint_callback:
        logger.info(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()
