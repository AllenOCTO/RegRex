"""
Main training script using PyTorch Lightning and Hydra.

This module provides a modular training pipeline that supports both training from scratch
and finetuning pretrained models. The mode is determined automatically by the presence of
a ``finetuning`` section in the config:

* **Training from scratch** (default): uses ``conf/config_train.yaml``. Models are
  instantiated via a factory function referenced by ``_target_`` in the model config.
* **Finetuning**: pass ``--config-name config_finetune`` (or any config with a
    ``finetuning`` section). The pretrained model is loaded, optionally adapted when its
    prediction interface changes, and selectively frozen according to the config.

To add a new model for training from scratch:

1. Create a factory function (e.g., ``create_my_model(target_names, ...)``)
2. Create a config file in ``conf/model/my_model.yaml`` with ``_target_:`` pointing to the factory
3. Use it: ``uv run python regrex/train.py model=my_model``

To finetune a pretrained model::

    uv run python regrex/train.py --config-name config_finetune
    uv run python regrex/train.py --config-name config_finetune_borzoi

**Two-stage finetuning** (optional): add a ``two_stage`` block to a finetuning config to
run a frozen-backbone head probe (Stage 1) followed by a reload-best + unfreeze + continue
pass (Stage 2), matching the lentiMPRA reference recipe. Stage 1 uses the normal
``finetuning.freezing`` (e.g. ``unfreeze_groups: [head]``) and ``trainer.max_epochs``; then
the best Stage-1 checkpoint is reloaded, ``unfreeze_groups`` are unfrozen, and the whole
model is trained for ``second_stage_epochs`` at ``second_stage_lr`` (see
:func:`regrex.training.two_stage.run_second_stage`)::

    two_stage:
      enabled: true
      second_stage_lr: 1e-5
      second_stage_epochs: 50
      second_stage_early_stopping_patience: null
      unfreeze_groups: [encoder]

By default both stages inherit ``callbacks.early_stopping.patience``. Set
``second_stage_early_stopping_patience`` to a non-negative integer to override
only Stage 2; Stage 1 and the shared callback configuration remain unchanged.
"""

import hydra
import lightning as L
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping
from omegaconf import DictConfig, OmegaConf

from regrex.models.lightning_module import BaseLightningModule
from regrex.training.checkpoint_utils import resolve_ckpt_path, setup_logger_with_wandb_resume
from regrex.training.two_stage import run_second_stage
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _instantiate_callbacks(
    cfg: DictConfig, ckpt_subdir: str | None = None, *, early_stopping_patience: int | None = None
) -> list:
    """Instantiate callbacks from ``cfg.callbacks``.

    When ``ckpt_subdir`` is given, any callback exposing a ``dirpath`` (e.g.
    ModelCheckpoint) is redirected to that subdirectory — used to keep Stage-2
    checkpoints separate from Stage 1 in two-stage finetuning.
    An explicit patience overrides only the named early-stopping callback,
    without mutating the shared configuration used by Stage 1.
    """
    callbacks: list = []
    if "callbacks" in cfg:
        for callback_name, callback_cfg in cfg.callbacks.items():
            if callback_cfg is None:  # allow disabling a callback with null
                continue
            if ckpt_subdir is not None and callback_cfg.get("dirpath") is not None:
                callback_cfg = OmegaConf.merge(callback_cfg, {"dirpath": f"{callback_cfg.dirpath}/{ckpt_subdir}"})
            if callback_name == "early_stopping" and early_stopping_patience is not None:
                callback_cfg = OmegaConf.merge(callback_cfg, {"patience": early_stopping_patience})
            callback = hydra.utils.instantiate(callback_cfg)
            callbacks.append(callback)
            logger.info(f"  Added callback: {callback_name}")
            if isinstance(callback, EarlyStopping):
                logger.info(f"  Early stopping ({ckpt_subdir or 'stage1'}): patience={callback.patience}")
    return callbacks


def _validate_two_stage_config(cfg: DictConfig, is_finetuning: bool) -> None:
    """Preflight-validate the ``two_stage`` config so an invalid setup fails before Stage 1.

    Raises (before any ``trainer.fit``) when ``two_stage.enabled`` but the run cannot perform
    Stage 2: not a finetuning config, or a missing ``second_stage_lr`` / ``second_stage_epochs``.
    A no-op when two-stage is absent or disabled. (The best-Stage-1-checkpoint check can only
    happen after Stage 1 and stays in ``run_second_stage``.)
    """
    two_stage = cfg.get("two_stage")
    if two_stage is None or not two_stage.get("enabled", False):
        return
    if not is_finetuning:
        msg = "two_stage finetuning requires a finetuning config (a freezable pretrained backbone)."
        logger.error(msg)
        raise ValueError(msg)
    missing = [key for key in ("second_stage_lr", "second_stage_epochs") if two_stage.get(key) is None]
    if missing:
        msg = f"two_stage.enabled requires {missing} to be set."
        logger.error(msg)
        raise ValueError(msg)
    patience = two_stage.get("second_stage_early_stopping_patience")
    if patience is not None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            msg = "two_stage.second_stage_early_stopping_patience must be a non-negative integer or null."
            logger.error(msg)
            raise ValueError(msg)
        if OmegaConf.select(cfg, "callbacks.early_stopping") is None:
            msg = "A Stage-2 patience override requires callbacks.early_stopping to be enabled."
            logger.error(msg)
            raise ValueError(msg)
        if OmegaConf.select(cfg, "callbacks.early_stopping.patience") is None:
            msg = "A Stage-2 patience override requires callbacks.early_stopping.patience to be configured."
            logger.error(msg)
            raise ValueError(msg)


def _run_inloop_test(trainer: L.Trainer, model: L.LightningModule, datamodule) -> None:
    """Run an in-loop test on the best checkpoint only if the model defines ``test_step``.

    Held-out prediction/evaluation lives in ``regrex/inference.py``; the shared
    :class:`~regrex.models.lightning_module.BaseLightningModule` has no ``test_step``, so for
    the common case this logs a pointer to that entrypoint and skips — avoiding a
    ``MisconfigurationException`` when a datamodule exposes a test split (e.g. sequence
    regression, whose fold-derived ``test`` split is a real dataloader).
    """
    if not hasattr(datamodule, "test_dataloader"):
        return

    if type(model).test_step is not L.LightningModule.test_step:  # model overrides test_step
        # Some datamodules only build the test split in setup(stage="test") (e.g. ZarrDataModule).
        if hasattr(datamodule, "setup"):
            datamodule.setup(stage="test")
        if datamodule.test_dataloader() is None:
            return
        logger.info("Running test on best checkpoint...")
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")
    elif datamodule.test_dataloader() is not None:
        logger.info(
            "Test split present, but %s defines no test_step; skipping in-loop test. "
            "Evaluate the best checkpoint separately with regrex/inference.py.",
            type(model).__name__,
        )


@hydra.main(version_base=None, config_path="../conf", config_name="config_train")
def main(cfg: DictConfig):
    """Main entry point for training and finetuning."""
    load_dotenv()
    is_finetuning = cfg.get("finetuning") is not None

    # Preflight: reject an invalid two-stage config now, before Stage 1 spends any compute.
    _validate_two_stage_config(cfg, is_finetuning)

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
            f"Finetuning for {len(target_names)} tracks: {target_names[:5]}{'...' if len(target_names) > 5 else ''}"
        )
        logger.info("Initializing model for finetuning...")
        logger.info("Finetuning configuration:")
        if "pretrained_model" in cfg.finetuning:
            pretrained_cfg = cfg.finetuning.pretrained_model
            if "name" in pretrained_cfg:
                logger.info(f"  Pretrained model: {pretrained_cfg.name}")
            elif "model_name" in pretrained_cfg:
                logger.info(f"  Pretrained model: {pretrained_cfg.model_name}")
            elif "checkpoint_path" in pretrained_cfg:
                logger.info(f"  Checkpoint: {pretrained_cfg.checkpoint_path}")
        if cfg.finetuning.get("adapter"):
            logger.info(f"  Adapter type: {cfg.finetuning.adapter.get('model_type', 'generic')}")
        else:
            logger.info("  Adapter: none (pretrained model is used unchanged)")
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
    callbacks = _instantiate_callbacks(cfg)

    # Instantiate logger (with W&B run continuity when a previous run_id exists)
    lightning_logger = setup_logger_with_wandb_resume(cfg)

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

    # Fit (Stage 1 when two-stage finetuning is enabled)
    logger.info(f"Starting {'finetuning' if is_finetuning else 'training'}...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=resolve_ckpt_path(cfg),
    )

    # Stage 2 (two-stage finetuning): reload the best Stage-1 checkpoint, unfreeze the
    # backbone group(s), and continue training the whole model at second_stage_lr.
    two_stage = cfg.get("two_stage")
    if two_stage is not None and two_stage.get("enabled", False):
        # Config was preflighted before Stage 1 (see _validate_two_stage_config); only the
        # best-checkpoint existence can fail here, and that is guarded in run_second_stage.
        stage1_best = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else ""
        model, trainer = run_second_stage(
            stage1_best_ckpt=stage1_best,
            module_class=BaseLightningModule,
            second_stage_lr=two_stage.second_stage_lr,
            second_stage_epochs=two_stage.second_stage_epochs,
            unfreeze_groups=list(two_stage.get("unfreeze_groups", ["encoder"])),
            datamodule=datamodule,
            # Stage 2 gets fresh callbacks in a stage2/ subdir so its checkpoints don't
            # collide with Stage 1's (which stay in the run's base checkpoint dir).
            make_trainer=lambda max_epochs: hydra.utils.instantiate(
                cfg.trainer,
                callbacks=_instantiate_callbacks(
                    cfg,
                    ckpt_subdir="stage2",
                    early_stopping_patience=two_stage.get("second_stage_early_stopping_patience"),
                ),
                logger=lightning_logger,
                max_epochs=max_epochs,
            ),
        )

    # Held-out evaluation lives in regrex/inference.py; only run an in-loop test if the
    # model defines a test_step (BaseLightningModule does not).
    _run_inloop_test(trainer, model, datamodule)

    logger.info(f"{'Finetuning' if is_finetuning else 'Training'} complete!")

    # Log final checkpoint paths
    if trainer.checkpoint_callback:
        logger.info(f"Best model checkpoint: {trainer.checkpoint_callback.best_model_path}")
        logger.info(f"Last checkpoint: {trainer.checkpoint_callback.last_model_path}")


if __name__ == "__main__":
    main()
