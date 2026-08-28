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
      unfreeze_groups: [encoder]
"""

import pickle
from dataclasses import dataclass

import hydra
import lightning as L
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from regrex.data.compatibility import (
    CompatibilityModel,
    Operation,
    check_compatibility,
    raise_for_issues,
    render_issues,
)
from regrex.data.target_view import TargetView, resolve_target_views, target_views_from_records
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.checkpoint_utils import resolve_ckpt_path, setup_logger_with_wandb_resume
from regrex.training.two_stage import run_second_stage
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _instantiate_callbacks(cfg: DictConfig, ckpt_subdir: str | None = None) -> list:
    """Instantiate callbacks from ``cfg.callbacks``.

    When ``ckpt_subdir`` is given, any callback exposing a ``dirpath`` (e.g.
    ModelCheckpoint) is redirected to that subdirectory — used to keep Stage-2
    checkpoints separate from Stage 1 in two-stage finetuning.
    """
    callbacks: list = []
    if "callbacks" in cfg:
        for callback_name, callback_cfg in cfg.callbacks.items():
            if callback_cfg is None:  # allow disabling a callback with null
                continue
            if ckpt_subdir is not None and callback_cfg.get("dirpath") is not None:
                callback_cfg = OmegaConf.merge(callback_cfg, {"dirpath": f"{callback_cfg.dirpath}/{ckpt_subdir}"})
            callbacks.append(hydra.utils.instantiate(callback_cfg))
            logger.info(f"  Added callback: {callback_name}")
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


@dataclass(frozen=True)
class _CheckpointHead:
    """The head a checkpoint was trained with, on top of the live model's geometry.

    Lightning restores weights *after* the preflight runs, so the freshly built module still
    carries the current data's head. Resuming must be checked against the head recorded in
    the checkpoint's hyperparameters instead; the checkpoint's full trained target views are
    read alongside it (see :func:`_checkpoint_identity`).
    """

    input_length: int
    bin_size: int
    output_bins: int
    target_names: list[str] | dict[str, list[str]]


@dataclass(frozen=True)
class _CheckpointIdentity:
    """What a checkpoint records about the head and data it was trained on.

    Attributes:
        target_names: Recorded ordered track names, or ``None`` for a checkpoint that
            predates the hyperparameter.
        trained_views: Recorded per-species target views, or ``None`` for a legacy
            checkpoint that records none.
    """

    target_names: list[str] | dict[str, list[str]] | None
    trained_views: dict[str, TargetView] | None


def _checkpoint_identity(ckpt_path: str) -> _CheckpointIdentity:
    """Read the trained head and trained target views out of a checkpoint.

    Both are read with ``weights_only=True``: the preflight must not execute a checkpoint
    pickle, and both records are stored as plain primitives for exactly that reason.

    Args:
        ckpt_path: Checkpoint the trainer will resume from.

    Returns:
        The recorded identity; either field is ``None`` when the checkpoint is unreadable
        or predates that record, which downstream treats as *unknown*, not compatible.
    """
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, pickle.UnpicklingError) as error:
        logger.warning("Could not read hyperparameters from %s (%s); resuming without a head check.", ckpt_path, error)
        return _CheckpointIdentity(target_names=None, trained_views=None)
    hparams = checkpoint.get("hyper_parameters") or {}
    trained_views = target_views_from_records(hparams.get("trained_target_views"))
    if trained_views is None:
        logger.warning(
            "Checkpoint %s records no trained target views; resuming with legacy target_names checks only.", ckpt_path
        )
    raw_names = hparams.get("target_names")
    if isinstance(raw_names, dict):
        names: list[str] | dict[str, list[str]] | None = {
            str(species): [str(name) for name in track_names] for species, track_names in raw_names.items()
        }
    elif isinstance(raw_names, (list, tuple)):
        names = [str(name) for name in raw_names]
    else:
        names = None
        logger.warning("Checkpoint %s records no 'target_names'; resuming without a head check.", ckpt_path)
    return _CheckpointIdentity(target_names=names, trained_views=trained_views)


def _preflight_compatibility(
    cfg: DictConfig,
    views: dict[str, TargetView] | None,
    model: BaseLightningModule,
    *,
    is_finetuning: bool,
    ckpt_path: str | None,
) -> None:
    """Reject a model/data mismatch before the trainer spends any compute.

    Runs at the earliest point both sides exist: the datamodule has been set up (so its
    target views are resolvable) and the model has been built. A ``ckpt_path`` means the
    run continues a trained head, so resume semantics take precedence even when the config
    is a finetuning one, and the checkpoint's recorded ``target_names`` -- not the freshly
    constructed head -- are compared against the data.

    Args:
        cfg: Resolved run configuration.
        views: Target views resolved once from the set-up datamodule, or ``None`` when it
            exposes no target contract.
        model: Lightning module wrapping the model about to be trained.
        is_finetuning: Whether the run adapts a pretrained model.
        ckpt_path: Checkpoint the trainer will resume from, or ``None`` for a fresh run.
    """
    checked: CompatibilityModel = model.model
    trained_views = model.trained_target_views
    if ckpt_path:
        operation = Operation.RESUME
        replaces_head = False
        identity = _checkpoint_identity(ckpt_path)
        trained_views = identity.trained_views
        if identity.target_names is not None:
            checked = _CheckpointHead(
                input_length=model.model.input_length,
                bin_size=model.model.bin_size,
                output_bins=model.model.output_bins,
                target_names=identity.target_names,
            )
    elif is_finetuning:
        operation = Operation.FINETUNE
        replaces_head = cfg.finetuning.get("adapter") is not None
    else:
        operation = Operation.TRAIN_SCRATCH
        replaces_head = False

    issues = check_compatibility(
        model=checked,
        views=views,
        operation=operation,
        replaces_head=replaces_head,
        trained_views=trained_views,
    )
    logger.info("Model/data preflight (%s):\n%s", operation.value, render_issues(issues))
    raise_for_issues(issues, context=f"the {operation.value} run")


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

    ckpt_path = resolve_ckpt_path(cfg)
    # Resolved once: the same views drive the preflight and become the checkpoint's record
    # of what this run was trained on.
    target_views = resolve_target_views(datamodule)
    _preflight_compatibility(cfg, target_views, model, is_finetuning=is_finetuning, ckpt_path=ckpt_path)
    if target_views is not None:
        model.set_trained_target_views(target_views)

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
        ckpt_path=ckpt_path,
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
                callbacks=_instantiate_callbacks(cfg, ckpt_subdir="stage2"),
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
