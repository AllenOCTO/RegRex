"""Shared training/fine-tuning runner extracted from ``regrex/train.py``.

:func:`run_training` contains the full training-and-fine-tuning body (seeding, datamodule
setup, target-name resolution, stage-config validation, model/callback/logger
construction, checkpoint resume, one or two ``trainer.fit`` stages, the in-loop test,
and provenance/artifact reporting). The ``@hydra.main`` CLI (:mod:`regrex.train`) and
:class:`regrex.experiments.training.TrainingExperiment` both call this single
implementation -- there is exactly one training loop.

``run_training`` also works outside an active ``@hydra.main`` run (the Hydra Compose API
path used by :class:`~regrex.experiments.training.TrainingExperiment` and notebooks). Configs
composed with ``return_hydra_config=True`` carry a ``hydra`` node whose
``hydra.runtime.output_dir`` is populated here and installed via ``HydraConfig`` so that
``${hydra:runtime.output_dir}`` interpolations in ``conf/callbacks/*.yaml`` and
``conf/logger/*.yaml`` resolve identically for CLI and composed runs.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import lightning as L
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict

from regrex.experiments.identity import compute_experiment_id, resolve_config_for_identity
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.provenance import Provenance, build_provenance, resolve_run_config, write_provenance
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.checkpoint_utils import resolve_ckpt_path, setup_logger_with_wandb_resume
from regrex.training.finetune_policy import build_policy
from regrex.training.two_stage import run_second_stage
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class TrainingResult:
    """Typed result of :func:`run_training`.

    Attributes:
        config: Independent snapshot of resolved run settings, retaining unset Hydra metadata.
        experiment_id: Deterministic id of the scientific content of ``config`` (see
            :func:`regrex.experiments.identity.compute_experiment_id`).
        provenance: JSON-safe provenance record (git info, seed, device, timestamps).
        output_dir: Directory the run wrote checkpoints/provenance/artifacts into.
        best_ckpt_path: Best-checkpoint path from the ``ModelCheckpoint``
            callback, or ``None`` if no such callback was configured.
        last_ckpt_path: Last-checkpoint path, or ``None``.
        metrics: Final ``trainer.callback_metrics``, converted to plain floats.
        artifacts: Named output paths (checkpoints, provenance record) written by the run.
    """

    def __init__(
        self,
        *,
        config: DictConfig,
        experiment_id: str,
        provenance: Provenance,
        output_dir: Path,
        best_ckpt_path: str | None,
        last_ckpt_path: str | None,
        metrics: dict[str, float],
        artifacts: dict[str, Path],
    ) -> None:
        self.config = config
        self.experiment_id = experiment_id
        self.provenance = provenance
        self.output_dir = output_dir
        self.best_ckpt_path = best_ckpt_path
        self.last_ckpt_path = last_ckpt_path
        self.metrics = metrics
        self.artifacts = artifacts

    def __repr__(self) -> str:
        return (
            f"TrainingResult(experiment_id={self.experiment_id!r}, output_dir={self.output_dir!r}, "
            f"best_ckpt_path={self.best_ckpt_path!r}, last_ckpt_path={self.last_ckpt_path!r})"
        )


def _instantiate_callbacks(cfg: DictConfig, ckpt_subdir: str | None = None) -> list:
    """Instantiate fresh callbacks, optionally placing checkpoints in a stage subdirectory."""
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
    """Reject incomplete two-stage requests before initializing data or models."""
    two_stage = cfg.get("two_stage")
    if two_stage is None or not two_stage.get("enabled", False):
        return
    if not is_finetuning:
        message = "two_stage fine-tuning requires a finetuning config."
        logger.error(message)
        raise ValueError(message)
    missing = [key for key in ("second_stage_lr", "second_stage_epochs") if two_stage.get(key) is None]
    if missing:
        message = f"two_stage.enabled requires {missing} to be set."
        logger.error(message)
        raise ValueError(message)
    if two_stage.second_stage_lr <= 0 or two_stage.second_stage_epochs <= 0:
        message = "two_stage.second_stage_lr and second_stage_epochs must be positive."
        logger.error(message)
        raise ValueError(message)


def _run_inloop_test(trainer: L.Trainer, model: L.LightningModule, datamodule) -> None:
    """Run an in-loop test on the best checkpoint only if the model defines ``test_step``.

    Held-out prediction/evaluation lives in ``regrex/inference.py``; the shared
    :class:`~regrex.models.lightning_module.BaseLightningModule` has no ``test_step``, so for
    the common case this logs a pointer to that entrypoint and skips -- avoiding a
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


def _apply_injected_finetune_policy(model: L.LightningModule, cfg: DictConfig) -> None:
    """Apply the run policy to an injected model and preserve base-module checkpoint state."""
    policy = build_policy(cfg)
    if isinstance(model, BaseLightningModule):
        saved_config = model.hparams.get("finetuning_config")
        if not saved_config:
            message = "An injected BaseLightningModule must be constructed with finetuning_config for fine-tuning."
            logger.error(message)
            raise TypeError(message)
        model.set_finetune_policy(policy)
        return
    set_policy = getattr(model, "set_finetune_policy", None)
    if not callable(set_policy):
        message = (
            "An injected model used for fine-tuning must implement "
            "set_finetune_policy(policy) so the configured policy cannot be ignored."
        )
        logger.error(message)
        raise TypeError(message)
    set_policy(policy)


def _resolve_model_choice_label(cfg: DictConfig, is_finetuning: bool) -> str | None:
    """Return the ``model`` defaults-group choice for logging, or ``None``.

    The ``"model"`` defaults key only exists in training configs, not finetuning ones.
    Under an active ``@hydra.main`` run this reads ``HydraConfig``'s resolved choices;
    composed (notebook/Experiment) runs without that group choice fall back to the
    model config's ``_target_``.
    """
    if is_finetuning:
        return None
    if HydraConfig.initialized():
        return HydraConfig.get().runtime.choices.get("model")
    return OmegaConf.select(cfg, "model._target_", default=None)


def _ensure_hydra_runtime(cfg: DictConfig, output_dir: Path) -> None:
    """Make ``${hydra:...}`` interpolations resolve outside an active ``@hydra.main`` run.

    Callback/logger configs (e.g. ``conf/callbacks/model_checkpoint.yaml``) reference
    ``${hydra:runtime.output_dir}``, a *custom OmegaConf resolver* that reads the global
    ``HydraConfig`` singleton (not ``cfg.hydra`` itself). Under ``@hydra.main`` this is
    already populated. When ``run_training``/``TrainingExperiment`` compose a config via
    the Hydra Compose API with ``return_hydra_config=True``, ``cfg`` carries its own
    ``hydra`` node but the global singleton is not set; this fills in
    ``cfg.hydra.runtime.output_dir`` and installs it via
    ``HydraConfig.instance().set_config`` so ``${hydra:...}`` resolves to the same
    ``output_dir`` this run otherwise uses.

    A real ``@hydra.main`` cfg never has a top-level ``hydra`` key (Hydra strips it before
    invoking the entry point), so ``"hydra" not in cfg`` reliably distinguishes that case
    (nothing to do; ``HydraConfig`` is already correct) from the Compose API path. In the
    latter, the singleton is always (re)installed -- not only when uninitialized -- so that
    constructing more than one composed experiment/config in the same process does not
    leave a stale ``output_dir`` from an earlier one.
    """
    if "hydra" not in cfg:
        return
    was_readonly = OmegaConf.is_readonly(cfg.hydra.runtime)
    if was_readonly:
        OmegaConf.set_readonly(cfg.hydra.runtime, False)
    with open_dict(cfg.hydra.runtime):
        cfg.hydra.runtime.output_dir = str(output_dir)
    if was_readonly:
        OmegaConf.set_readonly(cfg.hydra.runtime, True)
    HydraConfig.instance().set_config(cfg)


def run_training(
    cfg: DictConfig,
    *,
    model: L.LightningModule | None = None,
    datamodule: L.LightningDataModule | None = None,
    output_dir: Path | str | None = None,
) -> TrainingResult:
    """Run training or fine-tuning from a fully resolved config.

    This is the single shared implementation behind ``regrex/train.py`` (a thin
    ``@hydra.main`` adapter) and ``TrainingExperiment.run()``. Training vs. fine-tuning is
    selected the same way as before: by the presence of a ``finetuning`` section in
    ``cfg``.

    Args:
        cfg: Fully resolved training/finetuning config (``conf/config_train.yaml`` or one
            of ``conf/config_finetune*.yaml``, composed via ``@hydra.main`` or
            :func:`regrex.experiments.compose.compose_experiment_config`).
        model: Optional pre-built Lightning module. When given, it is used as-is instead
            of constructing :class:`~regrex.models.lightning_module.BaseLightningModule`
            from ``cfg`` -- lets a caller (e.g. an ``Experiment``) inject a live model that
            cannot be expressed in config; ``preview()`` on that caller reports it as
            non-serializable. Injected base modules must have a saved finetuning config;
            their policy and checkpoint config are updated to match this run. Other modules
            must implement ``set_finetune_policy(policy)``. Two-stage training requires
            a config-built model and is not supported for injected live models.
        datamodule: Optional pre-built datamodule, used as-is instead of
            ``hydra.utils.instantiate(cfg.data)``. Same live-object escape hatch as
            ``model``.
        output_dir: Optional explicit output directory. Defaults to
            :func:`regrex.experiments.paths.resolve_output_dir`, which uses the active
            ``HydraConfig`` runtime output dir under ``@hydra.main`` and reconstructs the
            same ``${name}/${date}/${time}`` layout otherwise.

    Returns:
        A :class:`TrainingResult` with the resolved config, deterministic experiment id,
        provenance record, checkpoint paths, final metrics, and artifact paths.
    """
    started_at = datetime.now(UTC)
    is_finetuning = cfg.get("finetuning") is not None

    _validate_two_stage_config(cfg, is_finetuning)
    two_stage = cfg.get("two_stage")
    if model is not None and two_stage is not None and two_stage.get("enabled", False):
        message = "Two-stage fine-tuning requires a config-built model; injected models are not supported."
        logger.error(message)
        raise ValueError(message)

    resolved_output_dir = Path(output_dir) if output_dir is not None else resolve_output_dir(cfg)
    _ensure_hydra_runtime(cfg, resolved_output_dir)

    # The "model" defaults key is only present in training configs, not finetuning ones.
    model_choice = _resolve_model_choice_label(cfg, is_finetuning)

    # Print config for debugging
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))

    # if cfg.matmul not none sets matmul precision
    if cfg.matmul_precision is not None:
        hydra.utils.instantiate(cfg.matmul_precision)

    # Set seed for reproducibility
    L.seed_everything(cfg.seed, workers=True)

    # Instantiate datamodule (unless a live one was injected)
    if datamodule is None:
        logger.info("Initializing data module...")
        datamodule = hydra.utils.instantiate(cfg.data)

    # Setup data to get target_names for model initialization.
    # `datamodule` is typed as L.LightningDataModule for the public signature, but
    # concrete datamodules (e.g. ZarrDataModule) dynamically attach train/val/test
    # dataset attributes that aren't part of the base class contract.
    datamodule_any: Any = datamodule
    datamodule_any.setup(stage="train")
    target_names = datamodule_any.train_dataset.celltype_names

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
        model_config = cfg.get("model_config", {})
    else:
        logger.info(f"Initializing {model_choice} model in {cfg.mode} mode...")
        model_config = cfg.model

    if model is None:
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
    elif is_finetuning:
        _apply_injected_finetune_policy(model, cfg.finetuning)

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
    if datamodule_any.train_dataset is not None:
        logger.info(f"  Train dataset size: {len(datamodule_any.train_dataset)}")
    if datamodule_any.val_dataset is not None:
        logger.info(f"  Validation dataset size: {len(datamodule_any.val_dataset)}")
    if datamodule_any.test_dataset is not None:
        logger.info(f"  Test dataset size: {len(datamodule_any.test_dataset)}")

    logger.info(f"Starting {'finetuning' if is_finetuning else 'training'}...")
    trainer.fit(
        model=model,
        datamodule=datamodule,
        ckpt_path=resolve_ckpt_path(cfg),
    )

    if two_stage is not None and two_stage.get("enabled", False):
        stage1_best = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else ""
        model, trainer = run_second_stage(
            stage1_best_ckpt=stage1_best,
            module_class=BaseLightningModule,
            second_stage_lr=two_stage.second_stage_lr,
            second_stage_epochs=two_stage.second_stage_epochs,
            unfreeze_groups=list(two_stage.get("unfreeze_groups", ["encoder"])),
            datamodule=datamodule,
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

    best_ckpt_path: str | None = None
    last_ckpt_path: str | None = None
    if trainer.checkpoint_callback:
        best_ckpt_path = trainer.checkpoint_callback.best_model_path or None
        last_ckpt_path = trainer.checkpoint_callback.last_model_path or None
        logger.info(f"Best model checkpoint: {best_ckpt_path}")
        logger.info(f"Last checkpoint: {last_ckpt_path}")

    metrics: dict[str, float] = {}
    for name, value in trainer.callback_metrics.items():
        try:
            metrics[name] = float(value.item()) if hasattr(value, "item") else float(value)
        except (TypeError, ValueError):
            continue

    artifacts: dict[str, Path] = {}
    if best_ckpt_path:
        artifacts["best_checkpoint"] = Path(best_ckpt_path)
    if last_ckpt_path:
        artifacts["last_checkpoint"] = Path(last_ckpt_path)

    resolved_config = resolve_config_for_identity(cfg)
    experiment_id = compute_experiment_id(resolved_config)
    run_config = resolve_run_config(cfg)
    provenance = build_provenance(
        run_config,
        experiment_id,
        started_at=started_at,
        completed_at=datetime.now(UTC),
        seed=cfg.get("seed"),
        device=str(getattr(trainer, "accelerator", None)),
        artifacts=artifacts,
    )
    artifacts["provenance"] = write_provenance(resolved_output_dir, provenance)

    return TrainingResult(
        config=OmegaConf.create(run_config),
        experiment_id=experiment_id,
        provenance=provenance,
        output_dir=resolved_output_dir,
        best_ckpt_path=best_ckpt_path,
        last_ckpt_path=last_ckpt_path,
        metrics=metrics,
        artifacts=artifacts,
    )
