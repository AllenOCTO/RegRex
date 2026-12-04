"""
Main training script using PyTorch Lightning and Hydra.

This module provides a modular training pipeline that supports both training from scratch
and finetuning pretrained models. The mode is determined automatically by the presence of
a `finetuning` section in the config:

* **Training from scratch** (default): uses `conf/config_train.yaml`. Models are
  instantiated via a factory function referenced by `_target_` in the model config.
* **Finetuning**: pass `--config-name config_finetune` (or any config with a
    `finetuning` section). The pretrained model is loaded, optionally adapted when its
    prediction interface changes, and selectively frozen according to the config.

To add a new model for training from scratch:

1. Create a factory function (e.g., `create_my_model(target_names, ...)`)
2. Create a config file in `conf/model/my_model.yaml` with `_target_:` pointing to the factory
3. Use it: `uv run regrex-train model=my_model`

To finetune a pretrained model:

    uv run regrex-train --config-name config_finetune
    uv run regrex-train --config-name config_finetune_borzoi

**Two-stage finetuning** (optional): add a `two_stage` block to a finetuning config to
run a frozen-backbone head probe (Stage 1) followed by a reload-best + unfreeze + continue
pass (Stage 2), matching the lentiMPRA reference recipe. Stage 1 uses the normal
`finetuning.freezing` (e.g. `unfreeze_groups: [head]`) and `trainer.max_epochs`; then
the best Stage-1 checkpoint is reloaded, `unfreeze_groups` are unfrozen, and the whole
model is trained for `second_stage_epochs` at `second_stage_lr` (see
`regrex.training.two_stage.run_second_stage()`):

    two_stage:
      enabled: true
      second_stage_lr: 1e-5
      second_stage_epochs: 50
      unfreeze_groups: [encoder]
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_path
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.models.base import BaseModel
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.checkpoint_utils import resolve_ckpt_path, setup_logger_with_wandb_resume
from regrex.training.run_metadata import RunMetadata
from regrex.training.two_stage import run_second_stage
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _instantiate_callbacks(cfg: DictConfig, ckpt_subdir: str | None = None) -> list:
    """Instantiate callbacks from `cfg.callbacks`.

    When `ckpt_subdir` is given, any callback exposing a `dirpath` (e.g.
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
    """Preflight-validate the `two_stage` config so an invalid setup fails before Stage 1.

    Raises (before any `trainer.fit`) when `two_stage.enabled` but the run cannot perform
    Stage 2: not a finetuning config, or a missing `second_stage_lr` / `second_stage_epochs`.
    A no-op when two-stage is absent or disabled. (The best-Stage-1-checkpoint check can only
    happen after Stage 1 and stays in `run_second_stage`.)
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
    """Run an in-loop test on the best checkpoint only if the model defines `test_step`.

    Held-out prediction/evaluation lives in `regrex/inference.py`; the shared
    [`BaseLightningModule`][regrex.models.lightning_module.BaseLightningModule] has no `test_step`, so for
    the common case this logs a pointer to that entrypoint and skips — avoiding a
    `MisconfigurationException` when a datamodule exposes a test split (e.g. sequence
    regression, whose fold-derived `test` split is a real dataloader).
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
class FitOutcome:
    """What `fit()` trained: the final module (Stage 2's under two-stage), its trainer and data."""

    module: BaseLightningModule
    trainer: L.Trainer
    datamodule: L.LightningDataModule
    metadata: RunMetadata  # the run metadata block every written checkpoint carries


def _preserves_data_targets(checkpoint_target_names: Any, data_target_names: Any) -> bool:
    """Return whether checkpoint targets keep the data's ordered targets for every training species."""
    if isinstance(data_target_names, Mapping):
        return isinstance(checkpoint_target_names, Mapping) and all(
            checkpoint_target_names.get(species) == list(names) for species, names in data_target_names.items()
        )
    return checkpoint_target_names == list(data_target_names)


def _warm_started_resume_hparams(ckpt_path: str | Path, species: Any, data_target_names: Any) -> dict | None:
    """Return a resume checkpoint's hyper-parameters when it came from a warm start with extra species heads.

    A warm start keeps every species head of its source checkpoint while training on a subset, so the saved
    ``target_names`` cover more species than the saved (training) ``species``. Resuming must rebuild that
    architecture rather than one sized to the data. Any other checkpoint returns ``None`` and is restored
    (and validated) as usual.
    """
    run_species = [species] if isinstance(species, str) else list(species)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True).get("hyper_parameters", {})
    saved_names = saved.get("target_names")
    if (
        list(saved.get("species") or []) != run_species
        or not isinstance(saved_names, Mapping)
        or set(saved_names) <= set(run_species)
        or not saved.get("model_config")
        or "_target_" not in saved["model_config"]
    ):
        return None
    if not _preserves_data_targets(saved_names, data_target_names):
        return None
    return saved


def fit(
    cfg: DictConfig,
    *,
    run_dir: Path,
    network: BaseModel | None = None,
    resume: bool = True,
    callbacks: Sequence[L.Callback] = (),
    loss: torch.nn.Module | None = None,
    model_choice: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> FitOutcome:
    """Train and validate one composed training config; the core path behind the CLI and `Training.run`.

    `warm_start_from` strictly reloads a trusted architecture-declared checkpoint
    through Lightning, then trains its network with fresh run components. The
    checkpoint's architecture replaces `cfg.model` in the recorded run config.
    A warm start rejects any resolved full-state resume checkpoint; pass
    `resume=False` to explicitly disable resume.

    Args:
        cfg: Composed `config_train` or `config_finetune` config.
        run_dir: Run output directory, for auto-resume and the W&B run ID.
        network: Live model to train instead of building one from `cfg`; see
            [`BaseLightningModule`][regrex.models.lightning_module.BaseLightningModule]. A two-stage Stage 2
            reloads a new module from the Stage-1 checkpoint, so it does not train *network*.
        resume: Resume from `resume_from_checkpoint` or `<run_dir>/checkpoints/last.ckpt`
            when present (`resolve_ckpt_path()`) and continue the W&B run whose ID
            `<run_dir>/wandb_run_id.txt` saved; `False` starts a fresh run and a fresh W&B run.
        callbacks: Callbacks added to the configured ones.
        loss: Live loss to train with instead of instantiating `cfg.loss`.
        model_choice: Model preset name, for logging only.
        provenance: Caller-owned entries added to the provenance block that every written
            checkpoint carries with the resolved run config (`RunMetadata`).
    """
    is_finetuning = cfg.get("finetuning") is not None
    # A supplied network runs through the finetuning path but need not be pretrained, so logs say "training".
    run_kind = "finetuning" if is_finetuning and network is None else "training"
    warm_start_from = cfg.get("warm_start_from")
    if warm_start_from and (network is not None or is_finetuning):
        msg = "Use warm_start_from without a supplied network or finetuning config."
        logger.error(msg)
        raise ValueError(msg)

    # Preflight: reject an invalid two-stage config now, before Stage 1 spends any compute.
    _validate_two_stage_config(cfg, is_finetuning)

    ckpt_path = resolve_ckpt_path(cfg, run_dir) if resume else None
    if warm_start_from and ckpt_path is not None:
        msg = (
            f"warm_start_from cannot be combined with full-state resume from {ckpt_path}. "
            "Remove warm_start_from to resume, or clear resume_from_checkpoint and use a fresh "
            "checkpoint directory (or pass resume=False) for a weights-only warm start."
        )
        logger.error(msg)
        raise ValueError(msg)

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

    try:
        # Discover model metadata without constructing Zarr datasets before worker launch.
        if isinstance(datamodule, ZarrDataModule):
            datamodule.set_training_requirements(cfg)
            datamodule.begin_validation_run()
            target_names, input_length = datamodule.model_metadata()
        else:
            datamodule.setup(stage="train")
            target_names = datamodule.train_dataset.celltype_names
            input_length = datamodule.input_length

        data_target_names = target_names
        # Use target_names from model config if explicitly set (training only)
        if not is_finetuning and cfg.model.get("target_names") is not None:
            target_names = cfg.model.target_names
            logger.info(f"Using target_names from model config ({len(target_names)} tracks)")
        else:
            logger.info(f"Using target_names from data module ({len(target_names)} tracks)")

        if is_finetuning:
            logger.info(
                f"{run_kind.capitalize()} for {len(target_names)} tracks: "
                f"{list(target_names)[:5]}{'...' if len(target_names) > 5 else ''}"
            )
            if network is None:
                logger.info("Initializing model for finetuning...")
            else:
                logger.info(f"Using the supplied {type(network).__name__}")
            logger.info(f"{run_kind.capitalize()} configuration:")
            pretrained_cfg = cfg.finetuning.get("pretrained_model") or {}  # null: a supplied network
            for key, label in (
                ("name", "Pretrained model"),
                ("model_name", "Pretrained model"),
                ("checkpoint_path", "Checkpoint"),
            ):
                if key in pretrained_cfg:
                    logger.info(f"  {label}: {pretrained_cfg.get(key)}")
                    break
            if cfg.finetuning.get("adapter"):
                logger.info(f"  Head: {cfg.finetuning.adapter.get('_target_')}")
            else:
                logger.info(
                    "  Adapter: none (pretrained model is used unchanged)"
                    if network is None
                    else "  Adapter: none (the supplied network trains as is)"
                )
            freezing = cfg.finetuning.get("freezing") or {}  # null freezing: everything trains
            if "freeze_groups" in freezing:
                logger.info(f"  Freeze groups: {freezing.get('freeze_groups')}")
            elif "unfreeze_groups" in freezing:
                logger.info(f"  Unfreeze groups: {freezing.get('unfreeze_groups')}")
            model_config = cfg.get("model_config", {})
        else:
            logger.info(f"Initializing {model_choice} model in {cfg.mode} mode...")
            model_config = cfg.model

        if warm_start_from:
            source = BaseLightningModule.load_from_checkpoint(
                warm_start_from, map_location="cpu", strict=True, weights_only=False
            )
            model_config = source.hparams["model_config"]
            if not model_config or "_target_" not in model_config:
                msg = "warm_start_from requires a declared model architecture; use finetuning for adapted models."
                logger.error(msg)
                raise ValueError(msg)
            network = source.model
            checkpoint_target_names = network.target_names
            if not _preserves_data_targets(checkpoint_target_names, data_target_names):
                msg = "Warm-start checkpoint must preserve the data's ordered targets for every training species."
                logger.error(msg)
                raise ValueError(msg)
            target_names = checkpoint_target_names
            cfg = DictConfig(OmegaConf.to_container(cfg, resolve=False))
            cfg.model = model_config
            del source
        elif ckpt_path is not None and not is_finetuning and network is None:
            saved = _warm_started_resume_hparams(ckpt_path, cfg.data.species, data_target_names)
            if saved is not None:
                model_config = saved["model_config"]
                target_names = saved["target_names"]
                cfg = DictConfig(OmegaConf.to_container(cfg, resolve=False))
                cfg.model = model_config

        model = BaseLightningModule(
            mode=cfg.mode,
            species=cfg.data.species,
            target_names=target_names,
            model_config=model_config,
            optimizer_config=cfg.optimizer,
            scheduler_config=cfg.get("scheduler"),
            loss_fn_config=None if loss is not None else cfg.get("loss"),  # a live loss is not rebuilt on reload
            learning_rate=cfg.learning_rate,
            train_metrics_config=cfg.metrics.train_metrics,
            val_metrics_config=cfg.metrics.val_metrics,
            finetuning_config=cfg.get("finetuning"),
            input_length=input_length,
            network=network,
            loss_fn=loss,
            regularization_config=cfg.get("regularization"),
        )

        # Instantiate callbacks
        logger.info("Setting up callbacks...")
        metadata = RunMetadata(cfg, extra=provenance)
        callbacks = [metadata, *callbacks]
        configured = [*_instantiate_callbacks(cfg), *callbacks]

        # Instantiate logger (with W&B run continuity when a previous run_id exists)
        lightning_logger = setup_logger_with_wandb_resume(cfg, run_dir, resume=resume)

        # Instantiate trainer
        logger.info("Initializing trainer...")
        trainer = hydra.utils.instantiate(
            cfg.trainer,
            callbacks=configured,
            logger=lightning_logger,
        )

        # Log configuration summary
        logger.info(f"{run_kind.capitalize()} configuration:")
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

        # Fit (Stage 1 when two-stage finetuning is enabled)
        logger.info(f"Starting {run_kind}...")
        # Reseed after construction, so training draws the same stream whether the model was built
        # here, loaded, or supplied already built (Training.run builds it under its own seeded scope).
        L.seed_everything(cfg.seed, workers=True)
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
                    callbacks=[*_instantiate_callbacks(cfg, ckpt_subdir="stage2"), *callbacks],
                    logger=lightning_logger,
                    max_epochs=max_epochs,
                ),
            )

        # Held-out evaluation lives in regrex/inference.py; only run an in-loop test if the
        # model defines a test_step (BaseLightningModule does not).
        _run_inloop_test(trainer, model, datamodule)

        logger.info(f"{run_kind.capitalize()} complete!")

        # Log final checkpoint paths
        if trainer.checkpoint_callback:
            logger.info(f"Best model checkpoint: {trainer.checkpoint_callback.best_model_path}")
            logger.info(f"Last checkpoint: {trainer.checkpoint_callback.last_model_path}")
        return FitOutcome(model, trainer, datamodule, metadata)
    finally:
        if isinstance(datamodule, ZarrDataModule):
            datamodule.end_validation_run()


@hydra.main(version_base=None, config_path=_config_path(), config_name="config_train")
def main(cfg: DictConfig) -> None:
    """Main entry point for training and finetuning."""
    load_dotenv()
    runtime = HydraConfig.get().runtime
    # The "model" defaults key is only present in training configs, not finetuning ones.
    model_choice = runtime.choices.get("model") if cfg.get("finetuning") is None else None
    fit(cfg, run_dir=Path(runtime.output_dir), model_choice=model_choice)


if __name__ == "__main__":
    main()
