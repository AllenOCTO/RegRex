"""Utilities for checkpoint auto-resume and W&B run continuity.

These helpers are shared by training runs (``train.py``) and fine-tuning runs (``train.py --config-name config_finetune``). They use the
Hydra output directory (stable per experiment name) to locate checkpoints and
persist W&B run IDs so that restarts resume seamlessly.

The Hydra runtime output directory is looked up internally via
``HydraConfig.get()``, so these helpers must be called from within a
``@hydra.main`` entry point.
"""

from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_WANDB_RUN_ID_FILENAME = "wandb_run_id.txt"


def _load_checkpoint(checkpoint_path: Path | str) -> dict:
    """Load a Lightning checkpoint on CPU.

    Args:
        checkpoint_path: Lightning checkpoint to load.

    Returns:
        Deserialized checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the checkpoint is not a dictionary.
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        logger.error("Checkpoint does not exist: %s", path)
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        logger.error("Expected checkpoint dictionary at %s, got %s", path, type(checkpoint).__name__)
        raise ValueError(f"Expected checkpoint dictionary, got {type(checkpoint).__name__}")
    return checkpoint


def load_checkpoint_hparams(checkpoint_path: Path | str) -> dict:
    """Load saved Lightning hyperparameters without restoring training state.

    Args:
        checkpoint_path: Lightning checkpoint containing ``hyper_parameters``.

    Returns:
        Saved hyperparameter dictionary.

    Raises:
        ValueError: If ``hyper_parameters`` is absent or malformed.
    """
    checkpoint = _load_checkpoint(checkpoint_path)
    hparams = checkpoint.get("hyper_parameters")
    if not isinstance(hparams, dict):
        logger.error("Checkpoint %s has no hyper_parameters dictionary", checkpoint_path)
        raise ValueError("Checkpoint has no hyper_parameters dictionary")
    return hparams


def apply_warm_start(model: torch.nn.Module, checkpoint_path: Path | str) -> None:
    """Load model weights while leaving optimizer and step state fresh.

    Args:
        model: Lightning module whose parameters should be initialized.
        checkpoint_path: Lightning checkpoint containing a ``state_dict``.

    Raises:
        ValueError: If ``state_dict`` is absent or malformed.
    """
    checkpoint = _load_checkpoint(checkpoint_path)
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        logger.error("Checkpoint %s has no state_dict dictionary", checkpoint_path)
        raise ValueError("Checkpoint has no state_dict dictionary")

    logger.info("Warm-starting weights from checkpoint: %s", Path(checkpoint_path).expanduser().resolve())
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        logger.warning("Warm start missing keys: %s", incompatible.missing_keys)
    if incompatible.unexpected_keys:
        logger.warning("Warm start unexpected keys: %s", incompatible.unexpected_keys)


def _get_run_dir() -> Path:
    """Return the current Hydra runtime output directory as a ``Path``."""
    return Path(HydraConfig.get().runtime.output_dir)


def resolve_ckpt_path(cfg: DictConfig, run_dir: Path | None = None) -> str | None:
    """Return the resolved (absolute) checkpoint path to resume from, or ``None``.

    Resolution order:

    1. ``resume_from_checkpoint`` config key — resolved to an absolute path
       when set.
    2. ``<callbacks.model_checkpoint.dirpath>/last.ckpt`` — used when the
       ModelCheckpoint callback has a custom ``dirpath`` and the file exists.
    3. ``<hydra_output_dir>/checkpoints/last.ckpt`` — used when present and
       ``resume_from_checkpoint`` is not set.
    4. ``None`` — no existing checkpoint; training starts from scratch.

    Args:
        cfg: Hydra config with an optional ``resume_from_checkpoint`` key.
        run_dir: Run output directory; defaults to Hydra's runtime output directory.

    Returns:
        Resolved absolute path string of the checkpoint to resume, or ``None``.
    """
    explicit: str | None = cfg.get("resume_from_checkpoint", None)
    if explicit is not None and str(explicit).strip():
        resolved = str(Path(explicit).resolve())
        logger.info(f"Resuming from explicit checkpoint: {resolved}")
        return resolved

    # Check custom dirpath from ModelCheckpoint callback config
    ckpt_dirpath = OmegaConf.select(cfg, "callbacks.model_checkpoint.dirpath", default=None)
    if ckpt_dirpath and str(ckpt_dirpath).strip():
        stripped_ckpt_dirpath = str(ckpt_dirpath).strip()
        custom_last_ckpt = Path(stripped_ckpt_dirpath).expanduser() / "last.ckpt"
        if custom_last_ckpt.exists():
            resolved = str(custom_last_ckpt.resolve())
            logger.info(f"Auto-resuming from checkpoint dirpath: {resolved}")
            return resolved

    last_ckpt = (Path(run_dir or _get_run_dir()) / "checkpoints" / "last.ckpt").resolve()
    if last_ckpt.exists():
        logger.info(f"Auto-resuming from last checkpoint: {last_ckpt}")
        return str(last_ckpt)

    logger.info("No checkpoint found, starting training from scratch.")
    return None


def save_wandb_run_id(run_dir: Path | str, run_id: str) -> None:
    """Persist a W&B run ID to ``<run_dir>/wandb_run_id.txt``.

    Args:
        run_dir: Experiment run directory where ``wandb_run_id.txt`` is written.
        run_id: W&B run ID string returned by ``wandb.run.id``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / _WANDB_RUN_ID_FILENAME).write_text(run_id)


def get_wandb_run_id(run_dir: Path | str) -> str | None:
    """Read a previously-saved W&B run ID from ``<run_dir>/wandb_run_id.txt``.

    Args:
        run_dir: Experiment run directory where ``wandb_run_id.txt`` may exist.

    Returns:
        The run ID string, or ``None`` if the file does not exist.
    """
    run_id_file = Path(run_dir) / _WANDB_RUN_ID_FILENAME
    if run_id_file.exists():
        return run_id_file.read_text().strip()
    return None


def setup_logger_with_wandb_resume(
    cfg: DictConfig, run_dir: Path | None = None, *, resume: bool = True
) -> object | None:
    """Instantiate the Lightning logger with W&B run continuity support.

    If ``<run_dir>/wandb_run_id.txt`` exists and *resume* is true, the same W&B run is
    continued (``id=<saved_id>``, ``resume="allow"``); a fresh run (``resume=False``)
    ignores a saved ID and starts a new W&B run.  After creating the
    logger, the run ID is written to the file so that the next restart can
    pick it up.

    Hyperparameters are logged to the logger before returning.

    Args:
        cfg: Hydra config with ``logger`` and any other keys that should be
            logged as hyperparameters.
        run_dir: Run output directory; defaults to Hydra's runtime output directory.
        resume: Whether a saved W&B run ID continues that run.

    Returns:
        Instantiated Lightning logger, or ``None`` when ``cfg.logger`` is not
        set.
    """
    if not cfg.get("logger"):
        return None

    log = setup_logger(__name__)
    log.info("Setting up logger...")

    run_dir = Path(run_dir or _get_run_dir())
    is_wandb = cfg.logger.get("_target_") == "lightning.pytorch.loggers.WandbLogger"

    if is_wandb:
        existing_run_id = get_wandb_run_id(run_dir) if resume else None
        if existing_run_id:
            log.info(f"Resuming W&B run: {existing_run_id}")
            lightning_logger = hydra.utils.instantiate(
                cfg.logger,
                id=existing_run_id,
                resume="allow",
            )
        else:
            lightning_logger = hydra.utils.instantiate(cfg.logger)
    else:
        lightning_logger = hydra.utils.instantiate(cfg.logger)

    if lightning_logger is None:
        return None

    lightning_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    if is_wandb:
        # Persist run ID for future restarts.  Accessing .experiment triggers
        # wandb.init; any failure (e.g. offline / no W&B key) is non-fatal.
        try:
            run_id = lightning_logger.experiment.id
            if callable(run_id):
                run_id = run_id()
            if not isinstance(run_id, str):
                raise TypeError(f"Expected W&B run ID string, got {type(run_id).__name__}")
            save_wandb_run_id(run_dir, run_id)
            log.info(f"W&B run ID saved: {run_id}")
        except Exception as exc:  # pragma: no cover
            log.warning(f"Could not save W&B run ID: {exc}")

    return lightning_logger
