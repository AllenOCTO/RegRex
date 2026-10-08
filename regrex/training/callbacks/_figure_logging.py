"""Shared logger lookup for callbacks that upload ``wandb.Image`` figures."""

from typing import Any

import lightning as L

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def figure_experiment(trainer: L.Trainer) -> Any | None:
    """Return the logger experiment when it accepts W&B-style ``log(payload)`` calls.

    Figure callbacks send ``{"key": wandb.Image(fig), ...}`` payloads. Loggers
    without that API, such as ``CSVLogger`` (scalar metrics only), return
    ``None`` so the caller skips the upload instead of crashing the run.
    """
    if trainer.logger is None:
        return None
    experiment = getattr(trainer.logger, "experiment", None)
    return experiment if callable(getattr(experiment, "log", None)) else None


def warn_if_figures_dropped(trainer: L.Trainer, callback_name: str) -> None:
    """Warn once per run that a configured logger cannot receive this callback's figures."""
    if trainer.logger is not None and figure_experiment(trainer) is None:
        logger.warning(
            "%s: logger %s cannot store figures; figures will not be logged. Use logger=wandb or remove this callback.",
            callback_name,
            type(trainer.logger).__name__,
        )
