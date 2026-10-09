"""Figure output shared by training callbacks: W&B upload, or PNG files next to the run's logs."""

from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import wandb
from lightning.pytorch.loggers import WandbLogger

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

FIGURE_DIRNAME = "figures"


def log_figure(trainer: L.Trainer, key: str, fig: plt.Figure, epoch: int | None = None) -> None:
    """Send ``fig`` to W&B, or save it as a PNG when the run has no W&B logger, then close it.

    W&B loggers receive ``{key: wandb.Image(fig), "epoch": epoch}``. Without one, global rank 0
    writes ``<log dir>/figures/<key>_epoch<epoch>.png`` (``<key>.png`` when ``epoch`` is ``None``).
    The log dir is the first logger's ``log_dir`` (beside ``metrics.csv`` for ``CSVLogger``), else
    ``trainer.default_root_dir``.
    """
    try:
        wandb_loggers = [run_logger for run_logger in trainer.loggers if isinstance(run_logger, WandbLogger)]
        if wandb_loggers:
            payload = {key: wandb.Image(fig)} if epoch is None else {key: wandb.Image(fig), "epoch": epoch}
            for wandb_logger in wandb_loggers:
                wandb_logger.experiment.log(payload)
        elif trainer.is_global_zero:
            _save_png(_figure_dir(trainer), key, fig, epoch)
    finally:
        plt.close(fig)


def _figure_dir(trainer: L.Trainer) -> Path:
    """Return the rank-0 figure directory.

    Reads the logger directly because ``Trainer.log_dir`` broadcasts across ranks and would hang
    when only rank 0 calls it.
    """
    log_dir = getattr(trainer.loggers[0], "log_dir", None) if trainer.loggers else None
    return Path(log_dir or trainer.default_root_dir) / FIGURE_DIRNAME


def _save_png(figure_dir: Path, key: str, fig: plt.Figure, epoch: int | None) -> None:
    if not figure_dir.exists():
        figure_dir.mkdir(parents=True)
        logger.info("No W&B logger: saving callback figures to %s", figure_dir)
    filename = f"{key}.png" if epoch is None else f"{key}_epoch{epoch:03d}.png"
    fig.savefig(figure_dir / filename, bbox_inches="tight")
