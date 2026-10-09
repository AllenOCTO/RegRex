"""Tests for the shared callback figure output."""

from types import SimpleNamespace

import lightning as L
import matplotlib.pyplot as plt
from lightning.pytorch.loggers import CSVLogger

from regrex.training.callbacks._figure_logging import log_figure


def _figure() -> plt.Figure:
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    return fig


def _trainer(tmp_path, logger) -> L.Trainer:
    return L.Trainer(accelerator="cpu", devices=1, logger=logger, default_root_dir=tmp_path)


def test_without_logger_saves_png_under_default_root_dir_and_closes_figure(tmp_path):
    trainer = _trainer(tmp_path, logger=False)
    fig = _figure()

    log_figure(trainer, "val__correlation_heatmap", fig, epoch=2)
    log_figure(trainer, "lr_finder_curve", _figure())

    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == [
        "lr_finder_curve.png",
        "val__correlation_heatmap_epoch002.png",
    ]
    assert not plt.fignum_exists(fig.number)


def test_csv_logger_saves_png_beside_metrics(tmp_path):
    csv_logger = CSVLogger(tmp_path / "logs")
    trainer = _trainer(tmp_path, logger=csv_logger)

    log_figure(trainer, "val__predictions__sample_0", _figure(), epoch=0)

    assert (
        tmp_path / "logs" / "lightning_logs" / "version_0" / "figures" / "val__predictions__sample_0_epoch000.png"
    ).is_file()


def test_wandb_logger_receives_image_and_no_file_is_written(tmp_path, wandb_logger_spy):
    wandb_logger = wandb_logger_spy
    trainer = _trainer(tmp_path, logger=[CSVLogger(tmp_path / "logs"), wandb_logger])

    log_figure(trainer, "val__correlation_heatmap", _figure(), epoch=3)
    log_figure(trainer, "lr_finder_curve", _figure())

    assert [sorted(payload) for payload in wandb_logger.spy.logged] == [
        ["epoch", "val__correlation_heatmap"],
        ["lr_finder_curve"],
    ]
    assert wandb_logger.spy.logged[0]["epoch"] == 3
    assert not list(tmp_path.rglob("*.png"))


def test_non_zero_rank_without_wandb_writes_nothing(tmp_path):
    trainer = SimpleNamespace(loggers=[], is_global_zero=False, default_root_dir=tmp_path)
    fig = _figure()

    log_figure(trainer, "val__correlation_heatmap", fig, epoch=0)  # type: ignore[arg-type]

    assert not list(tmp_path.iterdir())
    assert not plt.fignum_exists(fig.number)
