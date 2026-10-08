"""Figure callbacks with a logger that cannot store figures (Lightning's default without W&B)."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

import regrex.train as train_module
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"


def test_fit_without_wandb_keeps_the_task_plotting_callbacks_and_skips_their_figures(tmp_path, caplog):
    """``~logger`` leaves Lightning's default logger; validation used to crash in ``visualize_tracks``."""
    # 20 rows on chr1..chr20: chr8 and chr18 are the packaged validation chromosomes.
    store = make_store(tmp_path / "toy.zarr", species="Homo_sapiens", n_sequences=20, input_length=128, output_bins=1)
    overrides = [
        "model=dilated_cnn",
        "datamodule=scalar",
        "task=peak_regression_poisson",  # enables visualize_tracks and correlation_heatmap
        "~logger",
        f"data.zarr_root={store}",
        "data.num_workers=0",
        "data.pin_memory=false",
        "data.batch_size=4",
        "data.drop_last=false",
        "model.input_length=128",
        "model.first_conv_filters=8",
        "model.first_conv_filter_size=5",
        "model.n_dil_layers=1",
        "model.num_filters=8",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
        "trainer.precision=32",
        "trainer.max_epochs=1",
        "trainer.enable_progress_bar=false",
        "matmul_precision=null",
    ]
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name="config_train", overrides=overrides, return_hydra_config=True)
    assert cfg.callbacks.visualize_tracks is not None and cfg.callbacks.correlation_heatmap is not None
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(tmp_path / "run")
    HydraConfig.instance().set_config(cfg)
    try:
        with caplog.at_level("WARNING"):
            train_module.main(cfg)
    finally:
        HydraConfig.instance().cfg = None

    assert list((tmp_path / "run" / "checkpoints").glob("*.ckpt"))
    for callback in ("VisualizeTracksCallback", "CorrelationHeatmapCallback"):
        assert f"{callback}: logger" in caplog.text and "cannot store figures" in caplog.text


@pytest.mark.parametrize("has_log", [True, False])
def test_figure_experiment_requires_a_log_method(has_log):
    from types import SimpleNamespace

    from regrex.training.callbacks._figure_logging import figure_experiment

    experiment = SimpleNamespace(log=lambda payload: None) if has_log else SimpleNamespace()
    trainer = SimpleNamespace(logger=SimpleNamespace(experiment=experiment))
    assert (figure_experiment(trainer) is experiment) is has_log  # type: ignore[arg-type]
    assert figure_experiment(SimpleNamespace(logger=None)) is None  # type: ignore[arg-type]
