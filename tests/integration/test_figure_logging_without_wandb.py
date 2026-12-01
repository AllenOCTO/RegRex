"""Figure callbacks without W&B save PNG files beside the run's CSV metrics."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

import regrex.train as train_module
from regrex.data.storage.annotation_access import add_annotation_variable
from regrex.data.storage.target_storage import publish_target_metadata
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"


def test_fit_without_wandb_saves_task_figures_beside_metrics(tmp_path):
    """``~logger`` leaves Lightning's default ``CSVLogger``; validation must not crash in ``visualize_tracks``."""
    # 20 rows on chr1..chr20: chr8 and chr18 are the packaged validation chromosomes.
    store = make_store(tmp_path / "toy.zarr", species="Homo_sapiens", n_sequences=20, input_length=128, output_bins=1)
    # make_store generates continuous random targets; this fixture's tracks are unstranded.
    publish_target_metadata(store, "Homo_sapiens", {"target": {"kind": "continuous"}})
    add_annotation_variable(
        store,
        "Homo_sapiens",
        "tracks",
        "strand",
        [".", "."],
        description="Synthetic unstranded tracks.",
        role="strand",
    )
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
        train_module.main(cfg)
    finally:
        HydraConfig.instance().cfg = None

    run_dir = tmp_path / "run"
    assert list((run_dir / "checkpoints").glob("*.ckpt"))
    log_dir = run_dir / "lightning_logs" / "version_0"
    assert (log_dir / "metrics.csv").is_file()
    figures = {path.name for path in (log_dir / "figures").iterdir()}
    assert "val__correlation_heatmap_epoch000.png" in figures
    assert "val__predictions__sample_0_epoch000.png" in figures
