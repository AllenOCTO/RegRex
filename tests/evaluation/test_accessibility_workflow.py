"""Run the accessibility report through the public evaluate entry point on real stored data.

A schema-stamped store and a tiny trained DilatedCNN checkpoint go through
``regrex.evaluate.main`` with the shipped ``eval=example_accessibility`` manifest:
real model loading, datamodule composition, inference, cache miss and hit, metrics
and written artifacts. Expected numbers come from the store and the checkpoint
directly, not from the evaluator.
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from omegaconf import DictConfig
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from regrex._config.hydra import _compose_config
from regrex.data.targets.target_transforms import build_target_transform
from regrex.evaluate import main
from regrex.models.lightning_module import BaseLightningModule
from regrex.models.model_zoo import load_model
from tests.data.store_helpers import make_store

SPECIES = "Homo_sapiens"
TRACKS = ("celltype_A", "celltype_B", "celltype_C")
INPUT_LENGTH = 64
N_TEST = 12
SQUASH = {"name": "borzoi_squashed_scale", "params": {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128}}


def _sequences() -> pd.DataFrame:
    """Two train, two val and N_TEST test windows on the demo datamodule's split chromosomes."""
    chromosomes = ["chr20", "chr20", "chr21", "chr21", *(["chr22"] * N_TEST)]
    starts = np.arange(len(chromosomes), dtype=np.int64) * 1000
    return pd.DataFrame(
        {
            "id": [f"peak_{i}" for i in range(len(chromosomes))],
            "chromosome": chromosomes,
            "start": starts,
            "end": starts + INPUT_LENGTH,
        }
    )


def _write_store(directory: Path, track_ids: tuple[str, ...]) -> str:
    return make_store(
        directory / "dataset.zarr",
        species=SPECIES,
        input_length=INPUT_LENGTH,
        output_bins=1,
        track_ids=track_ids,
        sequences=_sequences(),
        seed=3,
    )


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _write_store(tmp_path_factory.mktemp("store"), TRACKS)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny DilatedCNN trained for one step and saved by Lightning, as a real run would."""
    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species=SPECIES,
        target_names=list(TRACKS),
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": INPUT_LENGTH,
            "output_bins": 1,
            "first_conv_filters": 4,
            "first_conv_filter_size": 3,
            "first_conv_pool": None,
            "first_conv_activation": None,
            "first_conv_normalization": None,
            "first_conv_dropout": None,
            "n_dil_layers": 1,
            "num_filters": 4,
            "filter_size": 3,
            "activation": None,
            "normalization": None,
            "dropout": None,
            "output_activation": {"_target_": "torch.nn.Softplus"},
            "dense_bias": True,
        },
        optimizer_config={"_target_": "torch.optim.Adam"},
        scheduler_config={"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        input_length=INPUT_LENGTH,
    )
    batches = [
        {
            "seq": torch.randint(0, 4, (INPUT_LENGTH,)),
            "target": torch.rand(1, len(TRACKS)),
            "content_mask": torch.ones(INPUT_LENGTH, dtype=torch.bool),
        }
        for _ in range(2)
    ]
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=DataLoader(batches, batch_size=2))
    path = tmp_path_factory.mktemp("ckpt") / "tiny_dilated_cnn.ckpt"
    trainer.save_checkpoint(path)
    return path


def _override_value(value: object) -> str:
    """Spell a Python value in Hydra's override grammar."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {_override_value(item)}" for key, item in value.items()) + "}"
    if isinstance(value, str):
        return f"'{value}'"
    return str(value)


def _compose(checkpoint: Path, store: str, run_dir: Path, **entry_overrides: object) -> DictConfig:
    """The shipped example manifest, pointed at the test checkpoint and store through CLI-style overrides."""
    entry_overrides = {"data_overrides": {"zarr_root": store, "num_workers": 0, "batch_size": 5}, **entry_overrides}
    return _compose_config(
        "config_evaluate",
        overrides=[
            "eval=example_accessibility",
            f"eval.manifest.entries.0.model={checkpoint}",
            f"output_dir={run_dir / 'out'}",
            f"cache_dir={run_dir / 'cache'}",
            *(f"++eval.manifest.entries.0.{key}={_override_value(value)}" for key, value in entry_overrides.items()),
        ],
    )


def _run(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    main(cfg)
    summary = pd.read_parquet(next(Path(cfg.output_dir).rglob("*.parquet")))
    reports = list((Path(cfg.output_dir) / "accessibility").glob("*/per_track_metrics.csv"))
    assert len(reports) <= 1
    return summary, pd.read_csv(reports[0]) if reports else None


def _paired_values(store: str, checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    """Measured ``(N_TEST, C)`` targets of the chr22 rows and the checkpoint's own predictions for them."""
    root = zarr.open(store, mode="r")
    rows = np.flatnonzero(_sequences()["chromosome"].to_numpy() == "chr22")
    measured = np.asarray(root[f"{SPECIES}/target"][rows][:, 0, :], dtype=np.float64)
    model = load_model(str(checkpoint), device="cpu")
    with torch.no_grad():
        predicted = model(torch.from_numpy(np.asarray(root[f"{SPECIES}/seq"][rows])).long())
    assert predicted.shape == (N_TEST, 1, len(TRACKS))
    return measured, predicted[:, 0, :].double().numpy()


def _rows(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    return summary[summary["metric"] == metric].reset_index(drop=True)


def test_report_runs_through_the_public_entry_point_and_reuses_its_cache(
    checkpoint: Path, store: str, tmp_path: Path
) -> None:
    cfg = _compose(checkpoint, store, tmp_path)
    summary, per_track = _run(cfg)
    assert per_track is not None

    measured, predicted = _paired_values(store, checkpoint)
    assert per_track["track"].tolist() == list(TRACKS)
    assert per_track["n_peaks"].tolist() == [N_TEST] * len(TRACKS)
    for index, track in enumerate(TRACKS):
        expected_r = pearsonr(np.log1p(measured[:, index]), np.log1p(predicted[:, index])).statistic
        expected_rho = spearmanr(measured[:, index], predicted[:, index]).statistic
        assert per_track.loc[index, "pearson"] == pytest.approx(expected_r, abs=1e-6), track
        assert per_track.loc[index, "spearman"] == pytest.approx(expected_rho, abs=1e-6), track
        assert per_track.loc[index, "mae"] == pytest.approx(
            np.abs(np.log1p(predicted[:, index]) - np.log1p(measured[:, index])).mean(), abs=1e-6
        )

    # The ordinary Stage 1 rows keep their own population (no log1p) and space.
    generic = _rows(summary, "pearson_across_batch")
    assert generic["reporting_space"].tolist() == ["model"]
    assert generic.loc[0, "target_names"].tolist() == list(TRACKS)
    expected_pearson = np.mean([pearsonr(measured[:, c], predicted[:, c]).statistic for c in range(len(TRACKS))])
    assert generic.loc[0, "mean"] == pytest.approx(expected_pearson, abs=1e-5)
    expected_spearman = np.mean([spearmanr(measured[:, c], predicted[:, c]).statistic for c in range(len(TRACKS))])
    assert _rows(summary, "spearman_per_target").loc[0, "mean"] == pytest.approx(expected_spearman, abs=1e-6)
    assert set(summary["metric"]) >= {"mae", "mse"}
    report_rows = summary[summary["metric"].str.startswith("accessibility_")]
    assert sorted(report_rows["metric"]) == ["accessibility_pearson", "accessibility_spearman"]
    assert set(report_rows["reporting_space"]) == {"log1p(model)"}
    assert _rows(summary, "accessibility_pearson").loc[0, "median"] == pytest.approx(per_track["pearson"].median())

    report_dir = next((Path(cfg.output_dir) / "accessibility").iterdir())
    written = {path.name for path in report_dir.iterdir()}
    assert {"correlation_heatmap.png", "correlation_heatmap.pdf", "scatter.png", "metadata.json"} <= written
    combined = pd.read_csv(report_dir / "combined_correlations.csv", index_col="track")
    assert combined.index.tolist() == list(TRACKS)
    np.testing.assert_allclose(np.diag(combined.to_numpy()), per_track["pearson"].to_numpy(), atol=1e-6)

    # Second run: the cache is reused, nothing is recomputed and the report is reproduced exactly.
    (cache_file,) = list(Path(cfg.cache_dir).glob("*.npz"))
    before = cache_file.stat().st_mtime_ns
    summary_again, per_track_again = _run(cfg)
    assert cache_file.stat().st_mtime_ns == before
    pd.testing.assert_frame_equal(per_track_again, per_track)
    pd.testing.assert_frame_equal(summary_again.drop(columns="target_names"), summary.drop(columns="target_names"))


def test_target_panels_share_full_prediction_cache_without_overwriting_reports(
    checkpoint: Path, store: str, tmp_path: Path
) -> None:
    selected = ["celltype_C", "celltype_A"]
    cfg = _compose(checkpoint, store, tmp_path, eval_tracks=selected)
    summary, per_track = _run(cfg)
    assert per_track is not None
    assert per_track["track"].tolist() == selected
    assert all(names.tolist() == selected for names in summary["target_names"])
    assert summary["n_tracks"].tolist() == [2] * len(summary)

    measured, predicted = _paired_values(store, checkpoint)
    expected = np.mean([spearmanr(measured[:, c], predicted[:, c]).statistic for c in (2, 0)])
    assert _rows(summary, "spearman_per_target").loc[0, "mean"] == pytest.approx(expected, abs=1e-6)

    (cache_file,) = list(Path(cfg.cache_dir).glob("*.npz"))
    before = cache_file.stat().st_mtime_ns
    with np.load(cache_file) as cache:
        assert cache["target_names"].tolist() == list(TRACKS)
        assert cache["preds"].shape[-1] == len(TRACKS)

    main(_compose(checkpoint, store, tmp_path, eval_tracks=["celltype_B", "celltype_A"]))
    assert cache_file.stat().st_mtime_ns == before
    reports = list((Path(cfg.output_dir) / "accessibility").glob("*/per_track_metrics.csv"))
    assert len(reports) == 2
    assert {tuple(pd.read_csv(path)["track"]) for path in reports} == {
        ("celltype_C", "celltype_A"),
        ("celltype_B", "celltype_A"),
    }


def test_generic_rows_do_not_depend_on_the_report(checkpoint: Path, store: str, tmp_path: Path) -> None:
    with_report, per_track = _run(_compose(checkpoint, store, tmp_path / "on"))
    without_report, no_report = _run(_compose(checkpoint, store, tmp_path / "off", accessibility=None))
    assert per_track is not None and no_report is None
    assert not (Path(tmp_path / "off" / "out") / "accessibility").exists()
    generic = with_report[~with_report["metric"].str.startswith("accessibility_")]
    pd.testing.assert_frame_equal(
        generic.drop(columns="target_names").reset_index(drop=True),
        without_report.drop(columns="target_names").reset_index(drop=True),
    )


def test_transform_settings_relabel_and_rescale_the_report(checkpoint: Path, store: str, tmp_path: Path) -> None:
    measured, predicted = _paired_values(store, checkpoint)
    plain, native = _run(_compose(checkpoint, store, tmp_path / "native", accessibility={"log_transform": False}))
    assert native is not None
    assert set(plain[plain["metric"].str.startswith("accessibility_")]["reporting_space"]) == {"model"}
    for index in range(len(TRACKS)):
        assert native.loc[index, "pearson"] == pytest.approx(
            pearsonr(measured[:, index], predicted[:, index]).statistic, abs=1e-6
        )

    coverage_summary, coverage = _run(_compose(checkpoint, store, tmp_path / "coverage", inverse_transform=SQUASH))
    assert coverage is not None
    assert set(_rows(coverage_summary, "pearson_across_batch")["reporting_space"]) == {"coverage"}
    assert set(_rows(coverage_summary, "accessibility_pearson")["reporting_space"]) == {"log1p(coverage)"}
    # Pin the reported values to the configured transform applied exactly once. Ranks alone would
    # pass under a wrong scale or a double inversion; these numbers would not.
    inverse = build_target_transform(SQUASH, TRACKS).inverse
    as_coverage = [
        np.log1p(inverse(torch.from_numpy(values).unsqueeze(1)).squeeze(1).numpy()) for values in (measured, predicted)
    ]
    for index in range(len(TRACKS)):
        assert coverage.loc[index, "pearson"] == pytest.approx(
            pearsonr(as_coverage[0][:, index], as_coverage[1][:, index]).statistic, abs=1e-6
        )
    # The transform is monotone, so ranks survive it while Pearson moves.
    _, model_space = _run(_compose(checkpoint, store, tmp_path / "model"))
    assert model_space is not None
    np.testing.assert_allclose(coverage["spearman"], model_space["spearman"], atol=1e-9)
    assert not np.allclose(coverage["pearson"], model_space["pearson"])
    assert coverage["n_peaks"].tolist() == [N_TEST] * len(TRACKS)


@pytest.mark.parametrize(
    "track_ids",
    [("celltype_B", "celltype_A", "celltype_C"), ("celltype_A", "celltype_B")],
    ids=["reordered", "subset"],
)
def test_mismatched_store_is_rejected_before_any_prediction(
    checkpoint: Path, tmp_path: Path, track_ids: tuple[str, ...]
) -> None:
    other = _write_store(tmp_path / "other", track_ids)
    cfg = _compose(checkpoint, other, tmp_path)
    with pytest.raises(ValueError, match="vocabulary/order mismatch"):
        main(cfg)
    assert not list(Path(cfg.cache_dir).glob("*.npz"))
    assert not (Path(cfg.output_dir) / "accessibility").exists()
