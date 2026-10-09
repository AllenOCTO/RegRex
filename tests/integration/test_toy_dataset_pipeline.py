"""
Integration tests: end-to-end toy dataset pipeline.

Builds the synthetic FASTA + bigWig + BED → zarr toy dataset with
``scripts/create_toy_dataset.py`` (no mocks of preprocessing), then loads it
through the same Hydra presets and ``ZarrDataModule`` path that ``train.py``
uses, checking the (B, L) / (B, output_bins, C) shape contracts and that the narrow preset trains a DilatedCNN step
and the wide preset yields binned targets.

Run (excluding from the default suite when needed):
    uv run pytest tests/integration/test_toy_dataset_pipeline.py \
        -m "integration" -q --no-cov --tb=short
"""

import importlib.util
import sys
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
import zarr
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from regrex import _config
from regrex.models.lightning_module import BaseLightningModule
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

_SCRIPT = Path(__file__).parents[2] / "scripts" / "create_toy_dataset.py"
_spec = importlib.util.spec_from_file_location("create_toy_dataset", _SCRIPT)
create_toy_dataset = importlib.util.module_from_spec(_spec)
sys.modules["create_toy_dataset"] = create_toy_dataset
_spec.loader.exec_module(create_toy_dataset)

# ── Test-dataset sizing ────────────────────────────────────────────────────────
# Chromosomes are intentionally smaller than the script defaults so the fixture
# completes quickly in CI; window lengths and bin sizes are the script's own.
_CHROM_SIZES: dict[str, int] = {
    "chrA": 100_000,  # training chromosome (conf/datamodule/synthetic_toy.yaml)
    "chrB": 100_000,  # validation chromosome
    "chrC": 100_000,  # test chromosome
}
_SEED: int = 42
_N_TRACKS: int = create_toy_dataset.N_BIGWIG_TRACKS
_TRACK_NAMES: list[str] = [f"track{i + 1}" for i in range(_N_TRACKS)]
_SPECIES: str = create_toy_dataset.SPECIES

_NARROW_SEQ_LEN: int = create_toy_dataset.NARROW_SEQ_LEN
_NARROW_OUTPUT_BINS: int = 1  # BED-region mode, no bin_size
_WIDE_SEQ_LEN: int = create_toy_dataset.WIDE_SEQ_LEN
_WIDE_OUTPUT_BINS: int = _WIDE_SEQ_LEN // create_toy_dataset.WIDE_BIN_SIZE

# Shrink the DilatedCNN preset so one CPU training step stays fast.
_SMALL_DILATED_CNN = ["model.first_conv_filters=16", "model.num_filters=16", "model.n_dil_layers=2"]


def _build(output_dir: Path) -> dict[str, Path]:
    create_toy_dataset.build(output_dir, chrom_sizes=_CHROM_SIZES, seed=_SEED, n_workers=1)
    return {"narrow": output_dir / "narrow" / "narrow.zarr", "wide": output_dir / "wide" / "wide.zarr"}


def _compose(preset: str, zarr_root: Path, overrides: list[str] | None = None) -> DictConfig:
    """Compose ``config_train`` with the toy presets, as ``train.py`` would."""
    with initialize_config_dir(config_dir=_config._config_path(), version_base=None):
        return compose(
            config_name="config_train",
            overrides=[
                f"data=synthetic_toy_{preset}",
                "datamodule=synthetic_toy",
                f"data.zarr_root={zarr_root}",
                "data.num_workers=0",
                "name=toy_pipeline",
                *(overrides or []),
            ],
        )


def _datamodule(cfg: DictConfig):
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="train")
    return datamodule


# ── Session fixture — built once, shared by all tests ─────────────────────────


@pytest.fixture(scope="session")
def toy_zarr_roots(tmp_path_factory) -> dict[str, Path]:
    """Build narrow and wide toy zarr stores into a not-yet-existing directory."""
    return _build(tmp_path_factory.mktemp("toy_pipeline") / "toy_dataset")


class _MockBinnedModel(torch.nn.Module):
    """Minimal stand-in for a binned-output model; validates pipeline shapes."""

    def __init__(self, output_bins: int, n_tracks: int) -> None:
        super().__init__()
        self.output_bins = output_bins
        self.n_tracks = n_tracks
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return self.scale.abs() * torch.ones(B, self.output_bins, self.n_tracks)


# ── Tests ──────────────────────────────────────────────────────────────────────


@pytest.mark.integration
@pytest.mark.slow
class TestNarrowPreset:
    """Narrow preset: FASTA+bigWig+BED → zarr with output_bins=1 (DilatedCNN)."""

    def test_datamodule_batch_shapes(self, toy_zarr_roots):
        cfg = _compose("narrow", toy_zarr_roots["narrow"])
        datamodule = _datamodule(cfg)
        assert len(datamodule.train_dataset) > 0, "No training windows found — check BED / split config"
        assert datamodule.val_dataset is not None and len(datamodule.val_dataset) > 0

        batch = next(iter(datamodule.train_dataloader()))
        B = cfg.data.batch_size
        assert batch["seq"].shape == (B, _NARROW_SEQ_LEN)
        assert batch["seq"].dtype in (torch.int32, torch.int64)
        assert batch["target"].shape == (B, _NARROW_OUTPUT_BINS, _N_TRACKS)
        assert batch["target"].dtype == torch.float32

    def test_track_names_come_from_bigwigs(self, toy_zarr_roots):
        datamodule = _datamodule(_compose("narrow", toy_zarr_roots["narrow"]))
        assert list(datamodule.train_dataset.celltype_names) == _TRACK_NAMES

    def test_sequence_values_in_valid_range(self, toy_zarr_roots):
        datamodule = _datamodule(_compose("narrow", toy_zarr_roots["narrow"]))
        seq = datamodule.train_dataset[0]["seq"]
        assert seq.min() >= PADDING_INDEX, f"Sequence index below PADDING_INDEX ({PADDING_INDEX}): {seq.min()}"
        assert seq.max() <= N_INDEX, f"Sequence index above N_INDEX ({N_INDEX}): {seq.max()}"

    def test_dilated_cnn_trains_from_hydra_presets(self, toy_zarr_roots, tmp_path):
        cfg = _compose(
            "narrow", toy_zarr_roots["narrow"], ["model=dilated_cnn", "task=peak_regression", *_SMALL_DILATED_CNN]
        )
        datamodule = _datamodule(cfg)
        model = BaseLightningModule(
            mode=cfg.mode,
            species=cfg.data.species,
            target_names=datamodule.train_dataset.celltype_names,
            model_config=cfg.model,
            optimizer_config=cfg.optimizer,
            scheduler_config=cfg.scheduler,
            loss_fn_config=cfg.loss,
            learning_rate=cfg.learning_rate,
            train_metrics_config=cfg.metrics.train_metrics,
            val_metrics_config=cfg.metrics.val_metrics,
        )
        before = [p.detach().clone() for p in model.parameters()]

        trainer = hydra.utils.instantiate(
            cfg.trainer,
            accelerator="cpu",
            devices=1,
            precision="32-true",
            fast_dev_run=1,
            logger=False,
            callbacks=[],
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(model, datamodule=datamodule)

        assert any(not torch.equal(b, a) for b, a in zip(before, model.parameters(), strict=True)), (
            "No parameter changed after one DilatedCNN training step"
        )


@pytest.mark.integration
@pytest.mark.slow
class TestWidePreset:
    """Wide preset: FASTA+bigWig+BED → zarr with a generic binned-output preset (output_bins=128)."""

    def test_datamodule_batch_shapes(self, toy_zarr_roots):
        # The small test chromosomes hold fewer wide windows than the preset batch size.
        cfg = _compose("wide", toy_zarr_roots["wide"], ["data.batch_size=4"])
        datamodule = _datamodule(cfg)
        assert len(datamodule.train_dataset) >= cfg.data.batch_size, "Too few training windows for one batch"

        batch = next(iter(datamodule.train_dataloader()))
        B = cfg.data.batch_size
        assert batch["seq"].shape == (B, _WIDE_SEQ_LEN)
        assert batch["target"].shape == (B, _WIDE_OUTPUT_BINS, _N_TRACKS)

    def test_binned_model_training_step(self, toy_zarr_roots):
        datamodule = _datamodule(_compose("wide", toy_zarr_roots["wide"]))
        seq_batch = datamodule.train_dataset[0]["seq"].unsqueeze(0)  # (1, L)

        model = _MockBinnedModel(output_bins=_WIDE_OUTPUT_BINS, n_tracks=_N_TRACKS)
        model.train()

        output = model(seq_batch)  # (1, output_bins, C)
        assert output.shape == (1, _WIDE_OUTPUT_BINS, _N_TRACKS), f"Wide-preset output shape mismatch: {output.shape}"

        output.sum().backward()
        assert model.scale.grad is not None

    def test_target_is_non_negative(self, toy_zarr_roots):
        datamodule = _datamodule(_compose("wide", toy_zarr_roots["wide"]))
        target = datamodule.train_dataset[0]["target"]
        # bigWig signal was clipped to ≥0; targets should be non-negative
        assert (target >= 0).all(), "Negative target values found in wide-preset zarr"


@pytest.mark.integration
@pytest.mark.slow
class TestDeterminism:
    """Same seed → identical zarr content on repeated builds."""

    def test_rebuild_is_identical(self, toy_zarr_roots, tmp_path):
        rebuilt = _build(tmp_path / "toy_dataset")
        for preset in ("narrow", "wide"):
            first = zarr.open_group(str(toy_zarr_roots[preset]), mode="r")[_SPECIES]
            second = zarr.open_group(str(rebuilt[preset]), mode="r")[_SPECIES]
            for array in ("seq", "target"):
                np.testing.assert_array_equal(first[array][:], second[array][:], err_msg=f"{preset}/{array}")


def _read_bigwig(path: Path, chrom: str, length: int) -> np.ndarray:
    import pyBigWig

    bw = pyBigWig.open(str(path))
    try:
        return np.asarray(bw.values(chrom, 0, length), dtype=np.float64)
    finally:
        bw.close()


@pytest.mark.integration
class TestSignalGeneration:
    """Shared peak locations with per-track magnitudes, and count vs continuous output."""

    _SIZES = {"chrA": 20_000}

    def _tracks(self, tmp_path, signal_type="continuous", n=3, seed=7):
        rng = np.random.default_rng(seed)
        peaks = create_toy_dataset._sample_peaks(self._SIZES, rng, mean_peak_width=300, peaks_per_mb=500)
        paths = []
        for i in range(n):
            path = tmp_path / f"t{i}.bw"
            create_toy_dataset._write_bigwig(path, self._SIZES, peaks, rng, signal_type=signal_type)
            paths.append(path)
        return peaks, [_read_bigwig(p, "chrA", self._SIZES["chrA"]) for p in paths]

    def test_peaks_shared_but_magnitudes_differ(self, tmp_path):
        peaks, tracks = self._tracks(tmp_path)
        centers, _ = peaks["chrA"]
        at_peaks = np.stack([t[centers] for t in tracks])  # (n_tracks, n_peaks)
        # Every track is elevated over background at some shared peak; magnitudes differ per track.
        assert (at_peaks.max(axis=0) > 2 * create_toy_dataset.PEAK_HEIGHT_MIN).any()
        assert not np.allclose(at_peaks[0], at_peaks[1])
        # Dropout yields peaks open in some tracks but not others.
        open_mask = at_peaks > create_toy_dataset.PEAK_HEIGHT_MIN
        n_open = open_mask.sum(axis=0)
        assert ((n_open > 0) & (n_open < len(tracks))).any()

    def test_fixed_seed_reproducible(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        _, first = self._tracks(tmp_path / "a")
        _, second = self._tracks(tmp_path / "b")
        for x, y in zip(first, second, strict=True):
            np.testing.assert_array_equal(x, y)

    def test_count_mode_is_non_negative_integers(self, tmp_path):
        _, tracks = self._tracks(tmp_path, signal_type="count", n=1)
        values = tracks[0].astype(np.float32)  # bigWig stores float32
        assert (values >= 0).all()
        np.testing.assert_array_equal(values, np.round(values))

    def test_unknown_signal_type_raises(self, tmp_path):
        rng = np.random.default_rng(0)
        peaks = create_toy_dataset._sample_peaks(self._SIZES, rng, 300, 20)
        with pytest.raises(ValueError, match="signal_type"):
            create_toy_dataset._write_bigwig(tmp_path / "x.bw", self._SIZES, peaks, rng, signal_type="bogus")
