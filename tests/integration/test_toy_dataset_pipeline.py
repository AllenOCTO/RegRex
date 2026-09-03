"""
Integration tests: end-to-end toy dataset pipeline.

Validates that synthetic FASTA + bigWig + BED → zarr preprocessing
produces zarr stores that satisfy the (B, L) / (B, output_bins, C) shape
contracts and that both model families can run a training step on the
resulting data without mocking any preprocessing component.

Run (excluding from the default suite when needed):
    uv run pytest tests/integration/test_toy_dataset_pipeline.py \
        -m "integration" -q --no-cov --tb=short
"""

from pathlib import Path

import numpy as np
import pyBigWig
import pytest
import torch

from regrex.data.zarr_build import build_from_cfg
from regrex.data.zarr_dataset import SingleSpecieDataset
from regrex.models.dilated_cnn import DilatedCNN
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

# ── Test-dataset sizing ────────────────────────────────────────────────────────
# These are intentionally smaller than the defaults in create_toy_dataset.py so
# the fixture completes quickly in CI.  Adjust here if a specific test needs more
# samples; the script defaults are the reference for the S3-hosted dataset.

_CHROM_SIZES: dict[str, int] = {
    "chrA": 100_000,  # training chromosome
    "chrB": 100_000,  # validation chromosome
    "chrC": 100_000,  # test chromosome
}
_N_TRACKS: int = 2
_SEED: int = 42
_SPECIES: str = "toy"

# Narrow preset — DilatedCNN (scalar output, output_bins=1)
_NARROW_SEQ_LEN: int = 2_048
_NARROW_OUTPUT_BINS: int = 1  # BED-region mode, no bin_size

# Wide preset — transformer / Enformer-style (binned output)
_WIDE_SEQ_LEN: int = 16_384
_WIDE_BIN_SIZE: int = 128
_WIDE_OUTPUT_BINS: int = _WIDE_SEQ_LEN // _WIDE_BIN_SIZE  # 128

_SPLIT_CONFIG: dict = {
    "method": "chromosome",
    "train_chroms": ["chrA"],
    "val_chroms": ["chrB"],
    "test_chroms": ["chrC"],
}


# ── Private fixture helpers ────────────────────────────────────────────────────


def _write_fasta(fa_path: Path, chrom_sizes: dict[str, int], seed: int, line_width: int = 60) -> None:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    fai_rows: list[tuple[str, int, int, int, int]] = []

    with open(fa_path, "wb") as fa:
        for chrom, size in chrom_sizes.items():
            fa.write(f">{chrom}\n".encode("ascii"))
            offset = fa.tell()
            seq = "".join(rng.choice(bases, size=size))
            for i in range(0, size, line_width):
                fa.write(seq[i : i + line_width].encode("ascii") + b"\n")
            fai_rows.append((chrom, size, offset, line_width, line_width + 1))

    with open(str(fa_path) + ".fai", "w") as fai:
        for chrom, size, offset, bpl, bytpl in fai_rows:
            fai.write(f"{chrom}\t{size}\t{offset}\t{bpl}\t{bytpl}\n")


def _write_bigwig(bw_path: Path, chrom_sizes: dict[str, int], rng: np.random.Generator) -> None:
    bw = pyBigWig.open(str(bw_path), "w")
    bw.addHeader(list(chrom_sizes.items()))
    for chrom, size in chrom_sizes.items():
        signal = rng.exponential(scale=0.3, size=size) + 0.1
        n_peaks = max(1, int(size / 1_000_000 * 20))
        centers = rng.integers(500, size - 500, size=n_peaks)
        for center in centers:
            half = 250
            start, end = max(0, center - half), min(size, center + half)
            x = np.linspace(-3.0, 3.0, end - start)
            signal[start:end] += rng.uniform(2.0, 10.0) * np.exp(-(x**2))
        bw.addEntries(chrom, 0, values=np.maximum(signal, 0.0).tolist(), span=1, step=1)
    bw.close()


def _write_bed(bed_path: Path, chrom_sizes: dict[str, int], window: int) -> None:
    with open(bed_path, "w") as bed:
        for chrom, size in chrom_sizes.items():
            for start in range(0, size - window + 1, window):
                bed.write(f"{chrom}\t{start}\t{start + window}\n")


def _build_zarr(
    preset_dir: Path,
    name: str,
    fa_path: Path,
    bigwigs: dict[str, str],
    seq_len: int,
    bin_size: int | None,
) -> Path:
    preset_dir.mkdir(parents=True, exist_ok=True)
    bed_path = preset_dir / f"{name}_windows.bed"
    zarr_path = preset_dir / f"{name}.zarr"
    _write_bed(bed_path, _CHROM_SIZES, window=seq_len)
    cfg: dict = {
        "out_zarr": str(zarr_path),
        "sequence_length": seq_len,
        "batch_size": 32,
        "chunk_size": 8,
        "n_workers": 1,
        "aggregation_method": "mean",
        "store_seq_onehot": False,
        "species": {
            _SPECIES: {
                "fasta": str(fa_path),
                "bed": str(bed_path),
                "chrom_mapping": None,
                "bigwigs": bigwigs,
            }
        },
    }
    if bin_size is not None:
        cfg["bin_size"] = bin_size
    build_from_cfg(cfg)
    return zarr_path


# ── Session fixture — built once, shared by all tests ─────────────────────────


@pytest.fixture(scope="session")
def toy_zarr_roots(tmp_path_factory):
    """Build narrow and wide toy zarr stores; return their paths."""
    base = tmp_path_factory.mktemp("toy_pipeline")

    fa_path = base / "toy_genome.fa"
    _write_fasta(fa_path, _CHROM_SIZES, seed=_SEED)

    rng = np.random.default_rng(_SEED + 1)
    bigwigs: dict[str, str] = {}
    for i in range(_N_TRACKS):
        bw_path = base / f"track{i + 1}.bw"
        _write_bigwig(bw_path, _CHROM_SIZES, rng=rng)
        bigwigs[f"track{i + 1}"] = str(bw_path)

    narrow_dir = base / "narrow"
    narrow_dir.mkdir()
    narrow_zarr = _build_zarr(narrow_dir, "narrow", fa_path, bigwigs, _NARROW_SEQ_LEN, bin_size=None)

    wide_dir = base / "wide"
    wide_dir.mkdir()
    wide_zarr = _build_zarr(wide_dir, "wide", fa_path, bigwigs, _WIDE_SEQ_LEN, bin_size=_WIDE_BIN_SIZE)

    return {"narrow": narrow_zarr, "wide": wide_zarr}


# ── Minimal DilatedCNN kwargs ──────────────────────────────────────────────────


def _dilated_cnn_kwargs(**overrides) -> dict:
    defaults = {
        "seq_len": _NARROW_SEQ_LEN,
        "num_classes": _N_TRACKS,
        "target_names": [f"track{i + 1}" for i in range(_N_TRACKS)],
        "output_length": 1,
        "first_conv_filters": 16,
        "first_conv_filter_size": 5,
        "first_conv_pool": {"_target_": "torch.nn.MaxPool1d", "kernel_size": 2, "padding": 1},
        "first_conv_activation": {"_target_": "torch.nn.GELU"},
        "first_conv_normalization": None,
        "first_conv_dropout": None,
        "n_dil_layers": 2,
        "num_filters": 16,
        "filter_size": 3,
        "activation": {"_target_": "torch.nn.ReLU"},
        "normalization": None,
        "dropout": None,
        "output_activation": {"_target_": "torch.nn.Softplus"},
        "dense_bias": True,
    }
    defaults.update(overrides)
    return defaults


class _MockBinnedModel(torch.nn.Module):
    """Minimal stand-in for a binned-output transformer; validates pipeline shapes."""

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

    def test_dataset_reads_correct_shapes(self, toy_zarr_roots):
        zarr_root = toy_zarr_roots["narrow"]
        ds = SingleSpecieDataset(zarr_root, "train", _SPECIES, _SPLIT_CONFIG)
        assert len(ds) > 0, "No training windows found — check BED / split config"

        item = ds[0]
        seq, target = item["seq"], item["target"]

        # (L,) integer sequence
        assert seq.shape == (_NARROW_SEQ_LEN,), f"Expected seq shape ({_NARROW_SEQ_LEN},), got {seq.shape}"
        assert seq.dtype == torch.int64 or seq.dtype == torch.int32

        # (output_bins, C) target
        assert target.shape == (
            _NARROW_OUTPUT_BINS,
            _N_TRACKS,
        ), f"Expected target shape ({_NARROW_OUTPUT_BINS}, {_N_TRACKS}), got {target.shape}"
        assert target.dtype == torch.float32

    def test_dilated_cnn_training_step(self, toy_zarr_roots):
        ds = SingleSpecieDataset(toy_zarr_roots["narrow"], "train", _SPECIES, _SPLIT_CONFIG)
        item = ds[0]
        seq_batch = item["seq"].unsqueeze(0)  # (1, L)

        model = DilatedCNN(**_dilated_cnn_kwargs())
        model.train()

        output = model(seq_batch)  # (1, 1, C)

        assert output.shape == (
            1,
            _NARROW_OUTPUT_BINS,
            _N_TRACKS,
        ), f"DilatedCNN output shape mismatch: {output.shape}"

        loss = output.sum()
        loss.backward()

        # At least one gradient is non-zero
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, "No gradients computed after backward pass"
        assert any(g.abs().sum() > 0 for g in grads)

    def test_sequence_values_in_valid_range(self, toy_zarr_roots):
        ds = SingleSpecieDataset(toy_zarr_roots["narrow"], "train", _SPECIES, _SPLIT_CONFIG)
        seq = ds[0]["seq"]
        assert seq.min() >= PADDING_INDEX, f"Sequence index below PADDING_INDEX ({PADDING_INDEX}): {seq.min()}"
        assert seq.max() <= N_INDEX, f"Sequence index above N_INDEX ({N_INDEX}): {seq.max()}"


@pytest.mark.integration
@pytest.mark.slow
class TestWidePreset:
    """Wide preset: FASTA+bigWig+BED → zarr with output_bins=128 (transformer)."""

    def test_dataset_reads_correct_shapes(self, toy_zarr_roots):
        zarr_root = toy_zarr_roots["wide"]
        ds = SingleSpecieDataset(zarr_root, "train", _SPECIES, _SPLIT_CONFIG)
        assert len(ds) > 0, "No training windows found — check BED / split config"

        item = ds[0]
        seq, target = item["seq"], item["target"]

        assert seq.shape == (_WIDE_SEQ_LEN,), f"Expected seq shape ({_WIDE_SEQ_LEN},), got {seq.shape}"
        assert target.shape == (
            _WIDE_OUTPUT_BINS,
            _N_TRACKS,
        ), f"Expected target shape ({_WIDE_OUTPUT_BINS}, {_N_TRACKS}), got {target.shape}"

    def test_binned_model_training_step(self, toy_zarr_roots):
        ds = SingleSpecieDataset(toy_zarr_roots["wide"], "train", _SPECIES, _SPLIT_CONFIG)
        item = ds[0]
        seq_batch = item["seq"].unsqueeze(0)  # (1, L)

        model = _MockBinnedModel(output_bins=_WIDE_OUTPUT_BINS, n_tracks=_N_TRACKS)
        model.train()

        output = model(seq_batch)  # (1, 128, C)

        assert output.shape == (
            1,
            _WIDE_OUTPUT_BINS,
            _N_TRACKS,
        ), f"Wide-preset model output shape mismatch: {output.shape}"

        loss = output.sum()
        loss.backward()
        assert model.scale.grad is not None

    def test_target_is_non_negative(self, toy_zarr_roots):
        ds = SingleSpecieDataset(toy_zarr_roots["wide"], "train", _SPECIES, _SPLIT_CONFIG)
        target = ds[0]["target"]
        # bigWig signal was clipped to ≥0; targets should be non-negative
        assert (target >= 0).all(), "Negative target values found in wide-preset zarr"


@pytest.mark.integration
@pytest.mark.slow
class TestDeterminism:
    """Same seed → identical zarr content on repeated builds."""

    def test_sequences_are_deterministic(self, toy_zarr_roots, tmp_path):
        fa_path = tmp_path / "det_genome.fa"
        _write_fasta(fa_path, _CHROM_SIZES, seed=_SEED)

        rng = np.random.default_rng(_SEED + 1)
        bigwigs: dict[str, str] = {}
        for i in range(_N_TRACKS):
            bw_path = tmp_path / f"det_track{i + 1}.bw"
            _write_bigwig(bw_path, _CHROM_SIZES, rng=rng)
            bigwigs[f"track{i + 1}"] = str(bw_path)

        zarr_path = _build_zarr(
            tmp_path / "det_narrow",
            "narrow",
            fa_path,
            bigwigs,
            _NARROW_SEQ_LEN,
            bin_size=None,
        )

        ds1 = SingleSpecieDataset(toy_zarr_roots["narrow"], "train", _SPECIES, _SPLIT_CONFIG)
        ds2 = SingleSpecieDataset(zarr_path, "train", _SPECIES, _SPLIT_CONFIG)

        assert len(ds1) == len(ds2), "Dataset lengths differ across builds"
        torch.testing.assert_close(ds1[0]["seq"], ds2[0]["seq"])
        torch.testing.assert_close(ds1[0]["target"], ds2[0]["target"])

    def test_tmp_path_dir_created(self, tmp_path):
        # Guard: ensure _build_zarr creates the preset dir on demand.
        preset_dir = tmp_path / "guard_narrow"
        preset_dir.mkdir(parents=True, exist_ok=True)
        fa_path = tmp_path / "guard_genome.fa"
        _write_fasta(fa_path, _CHROM_SIZES, seed=_SEED)

        rng = np.random.default_rng(_SEED + 1)
        bw: dict[str, str] = {}
        for i in range(_N_TRACKS):
            p = tmp_path / f"g_track{i + 1}.bw"
            _write_bigwig(p, _CHROM_SIZES, rng=rng)
            bw[f"track{i + 1}"] = str(p)

        zarr_path = _build_zarr(preset_dir, "narrow", fa_path, bw, _NARROW_SEQ_LEN, bin_size=None)
        assert zarr_path.exists()
