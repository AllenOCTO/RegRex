#!/usr/bin/env python3
"""
Build an end-to-end toy dataset: synthetic FASTA + bigWigs + BED → two zarr presets.

Output layout under ``--output-dir``:

    <output_dir>/
    ├── fasta/
    │   ├── toy_genome.fa
    │   ├── toy_genome.fa.fai
    │   └── toy_genome.chrom.sizes
    ├── bigwigs/
    │   ├── track1.bw
    │   └── track2.bw          (one file per N_BIGWIG_TRACKS)
    ├── narrow/
    │   ├── narrow_windows.bed  (one row per NARROW_SEQ_LEN window)
    │   └── narrow.zarr/        (DilatedCNN preset: output_bins=1)
    └── wide/
        ├── wide_windows.bed    (one row per WIDE_SEQ_LEN window)
        └── wide.zarr/          (generic binned-output preset: output_bins = WIDE_SEQ_LEN // WIDE_BIN_SIZE bins per window)

Each store holds the sequence and target arrays plus the ``sequences`` and ``tracks``
annotations that ``build_from_cfg`` publishes inside the zarr (see ``regrex.data.storage.annotation_storage``).

Run:
    uv run python scripts/create_toy_dataset.py --output-dir /path/to/output

Train on the narrow store with the matching Hydra presets:
    uv run python regrex/train.py data=synthetic_toy_narrow datamodule=synthetic_toy \
        model=dilated_cnn task=peak_regression name=toy \
        data.zarr_root=/path/to/output/narrow/narrow.zarr

Signal type: bigWig values are continuous by default; ``--signal-type count`` Poisson-samples
integer counts. Peak locations/widths are shared across tracks and magnitudes differ per track.
The Hydra presets are tuned for continuous targets: ``loss=cosinemselogloss`` uses
``log(1 + multiplier * x)`` with ``multiplier=1000`` (CREsted continuous setup) and the
``ZeroPenaltyMetric`` threshold (0.2) is on a continuous scale, so with counts consider
``loss.multiplier=1``. ``task.requires.data.target_kind`` is declared in the task YAML but nothing
enforces it: counts run through the narrow preset without any error or warning.

This dataset will eventually be hosted on S3; the defaults below are intended to
be reasonable for local development while staying well under a few hundred MB.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyBigWig

# Reuse the FASTA writer from the sibling create_synthetic_fasta script.
sys.path.insert(0, str(Path(__file__).parent))
from create_synthetic_fasta import write_fasta  # noqa: E402

from regrex.data.preparation.zarr_build import build_from_cfg  # noqa: E402
from regrex.utils.logger import setup_logger  # noqa: E402

logger = setup_logger(__name__)

# ── Chromosome layout ──────────────────────────────────────────────────────────
# Three chromosomes → train / val / test chromosome-based splits.
# Increase for a denser dataset; the S3-hosted version may use larger values.
# At 500 kbp each:
#   - narrow preset: ~236 windows per chrom, 708 total
#   - wide preset:    ~30 windows per chrom,  90 total
TOY_CHROM_SIZES: dict[str, int] = {
    "chrA": 500_000,  # training chromosome
    "chrB": 500_000,  # validation chromosome
    "chrC": 500_000,  # test chromosome
}

# ── Signal tracks ──────────────────────────────────────────────────────────────
N_BIGWIG_TRACKS: int = 2  # number of synthetic accessibility tracks
MEAN_PEAK_WIDTH: int = 500  # bp; mean width of synthetic ATAC-like peaks
PEAKS_PER_MB: int = 20  # peak density per megabase
PEAK_HEIGHT_MIN: float = 2.0  # per-track peak magnitude range (sampled independently per track)
PEAK_HEIGHT_MAX: float = 20.0
PEAK_DROPOUT: float = 0.3  # probability a shared peak is closed in a given track
BACKGROUND_SCALE: float = 0.3  # exponential background noise scale
BACKGROUND_OFFSET: float = 0.1
SIGNAL_TYPES: tuple[str, ...] = ("continuous", "count")
SIGNAL_TYPE: str = "continuous"  # "count" Poisson-samples fragment-count-like integers

# ── Narrow preset  (DilatedCNN — scalar output, output_bins=1) ─────────────────
# No bin_size → zarr build uses BED-region mode → one scalar target per window.
NARROW_SEQ_LEN: int = 2_114  # bp; matches seq_len in conf/model/dilated_cnn.yaml
NARROW_STEP: int = 2_114  # tiling step; non-overlapping (= window size)

# ── Wide preset  (generic binned-output preset) ────────────────
# output_bins = WIDE_SEQ_LEN // WIDE_BIN_SIZE = 128
WIDE_SEQ_LEN: int = 16_384  # bp; model input_length
WIDE_STEP: int = 16_384  # tiling step; non-overlapping
WIDE_BIN_SIZE: int = 128  # bp per output bin → 128 output bins per window

# ── Shared build settings ──────────────────────────────────────────────────────
SEED: int = 42
N_WORKERS: int = 2  # parallel zarr-build workers; increase for faster builds
BATCH_SIZE: int = 32  # windows per write batch
CHUNK_SIZE: int = 8  # zarr chunk size along the sample axis

# Species name used as the zarr group key.
SPECIES: str = "toy"

# ── Generation helpers ─────────────────────────────────────────────────────────


def _sample_peaks(
    chrom_sizes: dict[str, int],
    rng: np.random.Generator,
    mean_peak_width: int,
    peaks_per_mb: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Draw peak centers and widths once per chromosome, shared by every track."""
    peaks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chrom, size in chrom_sizes.items():
        n_peaks = max(1, int(size / 1_000_000 * peaks_per_mb))
        centers = rng.integers(1_000, size - 1_000, size=n_peaks)
        widths = rng.integers(max(100, mean_peak_width // 2), mean_peak_width * 2, size=n_peaks)
        peaks[chrom] = (centers, widths)
    return peaks


def _write_bigwig(
    output_bw: Path,
    chrom_sizes: dict[str, int],
    peaks: dict[str, tuple[np.ndarray, np.ndarray]],
    rng: np.random.Generator,
    signal_type: str = SIGNAL_TYPE,
) -> None:
    """Write one synthetic bigWig with Gaussian-shaped peaks at shared locations.

    Peak magnitudes and background noise are drawn from ``rng`` independently per track, so
    some peaks are accessible in every track (promoter-like), some in one (specific), and
    most in between. ``signal_type="count"`` Poisson-samples the continuous signal.
    """
    if signal_type not in SIGNAL_TYPES:
        msg = f"signal_type must be one of {SIGNAL_TYPES}, got {signal_type!r}"
        logger.error(msg)
        raise ValueError(msg)

    bw = pyBigWig.open(str(output_bw), "w")
    bw.addHeader(list(chrom_sizes.items()))

    for chrom, size in chrom_sizes.items():
        signal = rng.exponential(scale=BACKGROUND_SCALE, size=size) + BACKGROUND_OFFSET
        centers, widths = peaks[chrom]
        heights = rng.uniform(PEAK_HEIGHT_MIN, PEAK_HEIGHT_MAX, size=len(centers))
        heights[rng.random(len(centers)) < PEAK_DROPOUT] = 0.0

        for center, width, height in zip(centers, widths, heights, strict=True):
            half = width // 2
            start, end = max(0, center - half), min(size, center + half)
            x = np.linspace(-3.0, 3.0, end - start)
            signal[start:end] += height * np.exp(-(x**2))

        signal = np.maximum(signal, 0.0)
        if signal_type == "count":
            signal = rng.poisson(signal).astype(np.float64)
        bw.addEntries(chrom, 0, values=signal.tolist(), span=1, step=1)

    bw.close()


def _write_bed_windows(output_bed: Path, chrom_sizes: dict[str, int], window: int, step: int) -> int:
    """Tile chromosomes into non-overlapping windows; return window count."""
    n = 0
    with open(output_bed, "w") as bed:
        for chrom, size in chrom_sizes.items():
            for start in range(0, size - window + 1, step):
                bed.write(f"{chrom}\t{start}\t{start + window}\n")
                n += 1
    return n


def _zarr_cfg(
    zarr_path: Path,
    fasta_path: Path,
    bed_path: Path,
    bigwigs: dict[str, str],
    seq_len: int,
    bin_size: int | None,
    species: str,
    n_workers: int = N_WORKERS,
) -> dict:
    cfg: dict = {
        "out_zarr": str(zarr_path),
        "sequence_length": seq_len,
        "batch_size": BATCH_SIZE,
        "chunk_size": CHUNK_SIZE,
        "n_workers": n_workers,
        "aggregation_method": "mean",
        "store_seq_onehot": False,
        "species": {
            species: {
                "fasta": str(fasta_path),
                "bed": str(bed_path),
                "chrom_mapping": None,
                "bigwigs": bigwigs,
                "target_metadata": {"target": {"kind": "continuous"}},
                "track_strands": dict.fromkeys(bigwigs, "."),  # Synthetic ATAC-like, unstranded signal.
            }
        },
    }
    if bin_size is not None:
        cfg["bin_size"] = bin_size
    return cfg


# ── Orchestration ──────────────────────────────────────────────────────────────


def build(
    output_dir: Path,
    chrom_sizes: dict[str, int] = TOY_CHROM_SIZES,
    n_bigwig_tracks: int = N_BIGWIG_TRACKS,
    narrow_seq_len: int = NARROW_SEQ_LEN,
    narrow_step: int = NARROW_STEP,
    wide_seq_len: int = WIDE_SEQ_LEN,
    wide_step: int = WIDE_STEP,
    wide_bin_size: int = WIDE_BIN_SIZE,
    mean_peak_width: int = MEAN_PEAK_WIDTH,
    peaks_per_mb: int = PEAKS_PER_MB,
    signal_type: str = SIGNAL_TYPE,
    seed: int = SEED,
    species: str = SPECIES,
    n_workers: int = N_WORKERS,
) -> None:
    """Build the full toy dataset in ``output_dir``."""
    fasta_dir = output_dir / "fasta"
    bw_dir = output_dir / "bigwigs"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    bw_dir.mkdir(parents=True, exist_ok=True)

    # ── FASTA ────────────────────────────────────────────────────────────────
    logger.info("=== Generating synthetic FASTA ===")
    fasta_path = fasta_dir / "toy_genome.fa"
    write_fasta(str(fasta_path), chrom_sizes, seed=seed)

    # ── bigWigs ──────────────────────────────────────────────────────────────
    logger.info("=== Generating bigWigs ===")
    # Peak locations/widths are shared across tracks; magnitudes and noise are per track.
    rng = np.random.default_rng(seed + 1)
    peaks = _sample_peaks(chrom_sizes, rng, mean_peak_width=mean_peak_width, peaks_per_mb=peaks_per_mb)
    bigwigs: dict[str, str] = {}
    for i in range(n_bigwig_tracks):
        bw_path = bw_dir / f"track{i + 1}.bw"
        logger.info(f"  track{i + 1}.bw")
        _write_bigwig(bw_path, chrom_sizes, peaks, rng=rng, signal_type=signal_type)
        bigwigs[f"track{i + 1}"] = str(bw_path)

    # ── Presets ───────────────────────────────────────────────────────────────
    presets = [
        ("narrow", narrow_seq_len, narrow_step, None),
        ("wide", wide_seq_len, wide_step, wide_bin_size),
    ]

    for name, seq_len, step, bin_size in presets:
        preset_dir = output_dir / name
        preset_dir.mkdir(exist_ok=True)

        logger.info(f"=== Building {name!r} preset (seq_len={seq_len}, bin_size={bin_size}) ===")

        bed_path = preset_dir / f"{name}_windows.bed"
        n_windows = _write_bed_windows(bed_path, chrom_sizes, window=seq_len, step=step)
        logger.info(f"  BED: {n_windows} windows")

        zarr_path = preset_dir / f"{name}.zarr"
        cfg = _zarr_cfg(zarr_path, fasta_path, bed_path, bigwigs, seq_len, bin_size, species, n_workers=n_workers)
        build_from_cfg(cfg)

        output_bins = 1 if bin_size is None else seq_len // bin_size
        n_tracks = n_bigwig_tracks
        logger.info(f"  zarr shape: (N, {seq_len}) seq, (N, {output_bins}, {n_tracks}) target")

    logger.info("=== Toy dataset complete ===")
    logger.info(f"Output: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a toy FASTA+bigWig+BED→zarr dataset for the narrow (scalar) and wide (binned-output) presets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Dataset layout:
  <output_dir>/fasta/        — synthetic genome
  <output_dir>/bigwigs/      — N_BIGWIG_TRACKS ATAC-like signal tracks
  <output_dir>/narrow/       — DilatedCNN preset (seq_len=NARROW_SEQ_LEN, output_bins=1)
  <output_dir>/wide/         — generic binned-output preset (seq_len=WIDE_SEQ_LEN, output_bins=WIDE_SEQ_LEN // WIDE_BIN_SIZE)

All sizing constants are defined at the top of this script; edit them there
to adjust dataset dimensions before an S3 upload.

Example:
  uv run python scripts/create_toy_dataset.py --output-dir /data/toy_dataset
        """,
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Root output directory")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Global RNG seed (default: {SEED})")
    parser.add_argument(
        "--n-workers",
        type=int,
        default=N_WORKERS,
        help=f"Zarr build worker count (default: {N_WORKERS})",
    )
    parser.add_argument(
        "--signal-type",
        choices=SIGNAL_TYPES,
        default=SIGNAL_TYPE,
        help=f"bigWig values: continuous or Poisson-sampled counts (default: {SIGNAL_TYPE})",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    build(output_dir=args.output_dir, seed=args.seed, n_workers=args.n_workers, signal_type=args.signal_type)


if __name__ == "__main__":
    main()
