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
        └── wide.zarr/          (transformer preset: output_bins=WIDE_SEQ_LEN // WIDE_BIN_SIZE)

Each store holds the sequence and target arrays plus the ``sequences`` and ``tracks``
annotations that ``build_from_cfg`` publishes inside the zarr (see ``regrex.data.dataset_store``).

Run:
    uv run python scripts/create_toy_dataset.py --output-dir /path/to/output

This dataset will eventually be hosted on S3; the defaults below are intended to
be reasonable for local development while staying well under a few hundred MB.
"""

import argparse
from pathlib import Path

import numpy as np
import pyBigWig

from regrex.data.zarr_build import build_from_cfg
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Chromosome layout ──────────────────────────────────────────────────────────
# Three chromosomes → train / val / test chromosome-based splits.
# Increase for a denser dataset; the S3-hosted version may use larger values.
# At 500 kbp each:
#   - narrow preset: ~244 windows per chrom, 732 total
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

# ── Narrow preset  (DilatedCNN — scalar output, output_bins=1) ─────────────────
# No bin_size → zarr build uses BED-region mode → one scalar target per window.
NARROW_SEQ_LEN: int = 2_048  # bp; must equal DilatedCNN seq_len
NARROW_STEP: int = 2_048  # tiling step; non-overlapping (= window size)

# ── Wide preset  (transformer / Enformer-style — binned output) ────────────────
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

# FASTA line width — must not change once a zarr is built from this FASTA.
_LINE_WIDTH: int = 60


# ── Generation helpers ─────────────────────────────────────────────────────────


def _write_fasta(output_fa: Path, chrom_sizes: dict[str, int], seed: int) -> None:
    """Write synthetic FASTA + .fai index."""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    fai_rows: list[tuple[str, int, int, int, int]] = []

    with open(output_fa, "wb") as fa:
        for chrom, size in chrom_sizes.items():
            fa.write(f">{chrom}\n".encode("ascii"))
            seq_offset = fa.tell()
            seq = "".join(rng.choice(bases, size=size))
            for i in range(0, size, _LINE_WIDTH):
                fa.write(seq[i : i + _LINE_WIDTH].encode("ascii") + b"\n")
            fai_rows.append((chrom, size, seq_offset, _LINE_WIDTH, _LINE_WIDTH + 1))
            logger.info(f"  {chrom}: {size:,} bp")

    fai_path = Path(str(output_fa) + ".fai")
    with open(fai_path, "w") as fai:
        for chrom, size, offset, bpl, bytpl in fai_rows:
            fai.write(f"{chrom}\t{size}\t{offset}\t{bpl}\t{bytpl}\n")

    sizes_path = output_fa.parent / (output_fa.stem + ".chrom.sizes")
    with open(sizes_path, "w") as sz:
        for chrom, size in chrom_sizes.items():
            sz.write(f"{chrom}\t{size}\n")


def _write_bigwig(
    output_bw: Path,
    chrom_sizes: dict[str, int],
    rng: np.random.Generator,
    mean_peak_width: int,
    peaks_per_mb: int,
) -> None:
    """Write one synthetic bigWig with Gaussian-shaped peaks."""
    bw = pyBigWig.open(str(output_bw), "w")
    bw.addHeader(list(chrom_sizes.items()))

    for chrom, size in chrom_sizes.items():
        signal = rng.exponential(scale=0.3, size=size) + 0.1
        n_peaks = max(1, int(size / 1_000_000 * peaks_per_mb))
        centers = rng.integers(1_000, size - 1_000, size=n_peaks)
        widths = rng.integers(max(100, mean_peak_width // 2), mean_peak_width * 2, size=n_peaks)
        heights = rng.uniform(2.0, 20.0, size=n_peaks)

        for center, width, height in zip(centers, widths, heights, strict=True):
            half = width // 2
            start, end = max(0, center - half), min(size, center + half)
            x = np.linspace(-3.0, 3.0, end - start)
            signal[start:end] += height * np.exp(-(x**2))

        signal = np.maximum(signal, 0.0)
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
    _write_fasta(fasta_path, chrom_sizes, seed=seed)

    # ── bigWigs ──────────────────────────────────────────────────────────────
    logger.info("=== Generating bigWigs ===")
    # Advance the RNG past the FASTA seed so each track gets independent signal.
    rng = np.random.default_rng(seed + 1)
    bigwigs: dict[str, str] = {}
    for i in range(n_bigwig_tracks):
        bw_path = bw_dir / f"track{i + 1}.bw"
        logger.info(f"  track{i + 1}.bw")
        _write_bigwig(bw_path, chrom_sizes, rng=rng, mean_peak_width=mean_peak_width, peaks_per_mb=peaks_per_mb)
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
        description="Build a toy FASTA+bigWig+BED→zarr dataset for DilatedCNN and transformer presets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Dataset layout:
  <output_dir>/fasta/        — synthetic genome
  <output_dir>/bigwigs/      — N_BIGWIG_TRACKS ATAC-like signal tracks
  <output_dir>/narrow/       — DilatedCNN preset (seq_len=NARROW_SEQ_LEN, output_bins=1)
  <output_dir>/wide/         — transformer preset (seq_len=WIDE_SEQ_LEN, output_bins=128)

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
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    build(output_dir=args.output_dir, seed=args.seed, n_workers=args.n_workers)


if __name__ == "__main__":
    main()
