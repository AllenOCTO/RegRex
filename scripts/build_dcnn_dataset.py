#!/usr/bin/env python3
"""
Build DilatedCNN zarr datasets for all 3 species (human, macaque, marmoset).

This script:
1. Expands 501bp merged peaks to 2114bp windows (center-extend)
2. Builds zarr dataset using the existing zarr_build pipeline
3. Assigns train/val/test splits using the same chromosome assignments
   as the Enformer orthology splits (for consistency across experiments)

Usage:
    uv run python scripts/build_dcnn_dataset.py \
        --peaks-dir /data/kasia/data/atac/basal_ganglia \
        --fasta-dir /data/kasia/data/genomes/fasta \
        --enformer-tables /scratch/kasia/datasets/basal_ganglia_overlap/tables \
        --out-dir /scratch/kasia/datasets/basal_ganglia_dcnn_v2 \
        --n-workers 16

The output dataset uses the SAME celltypes per species as the Enformer overlap
dataset, ensuring direct comparability between Enformer and DCNN experiments.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from enhancerdesigner.data.zarr_build import build_from_cfg
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")

# Window parameters matching existing DCNN config
DCNN_WINDOW_LENGTH = 2114
DCNN_BIN_SIZE = 2114  # scalar output: 1 bin per window

# Species config: genome file name, peak dir name, FASTA name
SPECIES_CONFIG = {
    "Homo_sapiens": {
        "dir_name": "human",
        "fasta": "hg38.fa",
    },
    "Macaca_mulatta": {
        "dir_name": "macaque",
        "fasta": "rheMac10.fa",
    },
    "Callithrix_jacchus": {
        "dir_name": "marmoset",
        "fasta": "calJac4.fa",
    },
}


def get_celltypes_from_enformer_zarr(enformer_zarr_root: Path, species: str) -> list[str]:
    """Read celltype names from the Enformer overlap zarr metadata."""
    zarr_json = enformer_zarr_root / species / "zarr.json"
    with open(zarr_json) as f:
        data = json.load(f)
    return data["attributes"]["celltype_names"]


def expand_peaks_to_windows(
    peaks_bed: Path,
    window_length: int,
    fasta_fai: Path,
    output_bed: Path,
) -> pd.DataFrame:
    """Expand peaks to fixed-width windows centered on peak midpoint.

    Args:
        peaks_bed: Path to merged_peaks.bed (501bp peaks).
        window_length: Target window width (2114bp).
        fasta_fai: Path to FASTA index for chromosome lengths.
        output_bed: Path to write expanded BED file.

    Returns:
        DataFrame with expanded windows.
    """
    peaks = pd.read_csv(peaks_bed, sep="\t", header=None, names=["chrom", "start", "end"])
    logger.info(f"  Loaded {len(peaks)} peaks from {peaks_bed}")

    # Read chromosome lengths from .fai
    fai = pd.read_csv(fasta_fai, sep="\t", header=None, names=["chrom", "length", "offset", "bases", "bytes"])
    chrom_lengths = fai.set_index("chrom")["length"]

    # Expand from center (vectorized)
    half_window = window_length // 2
    mid = (peaks["start"] + peaks["end"]) // 2
    peaks["new_start"] = mid - half_window
    peaks["new_end"] = mid + half_window

    # Map chromosome lengths and filter (vectorized)
    peaks["chrom_len"] = peaks["chrom"].map(chrom_lengths)
    valid_mask = peaks["chrom_len"].notna() & (peaks["new_start"] >= 0) & (peaks["new_end"] <= peaks["chrom_len"])

    n_filtered = (~valid_mask).sum()
    peaks = peaks[valid_mask].reset_index(drop=True)
    logger.info(f"  Filtered {n_filtered} peaks (genome boundaries), {len(peaks)} remaining")

    # Write expanded BED
    output_df = peaks[["chrom", "new_start", "new_end"]].copy()
    output_df.columns = ["chrom", "start", "end"]
    output_df.to_csv(output_bed, sep="\t", header=False, index=False)
    logger.info(f"  Wrote expanded windows to {output_bed}")

    return output_df


def assign_splits_from_enformer(
    tables_dir: Path,
    enformer_tables_dir: Path,
    species: str,
) -> None:
    """Assign splits to DCNN coords using Enformer orthology chromosome assignments.

    Each chromosome gets the same train/val/test assignment as in the Enformer
    orthology splits. Peaks on chromosomes not present in the Enformer splits
    are assigned to train.

    Args:
        tables_dir: Directory containing the DCNN coords parquet.
        enformer_tables_dir: Directory containing Enformer split tables.
        species: Species name.
    """
    # Load Enformer splits to get chromosome→split mapping
    enformer_coords = pd.read_parquet(enformer_tables_dir / f"{species}_coords.parquet")
    chrom_to_split = enformer_coords.groupby("chrom")["split"].first().to_dict()

    # Load DCNN coords
    dcnn_coords_path = tables_dir / f"{species}_coords.parquet"
    dcnn_coords = pd.read_parquet(dcnn_coords_path)

    # Assign splits based on chromosome
    dcnn_coords["split"] = dcnn_coords["chrom"].map(chrom_to_split).fillna("train")

    # Save updated coords
    dcnn_coords.to_parquet(dcnn_coords_path, index=False)

    split_counts = dcnn_coords["split"].value_counts().to_dict()
    logger.info(f"  {species} splits: {split_counts}")


def build_species_config(
    species: str,
    peaks_dir: Path,
    fasta_dir: Path,
    enformer_zarr_root: Path,
    work_dir: Path,
) -> dict:
    """Build the zarr_build config dict for a single species.

    Args:
        species: Species name (e.g., "Homo_sapiens").
        peaks_dir: Base directory with species subdirs containing merged_peaks.bed.
        fasta_dir: Directory with FASTA files.
        enformer_zarr_root: Path to Enformer zarr dataset (for celltype list).
        work_dir: Working directory for intermediate files.

    Returns:
        Species config dict for zarr_build.
    """
    sp_cfg = SPECIES_CONFIG[species]
    dir_name = sp_cfg["dir_name"]
    fasta_file = fasta_dir / sp_cfg["fasta"]
    fasta_fai = Path(str(fasta_file) + ".fai")
    peaks_bed = peaks_dir / dir_name / "merged_peaks.bed"

    # Get celltypes from Enformer dataset
    celltypes = get_celltypes_from_enformer_zarr(enformer_zarr_root, species)

    # Expand peaks to 2114bp windows
    expanded_bed = work_dir / f"{species}_windows_2114bp.bed"
    logger.info(f"Expanding peaks for {species}...")
    expand_peaks_to_windows(peaks_bed, DCNN_WINDOW_LENGTH, fasta_fai, expanded_bed)

    # Build bigwig paths
    bw_dir = peaks_dir / dir_name
    bigwigs = {ct: str(bw_dir / f"{ct}.bw") for ct in celltypes}

    return {
        "fasta": str(fasta_file),
        "bed": str(expanded_bed),
        "chrom_mapping": None,
        "bigwigs": bigwigs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--peaks-dir",
        type=Path,
        required=True,
        help="Base dir with species subdirs (human/, macaque/, marmoset/) containing merged_peaks.bed",
    )
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        required=True,
        help="Directory with genome FASTA files (hg38.fa, rheMac10.fa, calJac4.fa)",
    )
    parser.add_argument(
        "--enformer-tables",
        type=Path,
        required=True,
        help="Path to Enformer overlap tables/ dir (for chromosome→split mapping)",
    )
    parser.add_argument(
        "--enformer-zarr",
        type=Path,
        default=None,
        help="Path to Enformer overlap dataset.zarr (for celltype lists). Defaults to enformer-tables/../dataset.zarr",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory (will contain dataset.zarr/ and tables/)",
    )
    parser.add_argument("--n-workers", type=int, default=16, help="Number of parallel workers for bigwig reading")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for zarr writing")
    parser.add_argument(
        "--species",
        nargs="+",
        default=["Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"],
        help="Species to build (default: all 3)",
    )
    args = parser.parse_args()

    # Resolve paths
    enformer_zarr = args.enformer_zarr or (args.enformer_tables.parent / "dataset.zarr")
    out_zarr = args.out_dir / "dataset.zarr"
    tables_dir = args.out_dir / "tables"
    work_dir = args.out_dir / "work"

    # Create directories
    out_zarr.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Build species configs
    species_configs = {}
    for species in args.species:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Preparing {species}")
        logger.info(f"{'=' * 60}")
        species_configs[species] = build_species_config(
            species=species,
            peaks_dir=args.peaks_dir,
            fasta_dir=args.fasta_dir,
            enformer_zarr_root=enformer_zarr,
            work_dir=work_dir,
        )

    # Build zarr config
    zarr_cfg = {
        "sequence_length": DCNN_WINDOW_LENGTH,
        "bin_size": DCNN_BIN_SIZE,
        "batch_size": args.batch_size,
        "n_workers": args.n_workers,
        "aggregation_method": "mean",
        "store_seq_onehot": False,
        "alignment_dir": None,
        "out_zarr": str(out_zarr),
        "species": species_configs,
    }

    # Run zarr build
    logger.info(f"\n{'=' * 60}")
    logger.info("Building zarr dataset...")
    logger.info(f"{'=' * 60}")
    logger.info(f"Output: {out_zarr}")
    logger.info(f"Window length: {DCNN_WINDOW_LENGTH}bp, Bin size: {DCNN_BIN_SIZE}bp (scalar output)")
    logger.info(f"Species: {list(species_configs.keys())}")

    build_from_cfg(zarr_cfg)

    # Assign splits from Enformer orthology chromosomes
    logger.info(f"\n{'=' * 60}")
    logger.info("Assigning splits from Enformer orthology chromosomes...")
    logger.info(f"{'=' * 60}")

    for species in args.species:
        assign_splits_from_enformer(
            tables_dir=tables_dir,
            enformer_tables_dir=args.enformer_tables,
            species=species,
        )

    logger.info(f"\n{'=' * 60}")
    logger.info("Done! Dataset ready at: {out_zarr.parent}")
    logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
