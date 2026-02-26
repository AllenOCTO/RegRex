#!/usr/bin/env python3
"""Create deterministic synthetic datasets for Enformer and DilatedCNN training tests."""

from __future__ import annotations

import argparse
from pathlib import Path

from enhancerdesigner.data.synthetic_test_data import create_synthetic_single_species_dataset
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create controlled synthetic zarr datasets for model training smoke tests."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory where datasets will be created.",
    )
    parser.add_argument("--species", type=str, default="Homo_sapiens", help="Species/group name in zarr.")
    parser.add_argument("--regions-per-split", type=int, default=32, help="Number of regions for each split.")
    parser.add_argument("--n-targets", type=int, default=2, help="Number of targets/tracks.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help="Optional FASTA path. If provided, regions use real sequence; otherwise random sequence indices are used.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing dataset directories.")

    parser.add_argument(
        "--enformer-sequence-length",
        type=int,
        default=196_608,
        help="Sequence length for Enformer-style dataset.",
    )
    parser.add_argument(
        "--enformer-output-bins",
        type=int,
        default=869,
        help="Target bins for Enformer-style dataset.",
    )
    parser.add_argument(
        "--dilated-sequence-length",
        type=int,
        default=2_114,
        help="Sequence length for DilatedCNN-style dataset.",
    )

    parser.add_argument(
        "--train-chroms",
        nargs="+",
        default=["chr20"],
        help="Train split chromosomes.",
    )
    parser.add_argument(
        "--val-chroms",
        nargs="+",
        default=["chr21"],
        help="Validation split chromosomes.",
    )
    parser.add_argument(
        "--test-chroms",
        nargs="+",
        default=["chr22"],
        help="Test split chromosomes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split_chroms = {
        "train": args.train_chroms,
        "val": args.val_chroms,
        "test": args.test_chroms,
    }

    enformer_dir = (
        args.output_root
        / f"enformer_test_{args.n_targets}targets_{args.enformer_output_bins}bins_L{args.enformer_sequence_length}"
    )
    dilated_dir = args.output_root / f"dilatedcnn_test_{args.n_targets}targets_scalar_L{args.dilated_sequence_length}"

    create_synthetic_single_species_dataset(
        dataset_dir=enformer_dir,
        species=args.species,
        sequence_length=args.enformer_sequence_length,
        output_bins=args.enformer_output_bins,
        n_targets=args.n_targets,
        n_regions_per_split=args.regions_per_split,
        split_chroms=split_chroms,
        seed=args.seed,
        fasta_path=args.fasta,
        overwrite=args.overwrite,
    )

    create_synthetic_single_species_dataset(
        dataset_dir=dilated_dir,
        species=args.species,
        sequence_length=args.dilated_sequence_length,
        output_bins=1,
        n_targets=args.n_targets,
        n_regions_per_split=args.regions_per_split,
        split_chroms=split_chroms,
        seed=args.seed + 1,
        fasta_path=args.fasta,
        overwrite=args.overwrite,
    )

    logger.info("Created datasets:")
    logger.info("  - %s", enformer_dir)
    logger.info("  - %s", dilated_dir)
    logger.info("Each directory contains dataset.zarr, tables/, and split_config.yaml")


if __name__ == "__main__":
    main()
