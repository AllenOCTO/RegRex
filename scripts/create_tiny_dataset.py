#!/usr/bin/env python3
"""
Create a tiny test dataset by sampling from existing zarr store.

This creates a small dataset perfect for testing training loops (2-3 epochs).

Usage:

python scripts/create_tiny_dataset.py \
  --zarr-root /path/to/full_dataset.zarr/ \
  --output-root /path/to/tiny_dataset.zarr/ \
  --samples-per-specie 100 \
  --species Homo_sapiens Macaca_mulatta Callithrix_jacchus \
  --index-dir /path/to/index/ \
  --output-index-dir /path/to/tiny_index/ \
  --tables-dir /path/to/tables/
"""

import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from tqdm import tqdm

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="INFO")


def create_tiny_zarr(
    source_zarr: Path,
    output_zarr: Path,
    source_index_dir: Path,
    output_index_dir: Path,
    species_list: list[str],
    samples_per_specie: int = 100,
    seed: int = 42,
):
    """
    Create a tiny zarr dataset by sampling from full dataset.

    Args:
        source_zarr: Path to full zarr dataset
        output_zarr: Path to output tiny zarr
        source_index_dir: Path to source index directory with splits
        output_index_dir: Path to output index directory
        species_list: List of species to include
        samples_per_specie: Number of samples per specie per split
        seed: Random seed
    """
    np.random.seed(seed)

    # Open source zarr
    logger.info(f"Opening source zarr: {source_zarr}")
    source_root = zarr.open(str(source_zarr), mode="r")

    # Create output zarr
    logger.info(f"Creating output zarr: {output_zarr}")
    if output_zarr.exists():
        logger.warning(f"Output zarr exists, removing: {output_zarr}")
        shutil.rmtree(output_zarr)
    output_root = zarr.open(str(output_zarr), mode="w")

    # Load source splits
    source_splits_path = source_index_dir / "splits.pkl"
    logger.info(f"Loading splits from: {source_splits_path}")
    with open(source_splits_path, "rb") as f:
        source_splits = pickle.load(f)

    # Create new splits
    new_splits = {
        "train": {},
        "val": {},
        "test": {},
    }

    # Process each specie
    for specie in species_list:
        logger.info(f"Processing {specie}...")

        if specie not in source_root:
            logger.warning(f"Specie {specie} not found in source zarr, skipping")
            continue

        source_group = source_root[specie]
        output_group = output_root.create_group(specie)

        # Copy metadata
        for key, value in source_group.attrs.items():
            output_group.attrs[key] = value

        # Get full dataset info
        total_samples = source_group["seq"].shape[0]
        seq_shape = source_group["seq"].shape[1:]
        target_shape = source_group["target"].shape[1:]
        mask_shape = source_group["mask"].shape[1:]

        logger.info(f"  Source has {total_samples} samples")
        logger.info(f"  Seq shape: {seq_shape}, Target shape: {target_shape}")

        # Sample indices for each split
        split_samples = {}
        split_indices = {}

        for split in ["train", "val", "test"]:
            if specie not in source_splits[split]:
                logger.warning(f"  {specie} not in {split} split, skipping")
                continue

            source_indices = source_splits[split][specie]
            n_available = len(source_indices)
            n_to_sample = min(samples_per_specie, n_available)

            # Random sample
            sampled_indices = np.random.choice(source_indices, size=n_to_sample, replace=False)
            sampled_indices = sorted(sampled_indices)  # Sort for sequential access

            split_samples[split] = sampled_indices
            logger.info(f"  {split}: sampled {n_to_sample} from {n_available}")

        # Calculate total samples for this specie
        total_tiny_samples = sum(len(indices) for indices in split_samples.values())

        # Create arrays in output zarr
        logger.info(f"  Creating arrays for {total_tiny_samples} total samples")

        output_group.create_array(
            "seq",
            shape=(total_tiny_samples,) + seq_shape,
            chunks=(min(64, total_tiny_samples),) + seq_shape,
            dtype=source_group["seq"].dtype,
        )

        output_group.create_array(
            "target",
            shape=(total_tiny_samples,) + target_shape,
            chunks=(min(64, total_tiny_samples),) + target_shape,
            dtype=source_group["target"].dtype,
        )

        output_group.create_array(
            "mask",
            shape=(total_tiny_samples,) + mask_shape,
            chunks=(min(64, total_tiny_samples),) + mask_shape,
            dtype=source_group["mask"].dtype,
        )

        # Copy similarity if exists
        if "similarity" in source_group:
            sim_shape = source_group["similarity"].shape[1:]
            output_group.create_array(
                "similarity",
                shape=(total_tiny_samples,) + sim_shape,
                chunks=(min(64, total_tiny_samples),) + sim_shape,
                dtype=source_group["similarity"].dtype,
            )
            # Copy attributes
            for key, value in source_group["similarity"].attrs.items():
                output_group["similarity"].attrs[key] = value

        # Copy data
        new_idx = 0
        for split in ["train", "val", "test"]:
            if split not in split_samples:
                continue

            indices = split_samples[split]
            n_samples = len(indices)

            logger.info(f"  Copying {split} data ({n_samples} samples)...")

            # Create mapping: new indices in tiny dataset
            new_split_indices = list(range(new_idx, new_idx + n_samples))
            split_indices[split] = new_split_indices

            # Copy data in batches for efficiency
            batch_size = 10
            for i in tqdm(range(0, n_samples, batch_size), desc=f"    Copying {split}"):
                batch_end = min(i + batch_size, n_samples)
                source_batch = indices[i:batch_end]
                target_batch = slice(new_idx + i, new_idx + batch_end)

                output_group["seq"][target_batch] = source_group["seq"][source_batch]
                output_group["target"][target_batch] = source_group["target"][source_batch]
                output_group["mask"][target_batch] = source_group["mask"][source_batch]

                if "similarity" in source_group:
                    output_group["similarity"][target_batch] = source_group["similarity"][source_batch]

            new_idx += n_samples

        # Store new split indices
        for split, indices in split_indices.items():
            new_splits[split][specie] = indices

        logger.info(f"  ✓ {specie} complete: {new_idx} samples total")

    # Save new splits
    output_index_dir.mkdir(parents=True, exist_ok=True)
    output_splits_path = output_index_dir / "splits.pkl"

    logger.info(f"Saving new splits to: {output_splits_path}")
    with open(output_splits_path, "wb") as f:
        pickle.dump(new_splits, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Create summary
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Created tiny dataset at: {output_zarr}")
    logger.info(f"Created splits at: {output_index_dir}")
    logger.info("")
    logger.info("Samples per specie per split:")
    for specie in species_list:
        if specie in new_splits["train"]:
            train_n = len(new_splits["train"][specie])
            val_n = len(new_splits["val"][specie])
            test_n = len(new_splits["test"][specie])
            total_n = train_n + val_n + test_n
            logger.info(f"  {specie}: train={train_n}, val={val_n}, test={test_n}, total={total_n}")
    logger.info("=" * 80)


def copy_coords_tables(
    source_tables_dir: Path,
    output_tables_dir: Path,
    species_list: list[str],
    new_splits: dict,
):
    """
    Copy and filter coords tables for the tiny dataset.

    Args:
        source_tables_dir: Source tables directory
        output_tables_dir: Output tables directory
        species_list: List of species
        new_splits: New splits dict with indices
    """
    output_tables_dir.mkdir(parents=True, exist_ok=True)

    for specie in species_list:
        source_coords = source_tables_dir / f"{specie}_coords.parquet"

        if not source_coords.exists():
            logger.warning(f"Coords file not found: {source_coords}")
            continue

        # Load full coords
        coords_df = pd.read_parquet(source_coords)

        # Get all indices for this specie across splits
        all_indices = []
        for split in ["train", "val", "test"]:
            if specie in new_splits[split]:
                all_indices.extend(new_splits[split][specie])

        if not all_indices:
            continue

        # Filter to only sampled indices
        # Note: This assumes coords are in same order as zarr indices
        tiny_coords = coords_df.iloc[sorted(all_indices)].reset_index(drop=True)

        # Save
        output_coords = output_tables_dir / f"{specie}_coords.parquet"
        tiny_coords.to_parquet(output_coords, index=False)

        logger.info(f"Copied coords for {specie}: {len(tiny_coords)} rows")


def main():
    parser = argparse.ArgumentParser(description="Create tiny test dataset")
    parser.add_argument("--zarr-root", type=Path, required=True, help="Source zarr root")
    parser.add_argument("--output-root", type=Path, required=True, help="Output zarr root")
    parser.add_argument("--index-dir", type=Path, required=True, help="Source index directory")
    parser.add_argument("--output-index-dir", type=Path, required=True, help="Output index directory")
    parser.add_argument(
        "--species",
        nargs="+",
        required=True,
        help="Species to include",
    )
    parser.add_argument(
        "--samples-per-specie",
        type=int,
        default=100,
        help="Samples per specie per split (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        help="Source tables directory (optional, for copying coords)",
    )
    parser.add_argument(
        "--output-tables-dir",
        type=Path,
        help="Output tables directory (optional)",
    )

    args = parser.parse_args()

    # Create tiny zarr
    create_tiny_zarr(
        source_zarr=args.zarr_root,
        output_zarr=args.output_root,
        source_index_dir=args.index_dir,
        output_index_dir=args.output_index_dir,
        species_list=args.species,
        samples_per_specie=args.samples_per_specie,
        seed=args.seed,
    )

    # Copy coords tables if provided
    if args.tables_dir and args.output_tables_dir:
        logger.info("\nCopying coords tables...")

        # Load new splits to know which indices to copy
        with open(args.output_index_dir / "splits.pkl", "rb") as f:
            new_splits = pickle.load(f)

        copy_coords_tables(
            source_tables_dir=args.tables_dir,
            output_tables_dir=args.output_tables_dir,
            species_list=args.species,
            new_splits=new_splits,
        )


if __name__ == "__main__":
    main()
