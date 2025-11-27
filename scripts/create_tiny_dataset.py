#!/usr/bin/env python3
"""
Create a tiny test dataset by sampling from existing zarr store.

This creates a small dataset perfect for testing training loops (2-3 epochs).

Usage:

python scripts/create_tiny_dataset.py \
    --input-path /scratch1/ \
    --output-path /path/to/tiny/dataset \
    --species species1 species2 \
    --fraction 0.1 \
    --seed 42

"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


def verify_dataset_integrity(
    zarr_path: Path,
    tables_dir: Path,
    species: str,
) -> bool:
    """
    Verify dataset integrity between zarr and parquet.

    Args:
        zarr_path: Path to zarr store
        tables_dir: Path to tables directory
        species: Species name
        sample_size: Number of random samples to verify

    Returns:
        bool: True if integrity checks pass
    """
    logger.info(f"[{species}] Verifying dataset integrity...")

    # Load zarr
    zarr_group = zarr.open(str(zarr_path), mode="r")
    if species not in zarr_group:
        logger.error(f"[{species}] species not found in zarr!")
        return False

    specie_group = zarr_group[species]

    # Load coords
    coords_path = tables_dir / f"{species}_coords.parquet"
    if not coords_path.exists():
        logger.error(f"[{species}] Coords file not found: {coords_path}")
        return False

    coords = pd.read_parquet(coords_path)

    # Check if lengths match
    zarr_len = specie_group["seq"].shape[0]
    coords_len = len(coords)

    if zarr_len != coords_len:
        logger.error(f"[{species}] Length mismatch! zarr: {zarr_len}, parquet: {coords_len}")
        return False

    logger.info(f"[{species}] ✓ Lengths match: {zarr_len} samples")

    # Check if index is sequential 0-based
    if not coords.index.equals(pd.RangeIndex(len(coords))):
        logger.error(
            f"[{species}] Parquet index is not sequential 0-based! "
            f"Index: min={coords.index.min()}, max={coords.index.max()}, len={len(coords)}"
        )
        return False

    logger.info(f"[{species}] ✓ Index is sequential 0-based")

    # Check if id in parquet matches id in zarr
    if "id" not in specie_group:
        logger.warning(f"[{species}] No 'id' array in zarr, skipping ID verification")
        logger.info(f"[{species}] ✓ Basic integrity verified")
        return True

    # Load all IDs at once (more efficient than individual lookups)
    zarr_ids = specie_group["id"][:]
    coords_ids = coords["id"].values

    # Compare all IDs
    logger.info(f"[{species}] Comparing {zarr_len} IDs...")
    mismatches = []

    for idx in range(zarr_len):
        if zarr_ids[idx] != coords_ids[idx]:
            mismatches.append((idx, zarr_ids[idx], coords_ids[idx]))
            # Only collect first 10 mismatches for reporting
            if len(mismatches) >= 10:
                break

    if mismatches:
        logger.error(f"[{species}] Found ID mismatches (showing first {len(mismatches)}):")
        for idx, zarr_id, coords_id in mismatches:
            logger.error(f"  Position {idx}: zarr='{zarr_id}', parquet='{coords_id}'")

        # Count total mismatches if we stopped early
        if len(mismatches) >= 10:
            total_mismatches = sum(1 for i in range(zarr_len) if zarr_ids[i] != coords_ids[i])
            logger.error(f"  Total mismatches: {total_mismatches}/{zarr_len}")

        return False

    logger.info(f"[{species}] ✓ All {zarr_len} IDs match perfectly!")

    # Check if split column exists and has valid values
    if "split" in coords.columns:
        splits = coords["split"].unique()
        split_counts = coords["split"].value_counts()
        logger.info(f"[{species}] ✓ Found splits: {', '.join(f'{s}={split_counts[s]}' for s in sorted(splits))}")
    else:
        logger.warning(f"[{species}] No 'split' column in coords (might be chromosome-split mode)")

    logger.info(f"[{species}] ✓ All integrity checks passed!")
    return True


def create_tiny_multispecie_zarr(
    input_path: Path,
    output_path: Path,
    species_list: list[str],
    fraction: float = 0.1,
    n_samples: int = None,
    seed: int = 42,
):
    """
    Create a tiny zarr dataset by sampling from full dataset.

    Args:
        input_path: Path to full dataset root directory
        output_path: Path to output directory to save tiny multispecie zarr
        species_list: List of species to include
        fraction: Fraction of samples to include per specie per split
        n_samples: Number of samples to include per specie per split (overrides fraction if provided)
        seed: Random seed

    """
    np.random.seed(seed)

    # Open input zarr
    input_zarr = input_path / "dataset.zarr"
    input_tables_dir = input_path / "tables"
    for dname, dpath in {
        "input_zarr": input_zarr,
        "input_tables_dir": input_tables_dir,
    }.items():
        if not dpath.exists():
            msg = f"Expecting {dname} at {dpath}, but not found."
            logger.error(msg)
            raise FileNotFoundError(msg)

    # Create output directories
    output_zarr = output_path / "dataset.zarr"
    output_tables_dir = output_path / "tables"
    output_tables_dir.mkdir(parents=True, exist_ok=True)

    if output_zarr.exists():
        logger.warning(f"Output zarr exists, removing: {output_zarr}")
        shutil.rmtree(output_zarr)

    # Open zarr stores (no context manager needed)
    input_root = zarr.open(str(input_zarr), mode="r")
    destination_root = zarr.open(str(output_zarr), mode="w")
    processed_species = []
    try:
        # Process each specie
        for specie in species_list:
            logger.info(f"Processing {specie}...")

            if specie not in input_root:
                logger.warning(f"Specie {specie} not found in input zarr, skipping")
                continue

            # read in the parquet splits
            species_table_parquet = input_tables_dir / f"{specie}_coords.parquet"

            # check if table parquet exists
            if not species_table_parquet.exists():
                msg = f"Table parquet for specie {specie} not found at {species_table_parquet}"
                logger.error(msg)
                raise FileNotFoundError(msg)

            splits_df = pd.read_parquet(species_table_parquet)
            # check if 'split' column exists
            if "split" not in splits_df.columns:
                msg = f"'split' column not found in {species_table_parquet}"
                logger.error(msg)
                raise ValueError(msg)

            if n_samples is not None:
                splits_df = splits_df.groupby("split", group_keys=False).apply(
                    lambda x: x.sample(n=min(n_samples, len(x)), random_state=seed)
                )
            else:
                splits_df = splits_df.groupby("split", group_keys=False).sample(frac=fraction, random_state=seed)

            new_indices = sorted(splits_df.index.tolist())
            splits_df = splits_df.sort_index()

            # add original index for verification later
            splits_df["original_index"] = splits_df.index

            # Create the species group in destination
            specie_group = input_root[specie]
            dest_specie_group = destination_root.create_group(specie)
            dest_specie_group.attrs.update(specie_group.attrs)

            # Iterate through all arrays in the species group
            for array_name in specie_group.array_keys():
                logger.debug(f"  Subsetting {specie}/{array_name}...")
                arr = specie_group[array_name]
                subsetted_data = arr.oindex[new_indices]
                dest_arr = dest_specie_group.create_array(array_name, data=subsetted_data, chunks=arr.chunks)
                # Copy array-level attributes
                dest_arr.attrs.update(arr.attrs)

            # save new splits
            splits_df.reset_index(drop=True).to_parquet(output_tables_dir / f"{specie}_coords.parquet", index=False)

            logger.info(f"SUCCESS: {specie} complete: {len(splits_df)} samples total.")
            logger.info(
                f"train: {len(splits_df[splits_df['split'] == 'train'])}, "
                f"val: {len(splits_df[splits_df['split'] == 'val'])}, "
                f"test: {len(splits_df[splits_df['split'] == 'test'])}"
            )
            processed_species.append(specie)

    finally:
        # Close zarr stores
        if hasattr(input_root, "store"):
            input_root.store.close()
        if hasattr(destination_root, "store"):
            destination_root.store.close()

    logger.info("=" * 80)
    logger.info("VERIFYING DATA INTEGRITY")
    logger.info("=" * 80)

    # Verify integrity of the created tiny dataset
    all_valid = True
    for specie in processed_species:
        is_valid = verify_dataset_integrity(output_zarr, output_tables_dir, specie)
        if not is_valid:
            all_valid = False

    if not all_valid:
        logger.error("Verification FAILED! Dataset may be corrupted.")
        raise ValueError("Dataset verification failed - alignment issues detected")

    logger.info("SUCCESS: All species verified successfully!")

    # Create summary
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Created tiny dataset at: {output_zarr}")


def main():
    parser = argparse.ArgumentParser(description="Create tiny test dataset")
    parser.add_argument(
        "-i",
        "--input-path",
        type=Path,
        required=True,
        help="Path to full dataset zarr root directory",
    )
    parser.add_argument(
        "-o",
        "--output-path",
        type=Path,
        required=True,
        help="Path to output tiny dataset zarr root directory",
    )
    parser.add_argument(
        "-s",
        "--species",
        type=str,
        nargs="+",
        required=True,
        help="List of species to include in tiny dataset",
    )
    parser.add_argument(
        "-f",
        "--fraction",
        type=float,
        default=0.1,
        help="Fraction of samples to include per specie per split",
    )
    parser.add_argument(
        "-n",
        "--n-samples",
        type=int,
        default=None,
        help="Number of samples to include per specie per split (overrides --fraction)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling",
    )
    args = parser.parse_args()
    create_tiny_multispecie_zarr(
        input_path=args.input_path,
        output_path=args.output_path,
        species_list=args.species,
        fraction=args.fraction,
        n_samples=args.n_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
