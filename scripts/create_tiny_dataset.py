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


def create_tiny_multispecie_zarr(
    input_path: Path,
    output_path: Path,
    species_list: list[str],
    fraction: float = 0.1,
    seed: int = 42,
):
    """
    Create a tiny zarr dataset by sampling from full dataset.

    Args:
        input_path: Path to full dataset root directory
        output_path: Path to output directory to save tiny multispecie zarr
        species_list: List of species to include
        fraction: Fraction of samples to include per specie per split
        seed: Random seed

    """
    np.random.seed(seed)

    # Open input zarr
    input_zarr = input_path / "dataset.zarr"
    input_tables_dir = input_path / "tables"
    input_split_dir = input_path / "split"
    for dname, dpath in {
        "input_zarr": input_zarr,
        "input_tables_dir": input_tables_dir,
        "input_split_dir": input_split_dir,
    }.items():
        if not dpath.exists():
            msg = f"Expecting {dname} at {dpath}, but not found."
            logger.error(msg)
            raise FileNotFoundError(msg)

    # Create output directories
    output_zarr = output_path / "dataset.zarr"
    output_tables_dir = output_path / "tables"
    output_tables_dir.mkdir(parents=True, exist_ok=True)
    output_split_dir = output_path / "split"
    output_split_dir.mkdir(parents=True, exist_ok=True)

    if output_zarr.exists():
        logger.warning(f"Output zarr exists, removing: {output_zarr}")
        shutil.rmtree(output_zarr)

    # Open zarr stores (no context manager needed)
    input_root = zarr.open(str(input_zarr), mode="r")
    destination_root = zarr.open(str(output_zarr), mode="w")

    try:
        # Process each specie
        for specie in species_list:
            logger.info(f"Processing {specie}...")

            if specie not in input_root:
                logger.warning(f"Specie {specie} not found in input zarr, skipping")
                continue

            # read in the parquet splits
            species_split_parquet = input_split_dir / f"{specie}_coords_split.parquet"
            species_table_parquet = input_tables_dir / f"{specie}_coords.parquet"

            for fname, fpath in {
                "coords parquet": species_table_parquet,
                "split parquet": species_split_parquet,
            }.items():
                if not fpath.exists():
                    msg = f"{fname} expected at {fpath}, but not found."
                    logger.error(msg)
                    raise FileNotFoundError(msg)

            splits_df = pd.read_parquet(species_split_parquet)
            splits_df = splits_df.groupby("split", group_keys=False).sample(frac=fraction, random_state=seed)
            new_indices = sorted(splits_df.index.tolist())
            splits_df = splits_df.sort_index()

            table_df = pd.read_parquet(species_table_parquet)
            table_df = table_df.loc[new_indices]
            # sanity check if ids in tables and splits match
            if not all(splits_df.index == table_df.index):
                msg = f"Mismatch between splits and tables indices for specie {specie}"
                logger.error(msg)
                raise ValueError(msg)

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
            splits_df.reset_index(drop=True).to_parquet(
                output_split_dir / f"{specie}_coords_split.parquet", index=False
            )
            table_df.reset_index(drop=True).to_parquet(output_tables_dir / f"{specie}_coords.parquet", index=False)

            logger.info(f"SUCCESS: {specie} complete: {len(splits_df)} samples total.")
            logger.info(
                f"train: {len(splits_df[splits_df['split'] == 'train'])}, "
                f"val: {len(splits_df[splits_df['split'] == 'val'])}, "
                f"test: {len(splits_df[splits_df['split'] == 'test'])}"
            )

    finally:
        # Close zarr stores
        if hasattr(input_root, "store"):
            input_root.store.close()
        if hasattr(destination_root, "store"):
            destination_root.store.close()

    # Create summary
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Created tiny dataset at: {output_zarr}")
    logger.info(f"Created splits at: {output_split_dir}")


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
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
