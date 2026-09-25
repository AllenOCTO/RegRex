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

from regrex.data.annotations import MissingAnnotationError
from regrex.data.dataset_store import DATASET_ZARR_FORMAT, open_store, publish, resolve, stamp_schema_version
from regrex.utils.logger import setup_logger

_TRACK_NAME_ATTRS = ("celltype_names", "n_celltypes", "descriptions")
"""Group/array attrs describing track identity; that identity lives in the ``tracks`` annotation,
so these are never copied into the tiny store."""

logger = setup_logger(__name__, level="DEBUG")


def verify_dataset_integrity(zarr_path: Path, species: str) -> bool:
    """
    Verify dataset integrity between zarr and its sequence annotation.

    Args:
        zarr_path: Path to zarr store
        species: Species name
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

    # Annotations are optional: a tiny copy of a source without a sequence annotation has none
    # either, so there is nothing to check against.
    try:
        coords = resolve(zarr_path, species, "sequences").read()
    except MissingAnnotationError:
        logger.warning(f"[{species}] No sequence annotation in the tiny dataset; skipping annotation checks.")
        return True

    # Check if lengths match
    zarr_len = specie_group["seq"].shape[0]
    coords_len = len(coords)

    if zarr_len != coords_len:
        logger.error(f"[{species}] Length mismatch! zarr: {zarr_len}, sequence annotation: {coords_len}")
        return False

    logger.info(f"[{species}] ✓ Lengths match: {zarr_len} samples")

    # Check if index is sequential 0-based
    if not coords.index.equals(pd.RangeIndex(len(coords))):
        logger.error(
            f"[{species}] sequence annotation index is not sequential 0-based! "
            f"Index: min={coords.index.min()}, max={coords.index.max()}, len={len(coords)}"
        )
        return False

    logger.info(f"[{species}] ✓ Index is sequential 0-based")

    # Check if id in the sequence annotation matches id in zarr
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
            logger.error(f"  Position {idx}: zarr='{zarr_id}', sequence annotation='{coords_id}'")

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


def _sample_positions(
    n_rows: int, split: pd.Series | None, *, fraction: float, n_samples: int | None, seed: int
) -> list[int]:
    """Row positions to keep: sampled per split group when ``split`` is given, as one group
    otherwise (no split scheme to sample within)."""
    frame = pd.DataFrame({"_split": split if split is not None else pd.Series(["all"] * n_rows)})
    if n_samples is not None:
        sampled = frame.groupby("_split", group_keys=False).apply(
            lambda x: x.sample(n=min(n_samples, len(x)), random_state=seed)
        )
    else:
        sampled = frame.groupby("_split", group_keys=False).sample(frac=fraction, random_state=seed)
    return sorted(sampled.index.tolist())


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
    if not input_zarr.exists():
        msg = f"Expecting input_zarr at {input_zarr}, but not found."
        logger.error(msg)
        raise FileNotFoundError(msg)

    input_root = open_store(input_zarr)

    # Create output directories
    output_zarr = output_path / "dataset.zarr"
    output_path.mkdir(parents=True, exist_ok=True)

    if output_zarr.exists():
        logger.warning(f"Output zarr exists, removing: {output_zarr}")
        shutil.rmtree(output_zarr)

    # Open zarr stores (no context manager needed)
    destination_root = zarr.open(str(output_zarr), mode="w", zarr_format=DATASET_ZARR_FORMAT)
    if not isinstance(destination_root, zarr.Group):
        msg = f"Expected a Zarr group at {output_zarr}, got {type(destination_root).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    stamp_schema_version(destination_root)
    processed_species = []
    try:
        # Process each specie
        for specie in species_list:
            logger.info(f"Processing {specie}...")

            if specie not in input_root:
                logger.warning(f"Specie {specie} not found in input zarr, skipping")
                continue

            specie_group = input_root[specie]
            n_rows = int(specie_group["seq"].shape[0])

            # The sequence annotation is optional; sample uniformly (one group) without it.
            try:
                sequences_ref = resolve(input_zarr, specie, "sequences")
                sequences_ds = sequences_ref.dataset()
            except MissingAnnotationError:
                logger.warning(f"[{specie}] No sequence annotation in the source; sampling uniformly.")
                sequences_ds = None

            split = None
            if sequences_ds is not None:
                if "split" in sequences_ds.data_vars:
                    split = pd.Series(np.asarray(sequences_ds["split"].values))
                else:
                    logger.warning(f"[{specie}] sequence annotation has no 'split' column; sampling uniformly.")

            new_indices = _sample_positions(n_rows, split, fraction=fraction, n_samples=n_samples, seed=seed)

            # Create the species group in destination
            dest_specie_group = destination_root.create_group(specie)
            dest_specie_group.attrs.update({k: v for k, v in specie_group.attrs.items() if k not in _TRACK_NAME_ATTRS})

            # Iterate through all arrays in the species group (never "annotations", a subgroup)
            for array_name in specie_group.array_keys():
                logger.debug(f"  Subsetting {specie}/{array_name}...")
                arr = specie_group[array_name]
                subsetted_data = arr.oindex[new_indices]
                dest_arr = dest_specie_group.create_array(array_name, data=subsetted_data, chunks=arr.chunks)
                # Copy array-level attributes, excluding track identity (owned by the tracks annotation)
                dest_arr.attrs.update({k: v for k, v in arr.attrs.items() if k not in _TRACK_NAME_ATTRS})

            provenance = {
                "subsetted_from": {"store": str(input_zarr), "species": specie},
                "n_sampled_rows": len(new_indices),
            }

            # Publish the subsetted SOURCE sequence annotation directly (isel + publish), so every
            # column's description/role/attrs survives -- never rebuilt from a bare DataFrame.
            if sequences_ds is not None:
                subset_sequences_ds = sequences_ds.isel({sequences_ref.axis.dim: new_indices})
                publish(
                    output_zarr,
                    specie,
                    "sequences",
                    subset_sequences_ds,
                    produced_by="scripts/create_tiny_dataset.py",
                    provenance=provenance,
                )
            else:
                logger.info(f"[{specie}] No sequence annotation to copy.")

            # Tracks are copied whole (never subsetted); skip if the source has none.
            try:
                tracks_ds = resolve(input_zarr, specie, "tracks").dataset()
            except MissingAnnotationError:
                logger.info(f"[{specie}] No tracks annotation to copy.")
            else:
                publish(
                    output_zarr,
                    specie,
                    "tracks",
                    tracks_ds,
                    produced_by="scripts/create_tiny_dataset.py",
                    provenance=provenance,
                )

            if split is not None:
                subset_split = split.iloc[new_indices]
                logger.info(f"SUCCESS: {specie} complete: {len(new_indices)} samples total.")
                logger.info(
                    f"train: {int((subset_split == 'train').sum())}, "
                    f"val: {int((subset_split == 'val').sum())}, "
                    f"test: {int((subset_split == 'test').sum())}"
                )
            else:
                logger.info(f"SUCCESS: {specie} complete: {len(new_indices)} samples total (no split scheme).")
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
        is_valid = verify_dataset_integrity(output_zarr, specie)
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
