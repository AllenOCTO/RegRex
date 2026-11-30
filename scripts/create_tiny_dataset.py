#!/usr/bin/env python3
"""
Create a tiny test dataset by sampling from existing zarr store.

This creates a small dataset perfect for testing training loops (2-3 epochs).

Usage:

python scripts/create_tiny_dataset.py \
    --input-path /path/to/dataset \
    --output-path /path/to/tiny/dataset \
    --species species1 species2 \
    --fraction 0.1 \
    --seed 42

"""

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from regrex.data.storage.annotation_storage import publish, resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR, AxisName, MissingAnnotationError
from regrex.data.storage.dataset_store import (
    DATASET_ZARR_FORMAT,
    AnnotationInventory,
    open_store,
    read_inventory,
    species_group,
    stamp_schema_version,
)
from regrex.data.storage.store_arrays import validate_species_arrays
from regrex.utils.logger import setup_logger

_TRACK_NAME_ATTRS = ("celltype_names", "n_celltypes", "descriptions")
"""Group/array attrs describing track identity; that identity lives in the ``tracks`` annotation,
so these are never copied into the tiny store."""

logger = setup_logger(__name__, level="DEBUG")


@dataclass(frozen=True)
class _PreparedSpecies:
    """Verified source metadata and sampled positions for one species."""

    name: str
    indices: list[int]
    sequences: xr.Dataset | None
    sequence_dim: str | None
    tracks: xr.Dataset | None
    sequence_source: dict[str, object] | None
    track_source: dict[str, object] | None
    split: pd.Series | None
    sampling: dict[str, object]


def verify_dataset_integrity(zarr_path: Path, species: str) -> bool:
    """Verify core arrays and sequence-annotation alignment for one species.

    Args:
        zarr_path: Path to Zarr store.
        species: Species name.

    Returns:
        True if integrity checks pass.
    """
    logger.info(f"[{species}] Verifying dataset integrity...")
    root = open_store(zarr_path)
    try:
        group = species_group(root, species)
        n_rows, _output_bins, _n_tracks = validate_species_arrays(group, label=f"[{species}]")
        inventory = read_inventory(root)
        try:
            coords = resolve(zarr_path, species, "sequences", root=root, inventory=inventory).read()
        except MissingAnnotationError:
            logger.warning(f"[{species}] No sequence annotation in the tiny dataset; skipping annotation checks.")
            return True

        if not coords.index.equals(pd.RangeIndex(len(coords))):
            logger.error(f"[{species}] sequence annotation index is not sequential 0-based.")
            return False
        ids = np.asarray(cast(zarr.Array, group["id"])[:])
        annotation_ids = np.asarray(coords["id"])
        if not np.array_equal(ids, annotation_ids):
            logger.error(f"[{species}] Stored and annotated IDs differ.")
            return False
        if "split" in coords.columns:
            split_counts = coords["split"].value_counts()
            logger.info(
                "[%s] Found splits: %s",
                species,
                ", ".join(f"{name}={count}" for name, count in sorted(split_counts.items())),
            )
        logger.info(f"[{species}] All integrity checks passed for {n_rows} samples.")
        return True
    finally:
        root.store.close()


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


def _selection_digest(group: zarr.Group, indices: list[int]) -> str:
    """Stable SHA-256 over the exact ordered source positions and IDs selected."""
    source_ids = np.asarray(cast(zarr.Array, group["id"]).oindex[np.asarray(indices, dtype=np.int64)])
    selected = [
        {"position": int(position), "id": str(source_id)}
        for position, source_id in zip(indices, source_ids.tolist(), strict=True)
    ]
    payload = json.dumps(selected, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_annotation(identity: dict[str, object], dataset: xr.Dataset) -> dict[str, object]:
    """JSON-serializable identity and prior provenance of a source annotation."""
    return {"identity": identity, "provenance": dataset.attrs.get(PROVENANCE_ATTR)}


def _preflight_source(
    input_zarr: Path,
    input_root: zarr.Group,
    inventory: AnnotationInventory,
    species_list: list[str],
    *,
    fraction: float,
    n_samples: int | None,
    seed: int,
) -> list[_PreparedSpecies]:
    """Validate every requested source species and annotation before destination writes."""
    unknown = [name for name in species_list if not isinstance(input_root.get(name), zarr.Group)]
    if unknown:
        available = sorted(name for name in input_root.group_keys() if isinstance(input_root.get(name), zarr.Group))
        msg = f"Species {unknown} not found in the source store; available groups: {available}."
        logger.error(msg)
        raise ValueError(msg)

    prepared: list[_PreparedSpecies] = []
    for name in species_list:
        group = species_group(input_root, name)
        n_rows, _output_bins, _n_tracks = validate_species_arrays(group, label=f"[{name}]")

        sequences_entry = inventory.entry_for(name, "sequences")
        if sequences_entry is None:
            logger.warning(f"[{name}] No sequence annotation in the source; sampling uniformly.")
            sequences_ds = None
            sequence_dim = None
            sequence_source = None
        else:
            sequences_ref = resolve(input_zarr, name, "sequences", root=input_root, inventory=inventory)
            sequences_ds = sequences_ref.dataset()
            sequence_dim = sequences_ref.axis.dim
            sequence_source = _source_annotation(sequences_ref.identity(), sequences_ds)

        tracks_entry = inventory.entry_for(name, "tracks")
        if tracks_entry is None:
            tracks_ds = None
            track_source = None
        else:
            tracks_ref = resolve(input_zarr, name, "tracks", root=input_root, inventory=inventory)
            tracks_ds = tracks_ref.dataset()
            track_source = _source_annotation(tracks_ref.identity(), tracks_ds)

        split = None
        if sequences_ds is not None:
            if "split" in sequences_ds.data_vars:
                split = pd.Series(np.asarray(sequences_ds["split"].values))
            else:
                logger.warning(f"[{name}] sequence annotation has no 'split' column; sampling uniformly.")
        indices = _sample_positions(n_rows, split, fraction=fraction, n_samples=n_samples, seed=seed)
        sampling: dict[str, object] = {
            "seed": int(seed),
            "selected_rows_sha256": _selection_digest(group, indices),
        }
        if n_samples is None:
            sampling["fraction"] = float(fraction)
        else:
            sampling["n_samples"] = int(n_samples)
        prepared.append(
            _PreparedSpecies(
                name,
                indices,
                sequences_ds,
                sequence_dim,
                tracks_ds,
                sequence_source,
                track_source,
                split,
                sampling,
            )
        )
    return prepared


def _write_staged_store(
    input_zarr: Path,
    input_root: zarr.Group,
    staged_zarr: Path,
    prepared: list[_PreparedSpecies],
) -> None:
    """Write a fully preflighted subset to a new staged store."""
    destination_root = zarr.open_group(str(staged_zarr), mode="w", zarr_format=DATASET_ZARR_FORMAT)
    if not isinstance(destination_root, zarr.Group):
        msg = f"Expected a Zarr group at {staged_zarr}, got {type(destination_root).__name__}."
        logger.error(msg)
        raise TypeError(msg)
    stamp_schema_version(destination_root)
    try:
        for item in prepared:
            logger.info(f"Processing {item.name}...")
            source_group = species_group(input_root, item.name)
            destination_group = destination_root.create_group(item.name)
            destination_group.attrs.update(
                {key: value for key, value in source_group.attrs.items() if key not in _TRACK_NAME_ATTRS}
            )
            for array_name in source_group.array_keys():
                logger.debug(f"  Subsetting {item.name}/{array_name}...")
                source_array = cast(zarr.Array, source_group[array_name])
                indices = np.asarray(item.indices, dtype=np.int64)
                subsetted_data = np.asarray(source_array.oindex[indices])
                destination_array = destination_group.create_array(
                    array_name, data=subsetted_data, chunks=source_array.chunks
                )
                destination_array.attrs.update(
                    {key: value for key, value in source_array.attrs.items() if key not in _TRACK_NAME_ATTRS}
                )

            source = {"store": str(input_zarr), "species": item.name}
            provenance: dict[str, object] = {
                "n_sampled_rows": len(item.indices),
                "sampling": item.sampling,
            }
            if item.sequences is not None:
                assert item.sequence_dim is not None
                assert item.sequence_source is not None
                publish(
                    staged_zarr,
                    item.name,
                    "sequences",
                    item.sequences.isel({item.sequence_dim: item.indices}),
                    produced_by="scripts/create_tiny_dataset.py",
                    provenance={
                        **provenance,
                        "subsetted_from": {**source, "annotation": item.sequence_source},
                    },
                )
            else:
                logger.info(f"[{item.name}] No sequence annotation to copy.")
            if item.tracks is not None:
                assert item.track_source is not None
                publish(
                    staged_zarr,
                    item.name,
                    "tracks",
                    item.tracks,
                    produced_by="scripts/create_tiny_dataset.py",
                    provenance={
                        **provenance,
                        "subsetted_from": {**source, "annotation": item.track_source},
                    },
                )
            else:
                logger.info(f"[{item.name}] No tracks annotation to copy.")

            if item.split is not None:
                subset_split = item.split.iloc[np.asarray(item.indices, dtype=np.int64)]
                logger.info(f"SUCCESS: {item.name} complete: {len(item.indices)} samples total.")
                logger.info(
                    f"train: {int((subset_split == 'train').sum())}, "
                    f"val: {int((subset_split == 'val').sum())}, "
                    f"test: {int((subset_split == 'test').sum())}"
                )
            else:
                logger.info(f"SUCCESS: {item.name} complete: {len(item.indices)} samples total (no split scheme).")
    finally:
        destination_root.store.close()


def _verify_staged_store(staged_zarr: Path, prepared: list[_PreparedSpecies]) -> None:
    """Verify core arrays and every registered annotation in the staged result."""
    root = open_store(staged_zarr)
    try:
        inventory = read_inventory(root)
        for item in prepared:
            validate_species_arrays(species_group(root, item.name), label=f"[{item.name}]")
            expected: dict[AxisName, bool] = {
                "sequences": item.sequences is not None,
                "tracks": item.tracks is not None,
            }
            for axis, should_exist in expected.items():
                entry = inventory.entry_for(item.name, axis)
                if (entry is not None) != should_exist:
                    raise ValueError(f"[{item.name}] staged {axis} annotation presence differs from the source.")
                if entry is not None:
                    resolve(staged_zarr, item.name, axis, root=root, inventory=inventory)
    finally:
        root.store.close()


def _install_staged_store(staged_zarr: Path, output_zarr: Path) -> None:
    """Replace the destination only after staging succeeds, restoring it if installation fails."""
    backup = output_zarr.with_name(f".{output_zarr.name}.{uuid4().hex}.backup")
    had_destination = output_zarr.exists()
    if had_destination:
        output_zarr.replace(backup)
    try:
        staged_zarr.replace(output_zarr)
    except BaseException:
        if had_destination:
            backup.replace(output_zarr)
        raise
    if had_destination:
        shutil.rmtree(backup, ignore_errors=True)


def create_tiny_multispecie_zarr(
    input_path: Path,
    output_path: Path,
    species_list: list[str],
    fraction: float = 0.1,
    n_samples: int | None = None,
    seed: int = 42,
) -> None:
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
    input_zarr = input_path / "dataset.zarr"
    if not input_zarr.exists():
        msg = f"Expecting input_zarr at {input_zarr}, but not found."
        logger.error(msg)
        raise FileNotFoundError(msg)

    output_zarr = output_path / "dataset.zarr"
    staged_zarr = output_path / f".{output_zarr.name}.{uuid4().hex}.tmp"
    try:
        input_root = open_store(input_zarr)
        try:
            inventory = read_inventory(input_root)
            prepared = _preflight_source(
                input_zarr,
                input_root,
                inventory,
                species_list,
                fraction=fraction,
                n_samples=n_samples,
                seed=seed,
            )
            output_path.mkdir(parents=True, exist_ok=True)
            _write_staged_store(input_zarr, input_root, staged_zarr, prepared)
        finally:
            input_root.store.close()

        logger.info("=" * 80)
        logger.info("VERIFYING DATA INTEGRITY")
        logger.info("=" * 80)
        _verify_staged_store(staged_zarr, prepared)
        _install_staged_store(staged_zarr, output_zarr)
    finally:
        if staged_zarr.exists():
            shutil.rmtree(staged_zarr, ignore_errors=True)

    logger.info("SUCCESS: All species verified and installed successfully!")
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
