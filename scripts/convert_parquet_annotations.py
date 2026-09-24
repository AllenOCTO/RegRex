#!/usr/bin/env python3
"""Convert a dataset's legacy Parquet coords/specificity sidecars into Xarray annotations.

Before the ``regions``/``tracks`` annotations (see :mod:`regrex.data.annotations`) existed, a
RegRex dataset kept its per-window metadata as Parquet sidecars next to the Zarr store::

    <dataset_dir>/
        data.zarr/                      attrs: regrex_table_inventory (legacy, optional)
        tables/
            <species>_coords.parquet        chrom, start, end, id, ... [, split, fold, ...]
            <species>_specificity.parquet   id, specificity, method, is_specific  (optional)

For each requested species this script:

* reads ``<species>_coords.parquet`` (renaming ``chrom`` -> ``chromosome`` if present) and
  verifies its ``id`` column matches ``<species>/id`` exactly;
* merges ``<species>_specificity.parquet`` (if present) into ``specificity_score``/``is_specific``
  by ``id``;
* builds the ``tracks`` annotation from the ``celltype_names`` (+ ``descriptions``) attrs already
  on ``target``/the species group;
* publishes both as the ``regions``/``tracks`` annotations with
  ``provenance={"converted_from": {"path": ..., "sha256": ...}}``;
* sets the root schema version to 2 (this conversion is the one sanctioned upgrade path -- see
  :mod:`regrex.data.dataset_store`) and removes the superseded ``regrex_table_inventory`` root
  attr and the now-duplicated ``celltype_names``/``n_celltypes``/``descriptions`` attrs.

The Parquet files, and the ``seq``/``target``/``id`` arrays, are never modified or deleted. A
species already carrying registered ``regions``/``tracks`` annotations is verified (via
``check_entry``) and skipped, not silently re-converted; an invalid registration is a clear error,
not a silent skip. Re-running after a failure partway through succeeds: writing an annotation
generation and registering it is already retry-safe (see
:func:`regrex.data.dataset_store.publish`).

Usage:
    python scripts/convert_parquet_annotations.py --store /path/to/data.zarr --dry-run
    python scripts/convert_parquet_annotations.py --store /path/to/data.zarr
    python scripts/convert_parquet_annotations.py --store gs://bucket/ds/data.zarr --species human

This script will be removed once every dataset has been converted.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

import numpy as np
import pandas as pd
import zarr

from regrex.data.annotations import REGIONS, TRACKS, UNASSIGNED_SPLIT, InvalidAnnotationError, from_frame
from regrex.data.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    check_entry,
    publish_frame,
    read_inventory,
    read_schema_version,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import open_binary, path_exists, rjoin, rparent, rrelative

logger = setup_logger(__name__, show_stats=False, level="INFO")

ConversionStatus = Literal["converted", "would-convert", "already-converted"]

_PRODUCED_BY = "scripts/convert_parquet_annotations.py"
_TABLE_INVENTORY_ATTR = "regrex_table_inventory"
"""Root attr of the legacy (pre-annotation) table inventory; removed once conversion succeeds."""

"""Sentinel for a missing value in an optional legacy string column.

Annotation string variables cannot hold missing values, so a null e.g. ``split`` entry (a window
outside any split) is filled with this sentinel rather than silently dropped or left to fail
validation.
"""


@dataclass(frozen=True)
class AnnotationConversion:
    """Outcome for one species.

    Attributes:
        species: Species group.
        status: ``"converted"``, ``"would-convert"`` (dry run) or ``"already-converted"``.
        n_regions: Rows in the ``regions`` annotation.
        n_tracks: Rows in the ``tracks`` annotation.
    """

    species: str
    status: ConversionStatus
    n_regions: int = 0
    n_tracks: int = 0


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def _sha256(path: str) -> str:
    with open_binary(path) as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _resolve_table_path(store: str, species: str, kind: str, tables_dir: str | Path | None) -> str:
    directory = str(tables_dir) if tables_dir is not None else rjoin(rparent(store), "tables")
    return rjoin(directory, f"{species}_{kind}.parquet")


def _species_names(reader: zarr.Group, requested: Sequence[str] | None) -> list[str]:
    available = [name for name in sorted(reader.group_keys()) if "seq" in reader[name] and "target" in reader[name]]  # type: ignore[operator]
    if requested is None:
        return available
    unknown = [name for name in requested if name not in available]
    if unknown:
        _fail(ValueError, f"Species {unknown} not found in the store; species with seq+target: {available}.")
    return list(requested)


def _as_str_list(value: object, *, label: str) -> list[str]:
    """A JSON attr value as a list of str, or a clear error if it is not list-shaped."""
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        _fail(InvalidAnnotationError, f"{label} is not a list, got {type(value).__name__}.")
    return [str(v) for v in value]


def _read_track_attrs(species_group: zarr.Group) -> tuple[list[str], list[str] | None]:
    """Track identifiers (+ optional descriptions) from the legacy ``celltype_names`` attrs."""
    target_arr = species_group["target"]
    names = target_arr.attrs.get("celltype_names")
    if names is None:
        names = species_group.attrs.get("celltype_names")
    if names is None:
        _fail(
            InvalidAnnotationError,
            f"[{species_group.basename}] no 'celltype_names' attr on 'target' or the species group; cannot build tracks.",
        )
    descriptions = target_arr.attrs.get("descriptions")
    label = f"[{species_group.basename}]"
    return _as_str_list(names, label=f"{label} celltype_names"), (
        _as_str_list(descriptions, label=f"{label} descriptions") if descriptions is not None else None
    )


def _fill_missing_splits(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    """Mark regions without a ``split`` value as :data:`UNASSIGNED_SPLIT`.

    Other columns with missing strings are rejected by annotation validation.
    """
    if "split" not in frame.columns:
        return frame
    n_missing = int(frame["split"].isna().sum())
    if not n_missing:
        return frame
    logger.warning("%s: %d region(s) have no split; marking them %r.", label, n_missing, UNASSIGNED_SPLIT)
    return frame.assign(split=frame["split"].fillna(UNASSIGNED_SPLIT))


def _read_and_validate(
    store: str, dataset_dir: str, reader: zarr.Group, species: str, tables_dir: str | Path | None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read, merge and validate one species' legacy tables into ``(regions, tracks, provenance)``.

    Validates against the annotation schema (raises on failure) but writes nothing, so this is
    also everything a ``--dry-run`` needs to check.
    """
    species_group = reader[species]
    if not isinstance(species_group, zarr.Group):
        _fail(ValueError, f"[{species}] is not a Zarr group.")
    coords_path = _resolve_table_path(store, species, "coords", tables_dir)
    if not path_exists(coords_path):
        _fail(FileNotFoundError, f"[{species}] no coords Parquet found at {coords_path}.")
    coords = pd.read_parquet(coords_path)
    if "chromosome" not in coords.columns:
        if "chrom" not in coords.columns:
            _fail(InvalidAnnotationError, f"[{species}] coords Parquet has neither 'chromosome' nor 'chrom'.")
        coords = coords.rename(columns={"chrom": "chromosome"})

    expected_ids = np.asarray(species_group["id"][:], dtype=object)  # type: ignore[index]
    coord_ids = np.asarray(coords["id"], dtype=object)
    if coord_ids.shape != expected_ids.shape or not np.array_equal(coord_ids, expected_ids):
        _fail(
            InvalidAnnotationError,
            f"[{species}] coords Parquet has {coord_ids.shape[0]} ids, {species}/id has {expected_ids.shape[0]}, "
            "or they differ in order/content.",
        )

    provenance: dict = {
        "converted_from": {"path": rrelative(dataset_dir, coords_path) or coords_path, "sha256": _sha256(coords_path)}
    }

    specificity_path = _resolve_table_path(store, species, "specificity", tables_dir)
    if path_exists(specificity_path):
        specificity = pd.read_parquet(specificity_path)
        method = specificity["method"].iloc[0] if "method" in specificity.columns and len(specificity) else None
        specificity = specificity.rename(columns={"specificity": "specificity_score"})
        keep = ["id", "specificity_score", "is_specific"]
        missing = [c for c in keep if c not in specificity.columns]
        if missing:
            _fail(InvalidAnnotationError, f"[{species}] specificity Parquet is missing column(s) {missing}.")
        n_before = len(coords)
        coords = coords.merge(specificity[keep], on="id", how="left", validate="one_to_one")
        if len(coords) != n_before or coords["specificity_score"].isna().any() or coords["is_specific"].isna().any():
            _fail(
                InvalidAnnotationError, f"[{species}] specificity Parquet does not cover every coords row exactly once."
            )
        provenance["converted_from"]["specificity"] = {
            "path": rrelative(dataset_dir, specificity_path) or specificity_path,
            "sha256": _sha256(specificity_path),
            "method": method,
        }

    coords = _fill_missing_splits(coords, label=f"[{species}] coords")

    celltype_names, descriptions = _read_track_attrs(species_group)
    tracks = pd.DataFrame({"track_id": celltype_names})
    if descriptions is not None:
        tracks["description"] = descriptions

    from_frame(coords, REGIONS, label=f"[{species}] regions")  # raises on schema violation
    from_frame(tracks, TRACKS, label=f"[{species}] tracks")
    return coords, tracks, provenance


def _check_already_converted(root: zarr.Group, species: str) -> AnnotationConversion | None:
    """Verified skip for a species already carrying registered annotations, else ``None``.

    Raises:
        InvalidAnnotationError: The schema version is current but the annotations are missing,
            inconsistent, or fail verification -- never silently re-converted or skipped.
    """
    inventory = read_inventory(root)
    regions_entry = inventory.entry_for(species, "regions")
    tracks_entry = inventory.entry_for(species, "tracks")
    if regions_entry is None and tracks_entry is None:
        return None
    for entry, axis in ((regions_entry, "regions"), (tracks_entry, "tracks")):
        if entry is None:
            _fail(
                InvalidAnnotationError,
                f"[{species}] schema version is already {DATASET_SCHEMA_VERSION} but the {axis} annotation is "
                "not registered; the store is inconsistent.",
            )
        status = check_entry(root, entry)
        if status.state != "ok":
            _fail(
                InvalidAnnotationError, f"[{species}] registered {axis} annotation is {status.state}: {status.detail}"
            )
    logger.info(f"[{species}] already converted (schema version {DATASET_SCHEMA_VERSION}); skipping.")
    assert regions_entry is not None and tracks_entry is not None  # narrowed by the loop above
    return AnnotationConversion(species, "already-converted", regions_entry.n_rows, tracks_entry.n_rows)


def _set_schema_version(store: str) -> None:
    """Stamp schema version 2, the one conversion is sanctioned to upgrade from unset/1."""
    root = zarr.open_group(store, mode="a")
    version = read_schema_version(root)
    if version == DATASET_SCHEMA_VERSION:
        return
    if version not in (None, 1):
        _fail(
            ValueError,
            f"unexpected existing schema version {version}; refusing to convert "
            f"(expected unset, 1, or {DATASET_SCHEMA_VERSION}).",
        )
    root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION
    logger.info(f"Set root schema version {version} -> {DATASET_SCHEMA_VERSION}.")


def _clear_legacy_attrs(store: str, species: str) -> None:
    """Remove the ``celltype_names``/``n_celltypes``/``descriptions`` attrs the tracks annotation now owns."""
    root = zarr.open_group(store, mode="a")
    species_group = root[species]
    for key in ("celltype_names", "n_celltypes"):
        species_group.attrs.pop(key, None)
    target_arr = species_group["target"]  # type: ignore[index]
    for key in ("celltype_names", "n_celltypes", "descriptions"):
        target_arr.attrs.pop(key, None)  # type: ignore[union-attr]


def _remove_table_inventory_attr(store: str) -> None:
    root = zarr.open_group(store, mode="a")
    if _TABLE_INVENTORY_ATTR in root.attrs:
        root.attrs.pop(_TABLE_INVENTORY_ATTR, None)
        logger.info(f"Removed legacy {_TABLE_INVENTORY_ATTR!r} root attr.")


def convert_parquet_annotations(
    store_path: str | Path,
    species: Sequence[str] | None = None,
    *,
    tables_dir: str | Path | None = None,
    dry_run: bool = False,
) -> tuple[AnnotationConversion, ...]:
    """Convert one dataset's legacy Parquet sidecars to ``regions``/``tracks`` annotations.

    Args:
        store_path: The ``*.zarr`` store (local path or fsspec URL).
        species: Species to convert; default all species groups with ``seq``+``target``.
        tables_dir: Directory holding the Parquet sidecars (default: ``<dataset_dir>/tables``).
        dry_run: Read and fully validate every source table, but write and register nothing.

    Returns:
        One :class:`AnnotationConversion` per species.

    Raises:
        FileNotFoundError: A species has no coords Parquet to convert.
        InvalidAnnotationError: A source table is misaligned, incomplete, or violates the
            annotation schema; or a species already at schema version 2 has a missing or invalid
            registered annotation.
        ValueError: The store's existing schema version is not one this conversion supports.
    """
    store = str(store_path)
    dataset_dir = rparent(store)
    reader = zarr.open_group(store, mode="r")
    version = read_schema_version(reader)
    names = _species_names(reader, species)

    results: list[AnnotationConversion] = []
    to_convert: list[str] = []
    for name in names:
        status = _check_already_converted(reader, name) if version == DATASET_SCHEMA_VERSION else None
        if status is not None:
            results.append(status)
            continue
        to_convert.append(name)

    if not to_convert:
        return tuple(results)
    if version not in (None, 1, DATASET_SCHEMA_VERSION):
        _fail(ValueError, f"unexpected schema version {version}; expected unset, 1, or {DATASET_SCHEMA_VERSION}.")

    prepared = {name: _read_and_validate(store, dataset_dir, reader, name, tables_dir) for name in to_convert}

    if dry_run:
        for name in to_convert:
            coords, tracks, _ = prepared[name]
            results.append(AnnotationConversion(name, "would-convert", len(coords), len(tracks)))
        return tuple(results)

    _set_schema_version(store)
    for name in to_convert:
        coords, tracks, provenance = prepared[name]
        publish_frame(store, name, "regions", coords, produced_by=_PRODUCED_BY, provenance=provenance)
        publish_frame(store, name, "tracks", tracks, produced_by=_PRODUCED_BY, provenance=provenance)
        _clear_legacy_attrs(store, name)
        results.append(AnnotationConversion(name, "converted", len(coords), len(tracks)))
        logger.info(f"[{name}] converted: {len(coords)} regions, {len(tracks)} tracks.")

    _remove_table_inventory_attr(store)
    return tuple(results)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert a dataset's legacy Parquet coords/specificity sidecars into "
        "regions/tracks Xarray annotations",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--store",
        # Not type=Path: pathlib mangles fsspec URLs ("gs://b/x" -> "gs:/b/x").
        required=True,
        help="The *.zarr store to convert (local path or fsspec URL)",
    )
    parser.add_argument("--species", nargs="+", help="Species to convert (default: all with seq+target)")
    parser.add_argument(
        "--tables-dir",
        help="Directory holding the legacy Parquet sidecars (default: <dataset_dir>/tables)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate every source table; write nothing")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the conversion and log one line per species."""
    args = parse_args(argv)
    results = convert_parquet_annotations(
        args.store, species=args.species, tables_dir=args.tables_dir, dry_run=args.dry_run
    )
    for result in results:
        logger.info("[%s] %-18s regions=%d tracks=%d", result.species, result.status, result.n_regions, result.n_tracks)
    if args.dry_run:
        logger.info("Dry run: nothing was written.")


if __name__ == "__main__":
    main()
