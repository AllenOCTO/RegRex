#!/usr/bin/env python3
"""Convert a dataset's legacy Parquet coords/specificity sidecars into Xarray annotations.

Before the ``sequences``/``tracks`` annotations (see :mod:`regrex.data.storage.annotations`) existed, a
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
* publishes both as the ``sequences``/``tracks`` annotations with
  ``provenance={"converted_from": {"path": ..., "sha256": ...}}``;
* sets the root schema version to 2 (this conversion is the one sanctioned upgrade path -- see
    :mod:`regrex.data.storage.dataset_store`) and removes the superseded ``regrex_table_inventory`` root
  attr and the now-duplicated ``celltype_names``/``n_celltypes``/``descriptions`` attrs.

The Parquet files, and the ``seq``/``target``/``id`` arrays, are never modified or deleted. A
species already carrying registered ``sequences``/``tracks`` annotations is verified (via
``check_entry``) and skipped, not silently re-converted; an invalid registration is a clear error,
not a silent skip. Re-running after a failure partway through succeeds: writing an annotation
generation and registering it is already retry-safe (see
:func:`regrex.data.storage.annotation_storage.publish`).

The first upgrade from an unset/schema-1 store converts every species with ``seq``+``target``
together. ``--species`` can select a subset only when resuming an already schema-2 store.

Usage:
    python scripts/convert_parquet_annotations.py --store /path/to/data.zarr --dry-run
    python scripts/convert_parquet_annotations.py --store /path/to/data.zarr
    python scripts/convert_parquet_annotations.py --store gs://bucket/ds/data.zarr --species human

This script will be removed once every dataset has been converted.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

import pandas as pd
import zarr

from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotation_storage import check_entry, check_store_alignment
from regrex.data.storage.annotations import (
    PROVENANCE_ATTR,
    SEQUENCES,
    SPLIT_NAMES,
    TRACKS,
    UNASSIGNED_SPLIT,
    InvalidAnnotationError,
    VariableInfo,
    check_metadata_serializable,
    from_frame,
    split_info,
)
from regrex.data.storage.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    read_inventory,
    read_schema_version,
    require_supported_layout,
)
from regrex.data.storage.sequence_integrity import check_sequence_integrity
from regrex.data.storage.validation import invalidate_validation
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import open_binary, path_exists, rjoin, rparent, rrelative

logger = setup_logger(__name__, show_stats=False, level="INFO")

ConversionStatus = Literal["converted", "would-convert", "already-converted"]

_PRODUCED_BY = "scripts/convert_parquet_annotations.py"
_TABLE_INVENTORY_ATTR = "regrex_table_inventory"
"""Root attr of the legacy (pre-annotation) table inventory; removed once conversion succeeds."""

KNOWN_SEQUENCE_DESCRIPTIONS: dict[str, str] = {
    "fold": "Source fold label of the window (e.g. fold3, valid); map it to a split scheme before training.",
    "left_pad": "Synthetic padding bases added on the left of the stored window (bp).",
    "right_pad": "Synthetic padding bases added on the right of the stored window (bp).",
    "tgt_n_left_invalid": "Number of target bins invalid on the left edge due to target-window padding.",
    "tgt_n_right_invalid": "Number of target bins invalid on the right edge due to target-window padding.",
    "specificity_score": "Specificity score converted from the legacy specificity Parquet sidecar.",
    "is_specific": (
        "True where specificity_score marks the sequence as cell-type specific "
        "(converted from the legacy specificity Parquet sidecar)."
    ),
}
"""Descriptions of legacy coords/specificity columns with a fixed, known meaning."""

KNOWN_TRACK_DESCRIPTIONS: dict[str, str] = {
    "description": "Track description carried over from the legacy 'descriptions' attr.",
}
"""Descriptions of legacy tracks columns with a fixed, known meaning."""


def _is_split_scheme(values: pd.Series) -> bool:
    """True when every non-missing value is a split name, whatever the string representation."""
    present = values.dropna()
    if not (pd.api.types.is_string_dtype(values) or pd.api.types.is_object_dtype(values)) or present.empty:
        return False
    return all(isinstance(v, str) for v in present) and set(present) <= {*SPLIT_NAMES, UNASSIGNED_SPLIT}


def _variable_infos(
    frame: pd.DataFrame, known: Mapping[str, str], skip: Sequence[str], *, source: str, label: str
) -> dict[str, str | VariableInfo]:
    """Per-column descriptions for a legacy table: known columns, ``split``/``fold*`` columns whose
    values are split names as role ``split``, and a generic, logged description for anything else."""
    infos: dict[str, str | VariableInfo] = {}
    unknown: list[str] = []
    for name in (str(c) for c in frame.columns):
        if name in skip:
            continue
        if (name == "split" or name.startswith("fold")) and _is_split_scheme(frame[name]):
            infos[name] = split_info(f"Split scheme converted from the legacy Parquet column {name!r}.")
        elif name in known:
            infos[name] = known[name]
        else:
            infos[name] = f"Converted from {source} column {name!r}."
            unknown.append(name)
    if unknown:
        logger.warning("%s: no known description for column(s) %s; using a generic description.", label, unknown)
    return infos


@dataclass(frozen=True)
class _PreparedSpecies:
    """One species' converted annotations, ready to validate (dry run) or publish.

    Attributes:
        coords: The ``sequences`` frame.
        tracks: The ``tracks`` frame.
        provenance: Shared provenance recorded on both annotations.
        sequence_description: Description of the ``sequences`` annotation.
        sequence_variables: Per-column descriptions/roles of ``coords``.
        track_description: Description of the ``tracks`` annotation.
        track_variables: Per-column descriptions/roles of ``tracks``.
    """

    coords: pd.DataFrame
    tracks: pd.DataFrame
    provenance: dict
    sequence_description: str
    sequence_variables: dict[str, str | VariableInfo]
    track_description: str
    track_variables: dict[str, str | VariableInfo]


@dataclass(frozen=True)
class AnnotationConversion:
    """Outcome for one species.

    Attributes:
        species: Species group.
        status: ``"converted"``, ``"would-convert"`` (dry run) or ``"already-converted"``.
        n_sequences: Rows in the ``sequences`` annotation.
        n_tracks: Rows in the ``tracks`` annotation.
    """

    species: str
    status: ConversionStatus
    n_sequences: int = 0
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
    """A JSON attr value as a list of str, or a clear error if it is not string-valued."""
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        _fail(InvalidAnnotationError, f"{label} is not a list, got {type(value).__name__}.")
    invalid = [type(item).__name__ for item in value if not isinstance(item, str)]
    if invalid:
        _fail(InvalidAnnotationError, f"{label} must contain only strings; found element type(s) {invalid}.")
    return list(value)


def _read_track_attrs(species_group: zarr.Group) -> tuple[list[str], list[str] | None]:
    """Track identifiers (+ optional descriptions) from the legacy ``celltype_names`` attrs."""
    target_arr = species_group["target"]
    label = f"[{species_group.basename}]"
    target_names_raw = target_arr.attrs.get("celltype_names")
    group_names_raw = species_group.attrs.get("celltype_names")
    if target_names_raw is None and group_names_raw is None:
        _fail(
            InvalidAnnotationError,
            f"[{species_group.basename}] no 'celltype_names' attr on 'target' or the species group; cannot build tracks.",
        )
    target_names = (
        _as_str_list(target_names_raw, label=f"{label} target celltype_names") if target_names_raw is not None else None
    )
    group_names = (
        _as_str_list(group_names_raw, label=f"{label} species-group celltype_names")
        if group_names_raw is not None
        else None
    )
    if target_names is not None and group_names is not None and target_names != group_names:
        _fail(
            InvalidAnnotationError,
            f"{label} conflicting ordered 'celltype_names' attrs on 'target' and the species group.",
        )
    names = target_names if target_names is not None else group_names
    assert names is not None
    descriptions = target_arr.attrs.get("descriptions")
    return names, (_as_str_list(descriptions, label=f"{label} descriptions") if descriptions is not None else None)


def _fill_missing_splits(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    """Mark sequences without a ``split`` value as :data:`UNASSIGNED_SPLIT`.

    Other columns with missing strings are rejected by annotation validation.
    """
    if "split" not in frame.columns:
        return frame
    n_missing = int(frame["split"].isna().sum())
    if not n_missing:
        return frame
    logger.warning("%s: %d sequence(s) have no split; marking them %r.", label, n_missing, UNASSIGNED_SPLIT)
    return frame.assign(split=frame["split"].fillna(UNASSIGNED_SPLIT))


def _read_and_validate(
    store: str, dataset_dir: str, reader: zarr.Group, species: str, tables_dir: str | Path | None
) -> _PreparedSpecies:
    """Read, merge and validate one species' legacy tables into ``(sequences, tracks, provenance)``.

    Uses the publication schema and store-alignment checks without writing.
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

    sequence_description = f"Sequences converted from the legacy coords Parquet {coords_path}."
    sequence_variables = _variable_infos(
        coords,
        KNOWN_SEQUENCE_DESCRIPTIONS,
        [*SEQUENCES.coordinates, SEQUENCES.id_name],
        source=coords_path,
        label=f"[{species}] sequences",
    )
    track_description = f"Tracks converted from the legacy 'celltype_names'/'descriptions' attrs of {species!r}."
    track_variables = _variable_infos(
        tracks,
        KNOWN_TRACK_DESCRIPTIONS,
        [TRACKS.id_name],
        source=coords_path,
        label=f"[{species}] tracks",
    )

    sequences_ds = from_frame(
        coords,
        SEQUENCES,
        label=f"[{species}] sequences",
        description=sequence_description,
        variables=sequence_variables,
        attrs={PROVENANCE_ATTR: provenance},
    )
    tracks_ds = from_frame(
        tracks,
        TRACKS,
        label=f"[{species}] tracks",
        description=track_description,
        variables=track_variables,
        attrs={PROVENANCE_ATTR: provenance},
    )
    check_metadata_serializable(sequences_ds, label=f"[{species}] sequences")
    check_metadata_serializable(tracks_ds, label=f"[{species}] tracks")
    check_store_alignment(sequences_ds, SEQUENCES, species_group, label=f"[{species}] sequences")
    check_store_alignment(tracks_ds, TRACKS, species_group, label=f"[{species}] tracks")
    check_sequence_integrity(sequences_ds, species_group, label=f"[{species}] sequences")
    return _PreparedSpecies(
        coords=coords,
        tracks=tracks,
        provenance=provenance,
        sequence_description=sequence_description,
        sequence_variables=sequence_variables,
        track_description=track_description,
        track_variables=track_variables,
    )


def _check_already_converted(root: zarr.Group, species: str) -> AnnotationConversion | None:
    """Verified skip for a species already carrying registered annotations, else ``None``.

    Raises:
        InvalidAnnotationError: Both annotations are registered but one fails verification.
            A species with only one registered axis (an interrupted conversion) is converted again.
    """
    inventory = read_inventory(root)
    sequences_entry = inventory.entry_for(species, "sequences")
    tracks_entry = inventory.entry_for(species, "tracks")
    if sequences_entry is None or tracks_entry is None:
        if sequences_entry is not None or tracks_entry is not None:
            logger.info("[%s] resuming a partially converted species.", species)
        return None
    for entry, axis in ((sequences_entry, "sequences"), (tracks_entry, "tracks")):
        status = check_entry(root, entry)
        if status.state != "ok":
            _fail(
                InvalidAnnotationError, f"[{species}] registered {axis} annotation is {status.state}: {status.detail}"
            )
    logger.info(f"[{species}] already converted (schema version {DATASET_SCHEMA_VERSION}); skipping.")
    return AnnotationConversion(species, "already-converted", sequences_entry.n_rows, tracks_entry.n_rows)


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
    invalidate_validation(root)
    # Root attrs write the whole snapshot; do not restore the old validation marker.
    root = zarr.open_group(store, mode="a")
    root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION
    logger.info(f"Set root schema version {version} -> {DATASET_SCHEMA_VERSION}.")


def _clear_legacy_attrs(store: str, species: str) -> None:
    """Remove the ``celltype_names``/``n_celltypes``/``descriptions`` attrs the tracks annotation now owns."""
    root = zarr.open_group(store, mode="a")
    species_group = root[species]
    target_arr = species_group["target"]  # type: ignore[index]
    group_keys = ("celltype_names", "n_celltypes")
    target_keys = (*group_keys, "descriptions")
    if any(key in species_group.attrs for key in group_keys) or any(key in target_arr.attrs for key in target_keys):
        invalidate_validation(root)
    for key in group_keys:
        species_group.attrs.pop(key, None)
    for key in target_keys:
        target_arr.attrs.pop(key, None)  # type: ignore[union-attr]


def _remove_table_inventory_attr(store: str) -> None:
    root = zarr.open_group(store, mode="a")
    if _TABLE_INVENTORY_ATTR in root.attrs:
        invalidate_validation(root)
        root = zarr.open_group(store, mode="a")
        root.attrs.pop(_TABLE_INVENTORY_ATTR, None)
        logger.info(f"Removed legacy {_TABLE_INVENTORY_ATTR!r} root attr.")


def convert_parquet_annotations(
    store_path: str | Path,
    species: Sequence[str] | None = None,
    *,
    tables_dir: str | Path | None = None,
    dry_run: bool = False,
) -> tuple[AnnotationConversion, ...]:
    """Convert one dataset's legacy Parquet sidecars to ``sequences``/``tracks`` annotations.

    Args:
        store_path: The ``*.zarr`` store (local path or fsspec URL).
        species: Species to convert; default all species groups with ``seq``+``target``. The first
            schema-2 upgrade must include every eligible species; a subset can resume a schema-2
            partial conversion.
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
    require_supported_layout(reader)
    version = read_schema_version(reader)
    if version not in (None, 1, DATASET_SCHEMA_VERSION):
        _fail(ValueError, f"unexpected schema version {version}; expected unset, 1, or {DATASET_SCHEMA_VERSION}.")
    names = _species_names(reader, species)
    if version in (None, 1):
        all_species = _species_names(reader, None)
        if set(names) != set(all_species) or len(names) != len(all_species):
            _fail(
                ValueError,
                "The initial schema-2 upgrade must convert every species with seq+target together; "
                f"selected {names}, available {all_species}. Rerun without --species (or select every species). "
                "The --species option may be used to resume an already-partially-converted schema-2 store.",
            )

    results: list[AnnotationConversion] = []
    to_convert: list[str] = []
    for name in names:
        status = _check_already_converted(reader, name) if version == DATASET_SCHEMA_VERSION else None
        if status is not None:
            results.append(status)
            continue
        to_convert.append(name)

    prepared = {name: _read_and_validate(store, dataset_dir, reader, name, tables_dir) for name in to_convert}

    if dry_run:
        for name in to_convert:
            p = prepared[name]
            results.append(AnnotationConversion(name, "would-convert", len(p.coords), len(p.tracks)))
        return tuple(results)

    if to_convert:
        _set_schema_version(store)
    for name in to_convert:
        p = prepared[name]
        publish_frame(
            store,
            name,
            "sequences",
            p.coords,
            description=p.sequence_description,
            variables=p.sequence_variables,
            produced_by=_PRODUCED_BY,
            provenance=p.provenance,
        )
        publish_frame(
            store,
            name,
            "tracks",
            p.tracks,
            description=p.track_description,
            variables=p.track_variables,
            produced_by=_PRODUCED_BY,
            provenance=p.provenance,
        )
        results.append(AnnotationConversion(name, "converted", len(p.coords), len(p.tracks)))
        logger.info(f"[{name}] converted: {len(p.coords)} sequences, {len(p.tracks)} tracks.")

    for name in names:
        _clear_legacy_attrs(store, name)
    _remove_table_inventory_attr(store)
    return tuple(results)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert a dataset's legacy Parquet coords/specificity sidecars into "
        "sequences/tracks Xarray annotations",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--store",
        # Not type=Path: pathlib mangles fsspec URLs ("gs://b/x" -> "gs:/b/x").
        required=True,
        help="The *.zarr store to convert (local path or fsspec URL)",
    )
    parser.add_argument(
        "--species",
        nargs="+",
        help="Species to convert (first schema-2 upgrade requires all; default: all with seq+target)",
    )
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
        logger.info(
            "[%s] %-18s sequences=%d tracks=%d", result.species, result.status, result.n_sequences, result.n_tracks
        )
    if args.dry_run:
        logger.info("Dry run: nothing was written.")


if __name__ == "__main__":
    main()
