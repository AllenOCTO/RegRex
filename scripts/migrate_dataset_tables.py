#!/usr/bin/env python3
"""Add native Zarr tables to a dataset that still keeps its coords/specificity as Parquet sidecars.

The migration is explicit and non-destructive: it writes ``<species>/tables/<kind>`` inside the
store and registers it in the dataset table inventory. Parquet files, sequence/target arrays and
the dataset schema version are left untouched, and tables that are already native are skipped, so
an interrupted run can be repeated. After migration readers use the native table; eval caches are
re-keyed once because the native digest differs from the Parquet byte digest.

Parquet is read here, and only here: the rest of the package requires a dataset's coords (and,
when the specificity filter is enabled, specificity) table to already be a registered native
table -- see :mod:`regrex.data.table_access`. This is the tool that gets a dataset there.

Usage:
    python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir --dry-run
    python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir
    python scripts/migrate_dataset_tables.py --dataset gs://bucket/ds/data.zarr --species human
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq
import zarr

from regrex.data.dataset import resolve_store_path
from regrex.data.native_tables import (
    ID_COLUMN,
    open_native_table,
    read_native_table,
    validate_frame,
    write_native_table,
)
from regrex.data.table_inventory import (
    TABLE_KINDS,
    MigrationSource,
    TableEntry,
    TableKind,
    read_inventory,
    register_native_table,
    verify_entry,
    write_inventory,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, open_binary, path_exists, rjoin, rparent, rrelative

logger = setup_logger(__name__, show_stats=False, level="INFO")

MigrationStatus = Literal["migrated", "would-migrate", "already-native", "no-source"]

_PRODUCED_BY = "scripts/migrate_dataset_tables.py"
_PROVENANCE_KEY_PREFIX = b"regrex_"


@dataclass(frozen=True)
class TableMigration:
    """Outcome for one species/kind.

    Attributes:
        species: Species group.
        kind: ``"coords"`` or ``"specificity"``.
        status: ``"migrated"``, ``"would-migrate"`` (dry run), ``"already-native"`` or ``"no-source"``.
        source: Parquet file the table was (or would be) read from, when there is one.
        n_rows: Rows migrated (0 when nothing was read).
    """

    species: str
    kind: str
    status: MigrationStatus
    source: str | None = None
    n_rows: int = 0


def _table_digest(path: str | Path) -> tuple[str, int]:
    """Digest and row count of a legacy Parquet sidecar."""
    with open_binary(path) as handle:
        raw = handle.read()
    return hashlib.sha256(raw).hexdigest(), int(pq.read_metadata(io.BytesIO(raw)).num_rows)


def _resolve_table_path(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    tables_dir: str | Path | None = None,
) -> str:
    directory = str(tables_dir) if tables_dir is not None else rjoin(rparent(store_path), "tables")
    return rjoin(directory, f"{species}_{kind}.parquet")


def _verify_legacy_entry(entry: TableEntry, dataset_dir: str) -> str:
    """Verify a registered legacy entry before migration reads it."""
    if entry.is_native:
        raise ValueError(f"[{entry.species}] expected a legacy {entry.kind} entry, got native {entry.path!r}.")
    source = entry.resolve(dataset_dir)
    if not path_exists(source):
        raise FileNotFoundError(f"[{entry.species}] registered legacy table not found at {source}.")
    sha256, n_rows = _table_digest(source)
    if sha256 != entry.sha256 or n_rows != entry.n_rows:
        raise ValueError(
            f"[{entry.species}] registered legacy {entry.kind} table content changed since registration: {source}."
        )
    return source


def _register_legacy_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    table_path: str | Path,
    produced_by: str,
) -> TableEntry:
    """Migration-test helper for constructing a legacy inventory; not a runtime package API."""
    import regrex

    if not path_exists(table_path):
        raise FileNotFoundError(table_path)
    dataset_dir = rparent(store_path)
    relative = rrelative(dataset_dir, table_path)
    external_path = str(table_path) if is_remote(table_path) else str(Path(table_path).resolve())
    sha256, n_rows = _table_digest(table_path)
    entry = TableEntry(
        species=species,
        kind=kind,
        path=relative if relative is not None else external_path,
        external=relative is None,
        n_rows=n_rows,
        sha256=sha256,
        produced_by=produced_by,
        regrex_version=regrex.__version__,
        storage="parquet",
    )
    root = zarr.open_group(str(store_path), mode="a")
    write_inventory(root, read_inventory(root).with_entry(entry))
    return entry


def _parquet_provenance(source: str) -> dict[str, object]:
    """``regrex_*`` key-value metadata of a sidecar (e.g. the specificity provenance)."""
    # open_binary, not a bare path: pyarrow alone resolves only its own filesystems, not every fsspec URL.
    with open_binary(source) as handle:
        metadata = pq.read_schema(handle).metadata or {}
    return {
        key.decode(): json.loads(value) for key, value in metadata.items() if key.startswith(_PROVENANCE_KEY_PREFIX)
    }


def _species_names(root: zarr.Group, requested: Sequence[str] | None) -> list[str]:
    available = [name for name in sorted(root.group_keys()) if "seq" in root[name] and "target" in root[name]]  # type: ignore[operator]
    if requested is None:
        return available
    unknown = [name for name in requested if name not in available]
    if unknown:
        msg = f"Species {unknown} not found in the store; species with seq+target: {available}."
        logger.error(msg)
        raise ValueError(msg)
    return list(requested)


def _legacy_source(
    store_path: str,
    dataset_dir: str,
    species: str,
    kind: TableKind,
    entry: TableEntry | None,
    tables_dir: str | Path | None,
) -> tuple[str | None, MigrationSource | None]:
    """The parquet file to migrate from (verified if registered) and its lineage record."""
    if entry is not None:
        source = _verify_legacy_entry(entry, dataset_dir)
        return source, MigrationSource(path=entry.path, sha256=entry.sha256)
    source = _resolve_table_path(store_path, species, kind, tables_dir)
    if not path_exists(source):
        return None, None
    relative = rrelative(dataset_dir, source)
    return source, MigrationSource(path=relative if relative is not None else source, sha256=_table_digest(source)[0])


def _require_identical(species_group: zarr.Group, species: str, kind: TableKind, source: pd.DataFrame) -> None:
    """The written native table must decode to exactly the source table, before it is registered."""
    table = open_native_table(species_group, kind)
    if table is None:
        msg = f"[{species}] native {kind} table is missing right after it was written."
        logger.error(msg)
        raise ValueError(msg)
    try:
        pd.testing.assert_frame_equal(read_native_table(table), source, check_dtype=False)
    except AssertionError as exc:
        msg = (
            f"[{species}] native {kind} table does not decode to the parquet source ({exc}). "
            "It was NOT registered, so readers ignore it; the parquet sidecar remains authoritative."
        )
        logger.error(msg)
        raise ValueError(msg) from exc


def migrate_tables_to_native(
    store_path: str | Path,
    species: Sequence[str] | None = None,
    kinds: Sequence[TableKind] = TABLE_KINDS,
    *,
    tables_dir: str | Path | None = None,
    dry_run: bool = False,
) -> tuple[TableMigration, ...]:
    """Add native Zarr tables for the legacy sidecars of a dataset, leaving the originals untouched.

    Args:
        store_path: The ``*.zarr`` store, or a dataset directory containing exactly one.
        species: Species to migrate; default all species groups.
        kinds: Table kinds to migrate.
        tables_dir: Directory of unregistered legacy sidecars, if not ``<dataset_dir>/tables``.
            Registered sidecars are read from where the inventory says they live.
        dry_run: Read and fully validate every source table, but write and register nothing.

    Returns:
        One :class:`TableMigration` per species/kind.

    Raises:
        FileNotFoundError: A registered sidecar or an already-registered native table is missing.
        ValueError: A registered table (sidecar or native) is stale, or a table is misaligned
            with ``<species>/id``, has duplicate ids, or cannot be read back exactly.
        TypeError: A column has a dtype native tables do not support (nothing is coerced).
    """
    store = resolve_store_path(store_path)
    dataset_dir = rparent(store)
    reader = zarr.open_group(store, mode="r")
    inventory = read_inventory(reader)
    results: list[TableMigration] = []

    for name in _species_names(reader, species):
        for kind in kinds:
            entry = inventory.entry_for(name, kind)
            if entry is not None and entry.is_native:
                # Reporting "already-native" is itself a claim the table is usable: verify it
                # (presence + digest) rather than trusting the inventory's storage flag alone, so
                # a missing/incomplete/stale native group fails with repair guidance instead of
                # migration silently agreeing nothing needs to be done.
                verify_entry(entry, dataset_dir, store)
                results.append(TableMigration(name, kind, "already-native"))
                continue
            source, lineage = _legacy_source(store, dataset_dir, name, kind, entry, tables_dir)
            if source is None or lineage is None:
                results.append(TableMigration(name, kind, "no-source"))
                continue

            frame = pd.read_parquet(source)
            species_group = zarr.open_group(store, mode="r" if dry_run else "a")[name]
            if ID_COLUMN not in species_group:  # type: ignore[operator]
                msg = f"[{name}] cannot migrate the {kind} table: the species has no 'id' array to align rows with."
                logger.error(msg)
                raise ValueError(msg)
            if dry_run:
                validate_frame(frame, kind, species_group[ID_COLUMN])  # type: ignore[index]
                results.append(TableMigration(name, kind, "would-migrate", source, len(frame)))
                continue

            provenance: dict[str, object] = {"migrated_from": {"path": lineage.path, "sha256": lineage.sha256}}
            legacy = _parquet_provenance(source)
            if legacy:
                provenance["source_parquet_metadata"] = legacy
            digest = write_native_table(
                species_group,  # type: ignore[arg-type]
                kind,
                frame,
                expected_ids=species_group[ID_COLUMN],  # type: ignore[index]
                provenance=provenance,
            )
            # Publish only if the stored table decodes to exactly the source table.
            _require_identical(species_group, name, kind, frame)  # type: ignore[arg-type]
            register_native_table(store, name, kind, digest, _PRODUCED_BY, migrated_from=lineage)
            results.append(TableMigration(name, kind, "migrated", source, len(frame)))
            logger.info(
                "[%s] migrated %s table %s -> native (%d rows); source left untouched.", name, kind, source, len(frame)
            )

    return tuple(results)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Migrate legacy Parquet sidecars of a RegRex dataset to native Zarr tables",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="The *.zarr store, or a dataset directory containing exactly one (local path or fsspec URL)",
    )
    parser.add_argument("--species", nargs="+", help="Species to migrate (default: all)")
    parser.add_argument("--kinds", nargs="+", choices=TABLE_KINDS, default=list(TABLE_KINDS), help="Tables to migrate")
    parser.add_argument(
        "--tables-dir",
        help="Directory of unregistered legacy sidecars (default: <dataset_dir>/tables). "
        "Registered sidecars are read from where the inventory says they live.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate every source table; write nothing")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the migration and log one line per species/table."""
    args = parse_args(argv)
    results = migrate_tables_to_native(
        args.dataset, species=args.species, kinds=args.kinds, tables_dir=args.tables_dir, dry_run=args.dry_run
    )
    for result in results:
        logger.info(
            "[%s] %-11s %-14s rows=%d  source=%s",
            result.species,
            result.kind,
            result.status,
            result.n_rows,
            result.source,
        )
    if args.dry_run:
        logger.info("Dry run: nothing was written.")


if __name__ == "__main__":
    main()
