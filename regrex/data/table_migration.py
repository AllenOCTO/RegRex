"""Explicit, non-destructive migration of legacy Parquet sidecars to native Zarr tables.

:func:`migrate_tables_to_native` converts a dataset's ``coords``/``specificity`` sidecars into
native tables inside the store. It is an operation the user asks for, never something that
happens on open, and it only ever *adds*:

* the Parquet files are left exactly as they are (rollback = ``register_table`` on the
  original file, or simply deleting the native registration);
* the sequence/target arrays and the dataset schema version are never touched;
* nothing is published until the native table was written, read back, matched against the
  source table exactly, and registered -- registration is the commit;
* tables that are already native are skipped, so a partial run can simply be repeated.

The native table's digest is a *logical* one and differs from the Parquet byte digest, so a
migrated dataset gets new cache identities once (``storage: "zarr"``); selected rows, masks and
targets are identical. The registration records the source path and byte digest as lineage.
"""

from __future__ import annotations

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
from regrex.data.table_access import resolve_table_path
from regrex.data.table_inventory import (
    TABLE_KINDS,
    MigrationSource,
    TableKind,
    read_inventory,
    register_native_table,
    table_digest,
    verify_entry,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import open_binary, path_exists, rparent, rrelative

logger = setup_logger(__name__)

MigrationStatus = Literal["migrated", "would-migrate", "already-native", "no-source"]

_PRODUCED_BY = "regrex.data.table_migration"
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
    store_path: str, dataset_dir: str, species: str, kind: TableKind, entry, tables_dir: str | Path | None
) -> tuple[str | None, MigrationSource | None]:
    """The parquet file to migrate from (verified if registered) and its lineage record."""
    if entry is not None:
        source = verify_entry(entry, dataset_dir, store_path)
        return source, MigrationSource(path=entry.path, sha256=entry.sha256)
    source = resolve_table_path(store_path, species, kind, tables_dir)
    if not path_exists(source):
        return None, None
    relative = rrelative(dataset_dir, source)
    return source, MigrationSource(path=relative if relative is not None else source, sha256=table_digest(source)[0])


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
