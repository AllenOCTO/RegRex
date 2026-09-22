"""Single place that decides where a dataset's coords/specificity table comes from.

Native-only contract
---------------------
A dataset's coords table (and its specificity table, whenever the specificity filter is enabled)
must be a **registered native Zarr table**. :func:`resolve_table` requires exactly that: a
registered, native, present, unstale table. It never falls back to reading a Parquet sidecar
(registered or not), and it never accepts an explicit override pointing at one. That reading
path -- reading a Parquet sidecar at all -- is ingestion/migration tooling
(``scripts/migrate_dataset_tables.py``), not a runtime storage contract this package supports; a
dataset built or edited with the current tooling always has a registered native table, so
requiring one is not a hypothetical restriction.

A missing registration, a Parquet-only registration, or a stale/incomplete native table all raise
with the same actionable message: run the migration script (or the builder, for a genuinely
missing table). Inspection (``open_dataset()``/``describe()``) is unaffected -- it is read-only
and still reports whether a dataset is native, has an unmigrated Parquet sidecar, or has neither,
so a user can tell *why* loading it fails.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import zarr

from regrex.data.native_tables import (
    ID_COLUMN,
    check_id_alignment,
    native_table_digest,
    open_native_table,
    read_native_table,
    write_native_table,
)
from regrex.data.table_inventory import (
    EMPTY_INVENTORY,
    MigrationSource,
    TableEntry,
    TableInventory,
    TableKind,
    read_inventory,
    register_native_table,
    require_registered_present,
    table_filename,
    verify_entry,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists, rjoin, rparent

logger = setup_logger(__name__)


def resolve_tables_dir(store_path: str | Path, override: str | Path | None = None) -> str:
    """Directory of legacy Parquet sidecars: the override, else ``tables/`` next to the store.

    Used only by inspection (:mod:`regrex.data.dataset`) and the migration script -- normal reads
    never fall back to this path (see the module docstring).
    """
    if override is not None:
        return str(override)
    return rjoin(rparent(store_path), "tables")


def resolve_table_path(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    tables_dir: str | Path | None = None,
) -> str:
    """Canonical path of one legacy Parquet sidecar (``dataset_dir/tables/<species>_<kind>.parquet``)."""
    return rjoin(resolve_tables_dir(store_path, tables_dir), table_filename(species, kind))


def open_root_if_present(store_path: str | Path) -> zarr.Group | None:
    """Open the store read-only, or return ``None`` when no Zarr group exists at that path."""
    try:
        return zarr.open_group(str(store_path), mode="r")
    except zarr.errors.GroupNotFoundError:
        return None


def _migration_hint(store_path: str, species: str, kind: TableKind) -> str:
    return (
        f"run `python scripts/migrate_dataset_tables.py --dataset {store_path}` "
        f"(or rebuild the dataset) to publish a native {kind} table for {species!r}"
    )


@dataclass(frozen=True)
class TableRef:
    """A resolved, registered, native table: where it lives and how to read it.

    Attributes:
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        store_path: The ``*.zarr`` store the dataset was opened from.
        location: Store-relative node path of the native group.
        entry: The registration this table is.
        verified: True when presence and digest were checked against ``entry`` for this open.
    """

    species: str
    kind: TableKind
    store_path: str
    location: str
    entry: TableEntry
    verified: bool
    _root: zarr.Group | None = field(default=None, compare=False, repr=False)

    @property
    def dataset_dir(self) -> str:
        """Directory holding the store."""
        return rparent(self.store_path)

    def _native_group(self) -> zarr.Group:
        root = self._root or zarr.open_group(self.store_path, mode="r")
        table = open_native_table(root[self.species], self.kind)  # type: ignore[arg-type]
        if table is None:
            msg = f"[{self.species}] native {self.kind} table disappeared from {self.store_path}."
            logger.error(msg)
            raise FileNotFoundError(msg)
        return table

    def read(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Load the table (or some columns) with a default RangeIndex."""
        return read_native_table(self._native_group(), columns)

    def check_ids(self, zarr_ids: Any) -> None:
        """Full, chunked check that the table's ``id`` column equals ``<species>/id``."""
        check_id_alignment(
            self._native_group()[ID_COLUMN], zarr_ids, label=f"[{self.species}] {self.kind} table vs {self.species}/id"
        )

    def identity(self) -> dict[str, object]:
        """Content identity of the table this reference reads, free of filesystem paths.

        A verified table reuses its registered digest; an unverified one (``verify_tables=False``)
        is digested from what is on disk now and marked ``verified: False``, so an evaluation
        cache is never reused when content changed without a corresponding registration.
        """
        if self.verified:
            return self.entry.identity()
        digest = native_table_digest(self._native_group())
        return {
            "kind": self.kind,
            "n_rows": digest.n_rows,
            "sha256": digest.sha256,
            "external": False,
            "storage": "zarr",
            "verified": False,
            "registered": True,
        }


def resolve_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    *,
    root: zarr.Group | None = None,
    inventory: TableInventory | None = None,
    verify: bool = True,
) -> TableRef:
    """Resolve one table: it must be a registered, native, present, unstale table.

    Args:
        store_path: The ``*.zarr`` store (or the path where it would be).
        species: Species group.
        kind: ``"coords"`` or ``"specificity"``.
        root: Already-open store root, to avoid reopening it.
        inventory: Already-read inventory; read from the store when omitted.
        verify: Check the registered digest. Presence is always checked.

    Raises:
        FileNotFoundError: No native table is registered for ``(species, kind)`` -- whether
            nothing is registered, an unregistered native or Parquet table exists on disk, or the
            registration is a Parquet sidecar.
        ValueError: The registered table does not match its digest.
    """
    store = str(store_path)
    dataset_dir = rparent(store)
    if root is None:
        root = open_root_if_present(store)
    if inventory is None:
        inventory = read_inventory(root) if root is not None else EMPTY_INVENTORY
    entry = inventory.entry_for(species, kind)

    if entry is not None and entry.is_native:
        require_registered_present(entry, dataset_dir, store)
        if verify:
            verify_entry(entry, dataset_dir, store)
        return TableRef(species, kind, store, entry.resolve(dataset_dir, store), entry, verify, root)

    if entry is not None:
        msg = (
            f"[{species}] the {kind} table is registered as a Parquet sidecar, not a native Zarr "
            f"table; {_migration_hint(store, species, kind)}."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    orphan = ""
    species_group = root[species] if root is not None and species in root else None
    if isinstance(species_group, zarr.Group) and open_native_table(species_group, kind) is not None:
        orphan = " (a native table exists on disk but is not registered -- an interrupted write?)"
    elif path_exists(resolve_table_path(store, species, kind)):
        orphan = " (an unmigrated Parquet sidecar exists on disk)"
    msg = f"[{species}] no {kind} table is registered{orphan}; {_migration_hint(store, species, kind)}."
    logger.error(msg)
    raise FileNotFoundError(msg)


def load_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    *,
    columns: Sequence[str] | None = None,
    verify: bool = True,
) -> pd.DataFrame:
    """Resolve and read a table in one call, for consumers that hold no open dataset.

    Raises:
        FileNotFoundError: No native table is registered for ``(species, kind)``.
    """
    return resolve_table(store_path, species, kind, verify=verify).read(columns)


def publish_native_table(
    store_path: str | Path,
    species_group: zarr.Group,
    kind: TableKind,
    frame: pd.DataFrame,
    *,
    produced_by: str,
    provenance: dict[str, Any] | None = None,
    migrated_from: MigrationSource | None = None,
) -> TableEntry:
    """Write ``frame`` as ``<species>/tables/<kind>`` and register it, in that order.

    The table is aligned against the store's own ``<species>/id`` array in full, read back and
    verified, and only then registered. Registration is what publishes it: if anything fails
    before that, readers keep seeing the previous registration (or none). Overwriting an existing
    table is staged and verified before it replaces the readable one (see
    :func:`regrex.data.native_tables.write_native_table`); concurrent writers of the inventory are
    unsupported.

    Args:
        store_path: The ``*.zarr`` store.
        species_group: Open, writable species group holding ``seq``/``target``/``id``.
        kind: ``"coords"`` or ``"specificity"``.
        frame: Table to store (see :func:`regrex.data.native_tables.write_native_table`).
        produced_by: Component recorded as provenance.
        provenance: Small JSON descriptor stored beside the table.
        migrated_from: Parquet source this table was migrated from, recorded for lineage.

    Returns:
        The registered entry.
    """
    species = str(species_group.basename)
    if ID_COLUMN not in species_group:
        msg = f"[{species}] cannot store a native {kind} table: the species has no 'id' array to align rows with."
        logger.error(msg)
        raise ValueError(msg)
    digest = write_native_table(
        species_group, kind, frame, expected_ids=species_group[ID_COLUMN], provenance=provenance
    )
    return register_native_table(store_path, species, kind, digest, produced_by, migrated_from=migrated_from)


def write_coords_table(
    store_path: str | Path,
    species_group: zarr.Group,
    frame: pd.DataFrame,
    *,
    produced_by: str,
) -> str:
    """Write a species' native coords table and return its resolved location.

    Thin wrapper kept so every builder writes coords through one call, matching how they publish
    every other native table.
    """
    entry = publish_native_table(store_path, species_group, "coords", frame, produced_by=produced_by)
    return entry.resolve(rparent(store_path), store_path)


def rewrite_table(
    ref: TableRef,
    frame: pd.DataFrame,
    *,
    produced_by: str,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Write an edited table back to the native group ``ref`` read it from, and re-register it."""
    root = zarr.open_group(ref.store_path, mode="a")
    publish_native_table(
        ref.store_path,
        root[ref.species],  # type: ignore[arg-type]
        ref.kind,
        frame,
        produced_by=produced_by,
        provenance=provenance,
    )


def update_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    transform: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    produced_by: str,
    provenance: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read a table, apply ``transform``, and write the result back where it came from.

    Returns:
        The updated table.
    """
    ref = resolve_table(store_path, species, kind)
    updated = transform(ref.read())
    rewrite_table(ref, updated, produced_by=produced_by, provenance=provenance)
    return updated
