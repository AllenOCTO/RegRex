"""Resolution and publication of registered native dataset tables.

Runtime consumers accept only a registered, present native Zarr table. They never inspect or
fall back to Parquet sidecars. Legacy discovery and reading live exclusively in
``scripts/migrate_dataset_tables.py``. Missing, legacy, or stale registrations fail with actionable
migration/rebuild guidance.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import zarr

from regrex.data.native_tables import (
    ID_COLUMN,
    check_id_alignment,
    native_table_digest,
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
    verify_entry,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import rparent

logger = setup_logger(__name__)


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
        try:
            table = root[self.entry.path]
        except KeyError as exc:
            msg = f"[{self.species}] native {self.kind} table disappeared from {self.location}."
            logger.error(msg)
            raise FileNotFoundError(msg) from exc
        if not isinstance(table, zarr.Group):
            msg = f"[{self.species}] registered native {self.kind} path {self.location} is not a table group."
            logger.error(msg)
            raise ValueError(msg)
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
        FileNotFoundError: No present native table is registered for ``(species, kind)``.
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

    msg = f"[{species}] no registered native {kind} table exists; {_migration_hint(store, species, kind)}."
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
    """Write, verify, and publish a native table without replacing readable content in place.

    A first publication uses ``<species>/tables/<kind>``. A rewrite is stored as an immutable,
    uniquely named generation. The inventory entry is the commit pointer and is changed only after
    the new generation passes full read-back verification. Thus any write or registration failure
    leaves the previous registered table readable. Concurrent inventory writers are unsupported.
    """
    species = str(species_group.basename)
    if ID_COLUMN not in species_group:
        msg = f"[{species}] cannot store a native {kind} table: the species has no 'id' array to align rows with."
        logger.error(msg)
        raise ValueError(msg)
    tables = species_group.require_group("tables")
    storage_name = kind if kind not in tables else f"{kind}__generation_{uuid4().hex}"
    digest = write_native_table(
        species_group,
        kind,
        frame,
        expected_ids=species_group[ID_COLUMN],
        provenance=provenance,
        storage_name=storage_name,
    )
    native_path = f"{species}/tables/{storage_name}"
    return register_native_table(
        store_path,
        species,
        kind,
        digest,
        produced_by,
        migrated_from=migrated_from,
        native_path=native_path,
    )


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
