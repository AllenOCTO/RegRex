"""Single place that decides where a dataset's coords/specificity table comes from.

Readers, builders and scripts resolve a table through :func:`resolve_table`, which applies one
precedence rule and returns a :class:`TableRef` that can be read, identified for caches, and
rewritten.

Precedence (first match wins)
-----------------------------
1. **Explicit override** (``path_override`` / ``tables_dir_override``): a Parquet table at that
   location, used as given. Unless it *is* the registered Parquet table, it is not verified and
   is recorded as ``verified: False`` in the cache identity.
2. **Registered entry**: the native Zarr table or the registered Parquet sidecar. It must be
   present (always) and match its digest (unless verification is switched off). A missing or stale
   registered table raises; it never falls back to another location or encoding.
3. **Unregistered native group**: ignored with a warning -- registration is the commit point, so
   it is an interrupted write.
4. **Sidecar Parquet table** at ``<dataset_dir>/tables/<species>_<kind>.parquet``, for a dataset
   built without native tables. It may be absent; each caller then applies its own default
   (all-valid masks for coords, an error for splits and specificity).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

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
    refresh_registration,
    register_native_table,
    register_table,
    require_registered_present,
    table_digest,
    table_filename,
    verify_entry,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, path_exists, rjoin, rparent, rrelative, rsame

logger = setup_logger(__name__)

TableSource = Literal["native", "registered-parquet", "unregistered-parquet", "override-parquet"]


def resolve_tables_dir(store_path: str | Path, override: str | Path | None = None) -> str:
    """Directory of legacy Parquet sidecars: the override, else ``tables/`` next to the store."""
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
    """Open the store read-only, or return ``None`` when no Zarr group exists at that path.

    Legacy callers may hold a ``zarr_root`` that is absent or only a placeholder next to its
    sidecars; nothing can be registered there, so the legacy path resolution applies. A store that
    exists but cannot be read (corrupt metadata, permissions) still raises.
    """
    try:
        return zarr.open_group(str(store_path), mode="r")
    except zarr.errors.GroupNotFoundError:
        return None


@dataclass(frozen=True)
class TableRef:
    """A resolved table: where it lives, whether it was verified, and how to read it.

    Attributes:
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        store_path: The ``*.zarr`` store the dataset was opened from.
        source: How the table was resolved (see the module docstring).
        location: Path/URL of the Parquet file, or of the native group inside the store.
        entry: The registration this table *is* (``None`` for overrides and legacy tables).
        verified: True when presence and digest were checked against ``entry`` for this open.
    """

    species: str
    kind: TableKind
    store_path: str
    source: TableSource
    location: str
    entry: TableEntry | None
    verified: bool
    _root: zarr.Group | None = field(default=None, compare=False, repr=False)

    @property
    def is_native(self) -> bool:
        """True when the table is a native Zarr table."""
        return self.source == "native"

    @property
    def dataset_dir(self) -> str:
        """Directory holding the store."""
        return rparent(self.store_path)

    @property
    def exists(self) -> bool:
        """Whether the table is present. Registered tables are always present once resolved."""
        return True if self.is_native else path_exists(self.location)

    def _native_group(self) -> zarr.Group:
        root = self._root or zarr.open_group(self.store_path, mode="r")
        table = open_native_table(root[self.species], self.kind)  # type: ignore[arg-type]
        if table is None:
            msg = f"[{self.species}] native {self.kind} table disappeared from {self.store_path}."
            logger.error(msg)
            raise FileNotFoundError(msg)
        return table

    def read(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Load the table (or some columns) with a default RangeIndex.

        Raises:
            FileNotFoundError: The table does not exist.
        """
        if not self.exists:
            msg = f"[{self.species}] {self.kind} table not found at {self.location}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        if self.is_native:
            return read_native_table(self._native_group(), columns)
        return pd.read_parquet(self.location, columns=None if columns is None else list(columns))

    def check_ids(self, zarr_ids: Any) -> None:
        """Full, chunked check that a native table's ``id`` column equals ``<species>/id``.

        A Parquet table is sample-verified by its own caller instead; this is a no-op for it.
        """
        if self.is_native:
            check_id_alignment(
                self._native_group()[ID_COLUMN],
                zarr_ids,
                label=f"[{self.species}] {self.kind} table vs {self.species}/id",
            )

    def identity(self) -> dict[str, object]:
        """Content identity of the table this reference reads, free of filesystem paths.

        A verified registered table reuses its registered digest. Any other table (override,
        unregistered, or verification skipped) is digested from what is on disk now and marked
        ``verified: False``; one that vanished is identified as absent.
        """
        if self.verified and self.entry is not None:
            return self.entry.identity()
        external = self.entry.external if self.entry is not None else rrelative(self.dataset_dir, self.location) is None
        if not self.exists:
            return {"kind": self.kind, "present": False, "external": external}
        if self.is_native:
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
        sha256, n_rows = table_digest(self.location)
        return {
            "kind": self.kind,
            "n_rows": n_rows,
            "sha256": sha256,
            "external": external,
            "verified": False,
            "registered": self.entry is not None,
        }


def resolve_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    *,
    root: zarr.Group | None = None,
    inventory: TableInventory | None = None,
    path_override: str | Path | None = None,
    tables_dir_override: str | Path | None = None,
    verify: bool = True,
) -> TableRef:
    """Resolve one table by the precedence rule in the module docstring.

    Args:
        store_path: The ``*.zarr`` store (or the path where it would be).
        species: Species group.
        kind: ``"coords"`` or ``"specificity"``.
        root: Already-open store root, to avoid reopening it.
        inventory: Already-read inventory; read from the store when omitted.
        path_override: Explicit Parquet file (external-table workflow).
        tables_dir_override: Explicit directory of Parquet sidecars.
        verify: Check a registered table's digest. Presence of a registered table is always checked.

    Raises:
        FileNotFoundError: A registered table is missing.
        ValueError: A registered table does not match its digest, or the inventory is unreadable.
    """
    store = str(store_path)
    dataset_dir = rparent(store)
    if root is None:
        root = open_root_if_present(store)
    if inventory is None:
        inventory = read_inventory(root) if root is not None else EMPTY_INVENTORY
    entry = inventory.entry_for(species, kind)
    has_override = path_override is not None or tables_dir_override is not None

    def registered(found: TableEntry, location: str) -> TableRef:
        require_registered_present(found, dataset_dir, store)
        if verify:
            verify_entry(found, dataset_dir, store)
        source: TableSource = "native" if found.is_native else "registered-parquet"
        return TableRef(species, kind, store, source, location, found, verify, root)

    if has_override:
        location = (
            str(path_override)
            if path_override is not None
            else resolve_table_path(store, species, kind, tables_dir_override)
        )
        if entry is not None and not entry.is_native and rsame(entry.resolve(dataset_dir), location):
            return registered(entry, location)
        if entry is None and not inventory.is_empty:
            logger.warning(
                "[%s] %s table %s is not registered in this dataset's table inventory; "
                "reading it on the legacy path without integrity checks.",
                species,
                kind,
                location,
            )
        elif entry is not None:
            logger.warning(
                "[%s] using %s table %s, which is not the registered %s; "
                "skipping inventory verification for this override.",
                species,
                kind,
                location,
                entry.resolve(dataset_dir, store),
            )
        return TableRef(species, kind, store, "override-parquet", location, None, False, root)

    if entry is not None:
        return registered(entry, entry.resolve(dataset_dir, store))

    if root is not None and species in root:
        species_group = root[species]
        if isinstance(species_group, zarr.Group) and open_native_table(species_group, kind) is not None:
            logger.warning(
                "[%s] found a native %s table at %s/tables/%s that is not registered in the table "
                "inventory (an interrupted write?); ignoring it. Re-run the writer or the migration to publish it.",
                species,
                kind,
                species,
                kind,
            )
    location = resolve_table_path(store, species, kind)
    if not inventory.is_empty:
        logger.warning(
            "[%s] %s table %s is not registered in this dataset's table inventory; "
            "reading it on the legacy path without integrity checks.",
            species,
            kind,
            location,
        )
    return TableRef(species, kind, store, "unregistered-parquet", location, None, False, root)


def load_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    *,
    columns: Sequence[str] | None = None,
    path_override: str | Path | None = None,
    tables_dir_override: str | Path | None = None,
    verify: bool = True,
) -> pd.DataFrame:
    """Resolve and read a table in one call, for consumers that hold no open dataset.

    Raises:
        FileNotFoundError: The table (registered or legacy) does not exist.
    """
    ref = resolve_table(
        store_path,
        species,
        kind,
        path_override=path_override,
        tables_dir_override=tables_dir_override,
        verify=verify,
    )
    return ref.read(columns)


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
    before that, readers keep seeing the previous registration (or none). Overwriting a
    registered table is *not* atomic -- readers running meanwhile see it as stale and raise --
    and concurrent writers of the inventory are unsupported.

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
    tables_dir: str | Path | None,
    produced_by: str,
) -> str:
    """Write a species' coords table and return its resolved location.

    Builders share this so the choice between native and legacy Parquet output, and the
    resulting location, is made in exactly one place.

    Args:
        store_path: The ``*.zarr`` store.
        species_group: Open, writable species group holding ``seq``/``target``/``id``.
        frame: Coords table to store.
        tables_dir: ``None`` (the default for new builds) stores the table natively inside the
            store; an explicit directory writes and registers a
            ``<tables_dir>/<species>_coords.parquet`` sidecar there instead (the external-table
            workflow).
        produced_by: Component recorded as provenance.

    Returns:
        The resolved location: the native table's node path for ``tables_dir=None``, else the
        written Parquet file's path.
    """
    if tables_dir is None:
        entry = publish_native_table(store_path, species_group, "coords", frame, produced_by=produced_by)
        return entry.resolve(rparent(store_path), store_path)
    species = str(species_group.basename)
    if not is_remote(tables_dir):
        Path(tables_dir).mkdir(parents=True, exist_ok=True)
    coords_path = resolve_table_path(store_path, species, "coords", tables_dir)
    frame.to_parquet(coords_path, index=False)
    register_table(
        store_path=store_path, species=species, kind="coords", table_path=coords_path, produced_by=produced_by
    )
    return coords_path


def rewrite_table(
    ref: TableRef,
    frame: pd.DataFrame,
    *,
    produced_by: str,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Write an edited table back to where ``ref`` read it from.

    A native table is rewritten in place and re-registered. A Parquet table is rewritten in
    place and, if it was registered, its registration is refreshed; unregistered Parquet tables
    stay unregistered.
    """
    if ref.is_native:
        root = zarr.open_group(ref.store_path, mode="a")
        publish_native_table(
            ref.store_path,
            root[ref.species],  # type: ignore[arg-type]
            ref.kind,
            frame,
            produced_by=produced_by,
            provenance=provenance,
        )
        return
    frame.to_parquet(ref.location, index=False)
    refresh_registration(
        store_path=ref.store_path, species=ref.species, kind=ref.kind, table_path=ref.location, produced_by=produced_by
    )


def update_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    transform: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    produced_by: str,
    tables_dir_override: str | Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read a table, apply ``transform``, and write the result back where it came from.

    ``provenance`` is stored beside a native table; a parquet table has nowhere to keep it.

    Returns:
        The updated table.
    """
    ref = resolve_table(store_path, species, kind, tables_dir_override=tables_dir_override)
    updated = transform(ref.read())
    rewrite_table(ref, updated, produced_by=produced_by, provenance=provenance)
    return updated
