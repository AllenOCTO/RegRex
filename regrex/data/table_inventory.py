"""Versioned inventory of the tabular sidecars a RegRex dataset owns.

Every dataset table -- a native Zarr table inside the store, or a co-located
``tables/*.parquet`` sidecar -- can be *registered*: recorded in the store root attrs with its
dataset-relative path, row count, digest, kind, and provenance. Builders register a table only
**after** a successful write, so the inventory never advertises a table that does not exist.

Readers verify a registered table once per dataset open and fail loudly on a missing or stale
one, so a deleted, replaced, or stale table cannot silently degrade a run (a missing coords table
turning into all-valid masks, or a rebuilt-but-not-reregistered specificity table selecting the
wrong rows). An unregistered table -- one nothing has registered -- keeps working on its
canonical path, with a warning.

Storage
-------
The inventory lives in the store root attrs under
:data:`TABLE_INVENTORY_ATTR` as ``{"version": int, "tables": [entry, ...]}``. It is an
*additive optional* attr: schema v0/v1 stores without it stay readable and are simply
reported as having no registered tables, so no schema bump is required.

Tables written outside the dataset directory (explicit ``tables_dir`` /``table_path``
overrides) are registered with ``external=True`` and recorded by their literal path;
such a dataset is not self-contained and says so rather than pretending otherwise.

Storage kinds
-------------
An entry's ``storage`` is ``"parquet"`` (a sidecar file, digest = SHA-256 of the file bytes) or
``"zarr"`` (a native table group inside the store, see :mod:`regrex.data.native_tables`;
``path`` is its store-relative node path and the digest is the *logical* content digest). The two
digests are never comparable. **Registration is the commit point**: a native group that is not
registered is an uncommitted write and is ignored by readers.

An inventory that references a native table is stamped ``version=2`` so a reader that only
understands parquet sidecars fails loudly instead of missing the tables; parquet-only inventories
stay ``version=1``.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import pyarrow.parquet as pq
import zarr
from zarr.core.common import JSON

from regrex.data.native_tables import (
    COLUMN_DIGESTS_ATTR,
    TABLES_GROUP,
    NativeTableDigest,
    native_table_digest,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, open_binary, path_exists, rjoin, rparent, rrelative, rsame

logger = setup_logger(__name__)

TABLE_INVENTORY_ATTR = "regrex_table_inventory"
"""Store-root attr key holding the table inventory."""

TABLE_INVENTORY_VERSION = 1
"""Inventory format version of a parquet-only inventory."""

NATIVE_INVENTORY_VERSION = 2
"""Inventory format version of an inventory that references native Zarr tables."""

TableKind = Literal["coords", "specificity"]
TABLE_KINDS: tuple[TableKind, ...] = ("coords", "specificity")

StorageKind = Literal["parquet", "zarr"]
STORAGE_PARQUET: StorageKind = "parquet"
STORAGE_ZARR: StorageKind = "zarr"
_STORAGE_KINDS = (STORAGE_PARQUET, STORAGE_ZARR)


def store_path_of(root: zarr.Group) -> str:
    """Filesystem path (or URL) backing an open store root.

    Zarr reports local stores as ``file://`` URLs; the plain path is returned so it can be
    combined with ordinary path helpers.
    """
    path = str(root.store_path)
    prefix = "file://"
    return path[len(prefix) :] if path.startswith(prefix) else path


def table_filename(species: str, kind: TableKind) -> str:
    """Canonical sidecar filename for a species/kind pair."""
    if kind not in TABLE_KINDS:
        msg = f"Unknown table kind {kind!r}; expected one of {list(TABLE_KINDS)}."
        logger.error(msg)
        raise ValueError(msg)
    return f"{species}_{kind}.parquet"


def native_table_path(species: str, kind: TableKind) -> str:
    """Store-relative node path of a species' native table."""
    if kind not in TABLE_KINDS:
        msg = f"Unknown table kind {kind!r}; expected one of {list(TABLE_KINDS)}."
        logger.error(msg)
        raise ValueError(msg)
    return f"{species}/{TABLES_GROUP}/{kind}"


def table_digest(path: str | Path) -> tuple[str, int]:
    """Compute the SHA-256 digest and parquet row count of a sidecar.

    Reads the file once and derives both the digest and the row count from that same snapshot
    (rather than opening it twice), so the two describe the same content even if the file changes
    between reads. Sidecar tables (coords, specificity) are small annotation tables, not the
    sequence/target arrays, so buffering the whole file is not a concern here.

    Args:
        path: Local path or fsspec URL of the parquet file.

    Returns:
        Tuple of (hex digest, number of rows).
    """
    with open_binary(path) as handle:
        raw = handle.read()
    return hashlib.sha256(raw).hexdigest(), int(pq.read_metadata(io.BytesIO(raw)).num_rows)


@dataclass(frozen=True)
class TableEntry:
    """One registered sidecar table.

    Attributes:
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        path: Dataset-relative path when ``external`` is False, else an absolute local path
            or a remote URL (never relative, so it does not depend on the working directory).
        external: True when the table lives outside the dataset directory.
        n_rows: Row count at registration time (``N`` windows).
        sha256: Content digest at registration time.
        produced_by: Component that wrote the table (provenance).
        regrex_version: RegRex version that wrote the table.
        storage: ``"parquet"`` (sidecar file) or ``"zarr"`` (native table inside the store).
        migrated_from_path: For a migrated native table, where the parquet source lived.
        migrated_from_sha256: For a migrated native table, the parquet source's byte digest.
    """

    species: str
    kind: str
    path: str
    external: bool
    n_rows: int
    sha256: str
    produced_by: str
    regrex_version: str
    storage: str = STORAGE_PARQUET
    migrated_from_path: str | None = None
    migrated_from_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        """JSON/attr-compatible representation."""
        data: dict[str, object] = {
            "species": self.species,
            "kind": self.kind,
            "path": self.path,
            "external": self.external,
            "n_rows": self.n_rows,
            "sha256": self.sha256,
            "produced_by": self.produced_by,
            "regrex_version": self.regrex_version,
            "storage": self.storage,
        }
        if self.migrated_from_path is not None or self.migrated_from_sha256 is not None:
            data["migrated_from"] = {"path": self.migrated_from_path, "sha256": self.migrated_from_sha256}
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TableEntry:
        """Rebuild an entry from its stored representation."""
        storage = str(data.get("storage", STORAGE_PARQUET))
        if storage not in _STORAGE_KINDS:
            msg = f"Malformed table inventory entry {dict(data)!r}: unknown storage {storage!r}"
            logger.error(msg)
            raise ValueError(msg)
        migrated = cast("Mapping[str, object]", data.get("migrated_from") or {})
        try:
            return cls(
                species=str(data["species"]),
                kind=str(data["kind"]),
                path=str(data["path"]),
                external=bool(data["external"]),
                n_rows=int(cast(int, data["n_rows"])),
                sha256=str(data["sha256"]),
                produced_by=str(data.get("produced_by", "unknown")),
                regrex_version=str(data.get("regrex_version", "unknown")),
                storage=storage,
                migrated_from_path=None if migrated.get("path") is None else str(migrated["path"]),
                migrated_from_sha256=None if migrated.get("sha256") is None else str(migrated["sha256"]),
            )
        except KeyError as exc:
            msg = f"Malformed table inventory entry {dict(data)!r}: missing key {exc}"
            logger.error(msg)
            raise ValueError(msg) from exc

    @property
    def is_native(self) -> bool:
        """True when the table is a native Zarr table inside the store."""
        return self.storage == STORAGE_ZARR

    def resolve(self, dataset_dir: str | Path, store_path: str | Path | None = None) -> str:
        """Absolute path (or URL) of this table.

        Args:
            dataset_dir: Directory containing the dataset store (used for parquet sidecars).
            store_path: The ``*.zarr`` store; required to locate a native table inside it.
        """
        if self.is_native:
            if store_path is None:
                msg = f"[{self.species}] locating native {self.kind} table {self.path!r} needs the store path."
                logger.error(msg)
                raise ValueError(msg)
            return rjoin(store_path, self.path)
        return self.path if self.external else rjoin(dataset_dir, self.path)

    def identity(self) -> dict[str, object]:
        """Content identity for cache keys, deliberately free of filesystem paths.

        A Parquet entry's identity is unchanged; a native entry adds ``storage`` so its logical
        digest can never be mistaken for a Parquet byte digest.
        """
        identity: dict[str, object] = {
            "kind": self.kind,
            "n_rows": self.n_rows,
            "sha256": self.sha256,
            "external": self.external,
        }
        if self.is_native:
            identity["storage"] = self.storage
        return identity


@dataclass(frozen=True)
class TableStatus:
    """Verification outcome for one registered table.

    Attributes:
        entry: The registered entry that was checked.
        state: ``"ok"``, ``"missing"``, or ``"stale"``.
        detail: Human-readable explanation for non-``"ok"`` states.
    """

    entry: TableEntry
    state: Literal["ok", "missing", "stale"]
    detail: str = ""


@dataclass(frozen=True)
class TableInventory:
    """Registered tables of one dataset.

    Attributes:
        version: Inventory format version (0 when the store carries no inventory).
        entries: Registered table entries.
    """

    version: int
    entries: tuple[TableEntry, ...]

    @property
    def is_empty(self) -> bool:
        """True when no table is registered (legacy or freshly created store)."""
        return not self.entries

    @property
    def required_version(self) -> int:
        """Lowest inventory version able to represent these entries."""
        return NATIVE_INVENTORY_VERSION if any(e.is_native for e in self.entries) else TABLE_INVENTORY_VERSION

    @property
    def is_self_contained(self) -> bool:
        """True when tables are registered and all of them live inside the dataset directory."""
        return bool(self.entries) and all(not entry.external for entry in self.entries)

    def entry_for(self, species: str, kind: TableKind) -> TableEntry | None:
        """Registered entry for a species/kind pair, or ``None`` when unregistered."""
        for entry in self.entries:
            if entry.species == species and entry.kind == kind:
                return entry
        return None

    def with_entry(self, entry: TableEntry) -> TableInventory:
        """Return a copy where ``entry`` replaces any entry for the same species/kind."""
        kept = [e for e in self.entries if not (e.species == entry.species and e.kind == entry.kind)]
        ordered = tuple(sorted([*kept, entry], key=lambda e: (e.species, e.kind)))
        return TableInventory(version=TableInventory(version=0, entries=ordered).required_version, entries=ordered)

    def to_dict(self) -> dict[str, object]:
        """Attr-compatible representation."""
        return {"version": self.version, "tables": [entry.to_dict() for entry in self.entries]}


EMPTY_INVENTORY = TableInventory(version=0, entries=())
"""Reported for stores that predate the inventory (legacy datasets)."""


def read_inventory(root: zarr.Group) -> TableInventory:
    """Read the table inventory from a store root.

    Args:
        root: Open Zarr group at the dataset store root.

    Returns:
        The stored inventory, or :data:`EMPTY_INVENTORY` for stores without one.

    Raises:
        ValueError: The stored inventory is newer than this codebase supports, or malformed.
    """
    raw = root.attrs.get(TABLE_INVENTORY_ATTR)
    if raw is None:
        return EMPTY_INVENTORY
    if not isinstance(raw, Mapping):
        msg = f"Malformed table inventory attr {TABLE_INVENTORY_ATTR!r}: expected a mapping, got {type(raw).__name__}"
        logger.error(msg)
        raise ValueError(msg)
    version = int(cast(int, raw.get("version", TABLE_INVENTORY_VERSION)))
    if version > NATIVE_INVENTORY_VERSION:
        msg = (
            f"Table inventory version {version} is newer than the supported "
            f"{NATIVE_INVENTORY_VERSION}; upgrade RegRex to read this dataset."
        )
        logger.error(msg)
        raise ValueError(msg)
    entries = [TableEntry.from_dict(item) for item in cast(list, raw.get("tables", []))]
    return TableInventory(version=version, entries=tuple(sorted(entries, key=lambda e: (e.species, e.kind))))


def write_inventory(root: zarr.Group, inventory: TableInventory) -> None:
    """Persist an inventory onto the store root."""
    stamped = TableInventory(version=inventory.required_version, entries=inventory.entries)
    root.attrs[TABLE_INVENTORY_ATTR] = cast("JSON", stamped.to_dict())


def register_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    table_path: str | Path,
    produced_by: str,
) -> TableEntry:
    """Register a freshly written sidecar in the dataset's table inventory.

    Call this only *after* the table has been written successfully: the digest and row
    count are read back from the file on disk, so a failed write is never published.

    Args:
        store_path: Path to the ``*.zarr`` store root of the dataset.
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        table_path: Path (or URL) of the written parquet file.
        produced_by: Component that produced the table, recorded as provenance.

    Returns:
        The registered entry.

    Raises:
        ValueError: ``kind`` is not one of ``TABLE_KINDS``.
        FileNotFoundError: ``table_path`` does not exist.
    """
    # ``TableKind`` is only a static hint, so untyped callers (Hydra configs, scripts) could
    # otherwise persist an entry that no reader ever looks for.
    if kind not in TABLE_KINDS:
        msg = f"[{species}] cannot register table: unknown kind {kind!r}; expected one of {list(TABLE_KINDS)}."
        logger.error(msg)
        raise ValueError(msg)

    if not path_exists(table_path):
        msg = f"[{species}] cannot register {kind} table: {table_path} does not exist"
        logger.error(msg)
        raise FileNotFoundError(msg)

    import regrex

    dataset_dir = rparent(store_path)
    relative = rrelative(dataset_dir, table_path)
    # External local tables are stored absolute: a relative path would be resolved against
    # whatever the current working directory happens to be when the dataset is next read.
    external_path = str(table_path) if is_remote(table_path) else str(Path(table_path).resolve())
    sha256, n_rows = table_digest(table_path)
    entry = TableEntry(
        species=species,
        kind=kind,
        path=relative if relative is not None else external_path,
        external=relative is None,
        n_rows=n_rows,
        sha256=sha256,
        produced_by=produced_by,
        regrex_version=regrex.__version__,
    )
    root = zarr.open_group(str(store_path), mode="a")
    write_inventory(root, read_inventory(root).with_entry(entry))
    if entry.external:
        logger.warning(
            "[%s] registered %s table %s as EXTERNAL (outside dataset dir %s); dataset is not self-contained.",
            species,
            kind,
            table_path,
            dataset_dir,
        )
    else:
        logger.info("[%s] registered %s table %s (%d rows) in the dataset inventory.", species, kind, relative, n_rows)
    return entry


@dataclass(frozen=True)
class MigrationSource:
    """Where a migrated native table came from, recorded for lineage and rollback.

    Attributes:
        path: Dataset-relative path (or absolute path/URL) of the parquet source.
        sha256: Byte digest of the parquet source at migration time.
    """

    path: str
    sha256: str


def register_native_table(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    digest: NativeTableDigest,
    produced_by: str,
    migrated_from: MigrationSource | None = None,
) -> TableEntry:
    """Publish a native table by registering it in the dataset's table inventory.

    This is the commit step: call it only after
    :func:`regrex.data.native_tables.write_native_table` returned ``digest`` for the table it
    just wrote. Replaces any previous entry for the same species/kind (parquet or native).

    Args:
        store_path: Path to the ``*.zarr`` store root of the dataset.
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        digest: Logical digest returned by the writer.
        produced_by: Component that produced the table, recorded as provenance.
        migrated_from: The parquet table this one was migrated from, recorded for lineage/rollback.

    Returns:
        The registered entry.
    """
    import regrex

    entry = TableEntry(
        species=species,
        kind=kind,
        path=native_table_path(species, kind),
        external=False,
        n_rows=digest.n_rows,
        sha256=digest.sha256,
        produced_by=produced_by,
        regrex_version=regrex.__version__,
        storage=STORAGE_ZARR,
        migrated_from_path=None if migrated_from is None else migrated_from.path,
        migrated_from_sha256=None if migrated_from is None else migrated_from.sha256,
    )
    # A fresh handle: a builder's long-lived root would write back stale cached attrs.
    root = zarr.open_group(str(store_path), mode="a")
    write_inventory(root, read_inventory(root).with_entry(entry))
    logger.info("[%s] registered native %s table %s (%d rows).", species, kind, entry.path, entry.n_rows)
    return entry


def refresh_registration(
    store_path: str | Path,
    species: str,
    kind: TableKind,
    table_path: str | Path,
    produced_by: str,
) -> TableEntry | None:
    """Re-register an already-registered table after it was rewritten in place.

    Tools that edit a sidecar (e.g. adding a ``split`` column to coords) must refresh its
    digest, or every later read would fail the staleness check. Datasets that never
    registered the table are left untouched: registering a single table would misreport
    their other sidecars as unregistered.

    Only refreshes when ``table_path`` *is* the table currently registered: a native
    registration, or a Parquet registration at a different location, is left alone. Without
    this check, rewriting an unrelated Parquet override (an explicit ``tables_dir``/``table_path``)
    for a dataset whose authoritative table is registered elsewhere -- natively, or as a
    different Parquet file -- would silently replace that registration with the override,
    changing what every future *default* (non-override) read resolves to.

    Args:
        store_path: Path to the ``*.zarr`` store root of the dataset.
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        table_path: Path of the rewritten parquet file.
        produced_by: Component that rewrote the table.

    Returns:
        The refreshed entry, or ``None`` when the table was not registered, is registered
        natively, or is registered at a different location than ``table_path``.
    """
    root = zarr.open_group(str(store_path), mode="r")
    entry = read_inventory(root).entry_for(species, kind)
    if entry is None or entry.is_native:
        return None
    if not rsame(entry.resolve(rparent(store_path)), table_path):
        return None
    return register_table(
        store_path=store_path, species=species, kind=kind, table_path=table_path, produced_by=produced_by
    )


def _check_native_entry(entry: TableEntry, store_path: str | Path) -> TableStatus:
    """Presence and logical-digest check of a registered native table."""
    location = entry.resolve(rparent(store_path), store_path)
    root = zarr.open_group(str(store_path), mode="r")
    try:
        node = root[entry.path]
    except KeyError:
        return TableStatus(entry=entry, state="missing", detail=f"registered native table not found at {location}")
    if not isinstance(node, zarr.Group):
        return TableStatus(entry=entry, state="stale", detail=f"{location} is not a native table group")
    try:
        digest = native_table_digest(node)
    except ValueError as exc:
        # Unreadable/incomplete content cannot match the registered digest.
        return TableStatus(entry=entry, state="stale", detail=f"{location} is unreadable: {exc}")
    if digest.sha256 == entry.sha256:
        return TableStatus(entry=entry, state="ok")
    written = cast("Mapping[str, str]", node.attrs.get(COLUMN_DIGESTS_ATTR, {}))
    changed = sorted(name for name, sha in digest.columns.items() if written.get(name) != sha)
    changed_note = f"; columns differing from their written state: {changed}" if changed else ""
    return TableStatus(
        entry=entry,
        state="stale",
        detail=(
            f"{location} content changed since registration "
            f"(rows {entry.n_rows} -> {digest.n_rows}, digest {entry.sha256[:12]} -> {digest.sha256[:12]})"
            f"{changed_note}"
        ),
    )


def check_entry(entry: TableEntry, dataset_dir: str | Path, store_path: str | Path | None = None) -> TableStatus:
    """Verify one registered table without raising.

    Args:
        entry: Registered entry to check.
        dataset_dir: Directory containing the dataset store.
        store_path: The ``*.zarr`` store; required for native tables.

    Returns:
        A :class:`TableStatus` describing whether the table is present and unchanged.
    """
    if entry.is_native:
        if store_path is None:
            msg = f"[{entry.species}] verifying native {entry.kind} table {entry.path!r} needs the store path."
            logger.error(msg)
            raise ValueError(msg)
        return _check_native_entry(entry, store_path)
    resolved = entry.resolve(dataset_dir)
    if not path_exists(resolved):
        return TableStatus(entry=entry, state="missing", detail=f"registered table not found at {resolved}")
    sha256, n_rows = table_digest(resolved)
    if sha256 != entry.sha256:
        return TableStatus(
            entry=entry,
            state="stale",
            detail=(
                f"{resolved} content changed since registration "
                f"(rows {entry.n_rows} -> {n_rows}, sha256 {entry.sha256[:12]} -> {sha256[:12]})"
            ),
        )
    return TableStatus(entry=entry, state="ok")


def require_registered_present(entry: TableEntry, dataset_dir: str | Path, store_path: str | Path) -> None:
    """Raise when a registered table is missing, without reading or hashing its content.

    Registration promises the table exists, so this check is never skipped -- only the digest
    verification is optional.

    Raises:
        FileNotFoundError: The registered table is missing.
    """
    location = entry.resolve(dataset_dir, store_path)
    if entry.is_native:
        root = zarr.open_group(str(store_path), mode="r")
        present = entry.path in root
    else:
        present = path_exists(location)
    if not present:
        msg = _missing_message(entry, f"registered table not found at {location}")
        logger.error(msg)
        raise FileNotFoundError(msg)


def _missing_message(entry: TableEntry, detail: str) -> str:
    remedy = (
        "re-run the builder or `scripts/migrate_dataset_tables.py`, or restore the store"
        if entry.is_native
        else "restore the file, re-run the builder, or remove the registration"
    )
    return (
        f"[{entry.species}] {detail}. It is registered in the dataset table inventory, "
        f"so it cannot be silently skipped or replaced by another copy: {remedy}."
    )


def verify_entry(entry: TableEntry, dataset_dir: str | Path, store_path: str | Path | None = None) -> str:
    """Verify a registered table and return its resolved path.

    Args:
        entry: Registered entry to verify.
        dataset_dir: Directory containing the dataset store.
        store_path: The ``*.zarr`` store; required for native tables.

    Returns:
        The resolved location of the verified table.

    Raises:
        FileNotFoundError: The registered table is missing.
        ValueError: The registered table's content no longer matches its digest.
    """
    status = check_entry(entry, dataset_dir, store_path)
    if status.state == "missing":
        msg = _missing_message(entry, status.detail)
        logger.error(msg)
        raise FileNotFoundError(msg)
    if status.state == "stale":
        remedy = (
            "Re-run the writer (builder, specificity script, split assignment) or the migration so the "
            "registration matches the table."
            if entry.is_native
            else "Re-register the table by re-running the builder so readers and caches agree on its content."
        )
        msg = f"[{entry.species}] {status.detail}. {remedy}"
        logger.error(msg)
        raise ValueError(msg)
    return entry.resolve(dataset_dir, store_path)


def dataset_dir_of(store_path: str | Path) -> str:
    """Directory that contains a Zarr store, i.e. the canonical dataset directory."""
    return rparent(store_path)
