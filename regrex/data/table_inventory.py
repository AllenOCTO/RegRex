"""Versioned inventory of the tabular sidecars a RegRex dataset owns.

A RegRex dataset directory holds one Zarr store plus co-located ``tables/*.parquet``
sidecars (coords, specificity). Nothing in the store used to record *which* tables
belong to it, so a deleted, replaced, or stale sidecar degraded silently: a missing
coords parquet turned into all-valid masks, and a rebuilt-but-not-regenerated
specificity table could select the wrong rows.

The inventory closes that gap. Builders register each table **after** a successful
write, recording its dataset-relative path, row count, SHA-256 digest, kind, and
provenance. Readers verify registered tables once per dataset open and fail loudly on a
missing or stale file, while unregistered (legacy) tables keep working on the historical
path with a warning.

Storage
-------
The inventory lives in the store root attrs under
:data:`TABLE_INVENTORY_ATTR` as ``{"version": int, "tables": [entry, ...]}``. It is an
*additive optional* attr: schema v0/v1 stores without it stay readable and are simply
reported as having no registered tables, so no schema bump is required.

Tables written outside the dataset directory (explicit ``tables_dir`` /``table_path``
overrides) are registered with ``external=True`` and recorded by their literal path;
such a dataset is not self-contained and says so rather than pretending otherwise.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import pyarrow.parquet as pq
import zarr
from zarr.core.common import JSON

from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote, open_binary, path_exists, rjoin, rparent, rrelative

logger = setup_logger(__name__)

TABLE_INVENTORY_ATTR = "regrex_table_inventory"
"""Store-root attr key holding the table inventory."""

TABLE_INVENTORY_VERSION = 1
"""Inventory format version stamped alongside the entries."""

TableKind = Literal["coords", "specificity"]
TABLE_KINDS: tuple[TableKind, ...] = ("coords", "specificity")

_HASH_CHUNK_SIZE_BYTES = 1024 * 1024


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


def table_digest(path: str | Path) -> tuple[str, int]:
    """Compute the SHA-256 digest and parquet row count of a sidecar.

    Args:
        path: Local path or fsspec URL of the parquet file.

    Returns:
        Tuple of (hex digest, number of rows).
    """
    digest = hashlib.sha256()
    with open_binary(path) as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE_BYTES), b""):
            digest.update(chunk)
    with open_binary(path) as handle:
        n_rows = int(pq.read_metadata(handle).num_rows)
    return digest.hexdigest(), n_rows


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
    """

    species: str
    kind: str
    path: str
    external: bool
    n_rows: int
    sha256: str
    produced_by: str
    regrex_version: str

    def to_dict(self) -> dict[str, object]:
        """JSON/attr-compatible representation."""
        return {
            "species": self.species,
            "kind": self.kind,
            "path": self.path,
            "external": self.external,
            "n_rows": self.n_rows,
            "sha256": self.sha256,
            "produced_by": self.produced_by,
            "regrex_version": self.regrex_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TableEntry:
        """Rebuild an entry from its stored representation."""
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
            )
        except KeyError as exc:
            msg = f"Malformed table inventory entry {dict(data)!r}: missing key {exc}"
            logger.error(msg)
            raise ValueError(msg) from exc

    def resolve(self, dataset_dir: str | Path) -> str:
        """Absolute path (or URL) of this table given the dataset directory."""
        return self.path if self.external else rjoin(dataset_dir, self.path)

    def identity(self) -> dict[str, object]:
        """Content identity for cache keys, deliberately free of filesystem paths."""
        return {"kind": self.kind, "n_rows": self.n_rows, "sha256": self.sha256, "external": self.external}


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
        ordered = sorted([*kept, entry], key=lambda e: (e.species, e.kind))
        return TableInventory(version=TABLE_INVENTORY_VERSION, entries=tuple(ordered))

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
    if version > TABLE_INVENTORY_VERSION:
        msg = (
            f"Table inventory version {version} is newer than the supported "
            f"{TABLE_INVENTORY_VERSION}; upgrade RegRex to read this dataset."
        )
        logger.error(msg)
        raise ValueError(msg)
    entries = [TableEntry.from_dict(item) for item in cast(list, raw.get("tables", []))]
    return TableInventory(version=version, entries=tuple(sorted(entries, key=lambda e: (e.species, e.kind))))


def write_inventory(root: zarr.Group, inventory: TableInventory) -> None:
    """Persist an inventory onto the store root."""
    payload = TableInventory(version=TABLE_INVENTORY_VERSION, entries=inventory.entries).to_dict()
    root.attrs[TABLE_INVENTORY_ATTR] = cast("JSON", payload)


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

    Args:
        store_path: Path to the ``*.zarr`` store root of the dataset.
        species: Species group the table describes.
        kind: ``"coords"`` or ``"specificity"``.
        table_path: Path of the rewritten parquet file.
        produced_by: Component that rewrote the table.

    Returns:
        The refreshed entry, or ``None`` when the table was not registered.
    """
    root = zarr.open_group(str(store_path), mode="r")
    if read_inventory(root).entry_for(species, kind) is None:
        return None
    return register_table(
        store_path=store_path, species=species, kind=kind, table_path=table_path, produced_by=produced_by
    )


def check_entry(entry: TableEntry, dataset_dir: str | Path) -> TableStatus:
    """Verify one registered table without raising.

    Args:
        entry: Registered entry to check.
        dataset_dir: Directory containing the dataset store.

    Returns:
        A :class:`TableStatus` describing whether the table is present and unchanged.
    """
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


def verify_entry(entry: TableEntry, dataset_dir: str | Path) -> str:
    """Verify a registered table and return its resolved path.

    Args:
        entry: Registered entry to verify.
        dataset_dir: Directory containing the dataset store.

    Returns:
        The resolved path of the verified table.

    Raises:
        FileNotFoundError: The registered table is missing.
        ValueError: The registered table's content no longer matches its digest.
    """
    status = check_entry(entry, dataset_dir)
    if status.state == "missing":
        msg = (
            f"[{entry.species}] {status.detail}. It is registered in the dataset table inventory, "
            f"so it cannot be silently skipped: restore the file, re-run the builder, or remove the "
            f"registration."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)
    if status.state == "stale":
        msg = (
            f"[{entry.species}] {status.detail}. Re-register the table by re-running the builder so "
            f"readers and caches agree on its content."
        )
        logger.error(msg)
        raise ValueError(msg)
    return entry.resolve(dataset_dir)


def dataset_dir_of(store_path: str | Path) -> str:
    """Directory that contains a Zarr store, i.e. the canonical dataset directory."""
    return rparent(store_path)
