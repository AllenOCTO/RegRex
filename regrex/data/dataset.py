"""Self-describing RegRex dataset format and one-call loader.

A RegRex dataset follows an AnnData/h5ad-style convention. Current datasets are a single
Zarr *store* whose species groups also hold their annotation tables as native Zarr groups
(see :mod:`regrex.data.native_tables`)::

    dataset_dir/
      <store>.zarr/
        <species>/seq, target, id      # aligned arrays, row i = window i
        <species>/tables/coords        # window coordinates + padding (native table)
        <species>/tables/specificity   # optional per-region specificity (native table)

Legacy datasets keep those tables as Parquet sidecars next to the store, and stay readable::

    dataset_dir/
      <store>.zarr/
      tables/
        <species>_coords.parquet
        <species>_specificity.parquet

The store root carries a schema-version attr so a reader can tell how it was built.
Stores written before the version existed report :data:`UNSPECIFIED_SCHEMA_VERSION`
(``0``) and are read on a graceful legacy path rather than rejected.

The store root also carries an optional table inventory (see
:mod:`regrex.data.table_inventory`) listing the sidecars the dataset owns, with row
counts and digests. It is additive: stores at schema v0/v1 without it stay readable and
simply report no registered tables.

The in-flight target-processing work (#411) adds derived ``target__<pipeline_id>``
arrays inside each species group and a top-level ``target_processing/`` group; neither
exists on ``dev`` yet. Species discovery keys off ``seq``+``target`` so such non-species
groups are ignored, and target-array discovery already lists any ``target__*`` arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import zarr

from regrex.data.native_tables import NativeTableInfo, describe_native_table, open_native_table
from regrex.data.table_access import resolve_table_path, resolve_tables_dir
from regrex.data.table_inventory import (
    EMPTY_INVENTORY,
    TableEntry,
    TableInventory,
    TableKind,
    TableStatus,
    check_entry,
    read_inventory,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists, rglob, rjoin, rparent

logger = setup_logger(__name__)

REGREX_DATASET_SCHEMA_VERSION = 1
"""Schema version stamped onto every store this codebase builds."""

SCHEMA_VERSION_KEY = "regrex_dataset_schema_version"
"""Root-group attr key holding the schema version."""

UNSPECIFIED_SCHEMA_VERSION = 0
"""Reported for legacy stores that predate :data:`SCHEMA_VERSION_KEY`."""


def _present(source: str) -> str:
    """``yes[<source>]`` for a present table, ``no`` for an absent one."""
    return "no" if source == "absent" else f"yes[{source}]"


def _table_source(inventory: TableInventory, store_path: str, root: zarr.Group, species: str, kind: TableKind) -> str:
    """How readers would obtain a table, without reading it: native, a Parquet sidecar, or absent.

    A registered table (native or Parquet, including one registered as *external*) is looked up
    where the inventory says it lives, so ``describe()`` cannot disagree with what readers do.
    Unregistered legacy tables are looked up on the canonical ``tables/`` path; an unregistered
    native group is an uncommitted write and does not count.
    """
    entry = inventory.entry_for(species, kind)
    if entry is not None:
        present = entry.path in root if entry.is_native else path_exists(entry.resolve(rparent(store_path)))
        if not present:
            return "absent"
        return "native" if entry.is_native else "registered-parquet"
    return "unregistered-parquet" if path_exists(resolve_table_path(store_path, species, kind)) else "absent"


def stamp_schema_version(root: zarr.Group) -> None:
    """Write the current schema version onto the dataset store root.

    Idempotent for an unstamped store or one already at the current version -- and, when already
    at the current version, a true no-op that does not touch the store. A ``zarr.Group``'s
    ``.attrs`` is a client-side snapshot: ``.attrs[key] = ...`` writes that whole snapshot back,
    not just the one key, so a second call through a long-lived ``root`` handle (e.g. a builder
    that writes several species through one shared root) would silently erase anything written
    to the store meanwhile through a *different* handle, such as a table registered for an
    earlier species. Skipping the write once nothing needs to change avoids that.

    Both builders open stores in append mode, so a store carrying a *different* version is
    refused rather than overwritten: silently restamping would mislabel the on-disk layout.

    Raises:
        ValueError: The root already carries a schema version other than the current one.
    """
    existing = root.attrs.get(SCHEMA_VERSION_KEY)
    if existing is None:
        root.attrs[SCHEMA_VERSION_KEY] = REGREX_DATASET_SCHEMA_VERSION
        return
    existing_version = int(cast(int, existing))
    if existing_version != REGREX_DATASET_SCHEMA_VERSION:
        msg = (
            f"Store already carries schema version {existing_version}, current is "
            f"{REGREX_DATASET_SCHEMA_VERSION}; refusing to overwrite (would mislabel the layout)."
        )
        logger.error(msg)
        raise ValueError(msg)


def read_schema_version(root: zarr.Group) -> int:
    """Schema version stamped on the store root; :data:`UNSPECIFIED_SCHEMA_VERSION` for legacy stores."""
    return int(cast(int, root.attrs.get(SCHEMA_VERSION_KEY, UNSPECIFIED_SCHEMA_VERSION)))


def resolve_store_path(path: str | Path) -> str:
    """Resolve a dataset path to its Zarr store root.

    Accepts either the store itself (``.../foo.zarr``) or a dataset directory containing
    exactly one ``*.zarr`` store alongside an optional ``tables/`` sibling. This keeps the
    loader tolerant of both the dataset-directory layout and callers that already hold a
    store path directly.

    Args:
        path: A ``*.zarr`` store, or a directory containing exactly one.

    Returns:
        The resolved store path.

    Raises:
        FileNotFoundError: No ``*.zarr`` store found under a directory.
        ValueError: The directory contains more than one ``*.zarr`` store (ambiguous).
    """
    s = str(path)
    # A ``.zarr`` name is taken as a store even if broken, so ``zarr.open_group`` surfaces
    # the real error. Checking the name first also keeps remote store paths I/O-free.
    if s.rstrip("/").endswith(".zarr"):
        return s
    # Otherwise a store root is recognised by its v3 ``zarr.json`` (or v2 ``.zgroup``).
    if path_exists(rjoin(s, "zarr.json")) or path_exists(rjoin(s, ".zgroup")):
        return s
    candidates = sorted(rglob(rjoin(s, "*.zarr")))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        msg = f"No Zarr store found at {s!r}: expected a '*.zarr' store or a directory containing one."
        logger.error(msg)
        raise FileNotFoundError(msg)
    msg = (
        f"Ambiguous dataset directory {s!r}: found {len(candidates)} '*.zarr' stores "
        f"{candidates}; pass the store path directly."
    )
    logger.error(msg)
    raise ValueError(msg)


@dataclass(frozen=True)
class SpeciesInfo:
    """Discovered metadata for one species group.

    Attributes:
        name: Species group name.
        n_samples: Number of windows ``N`` (``target`` axis 0).
        output_bins: Target bins per window (``target`` axis 1).
        n_celltypes: Output tracks ``C`` (``target`` axis 2).
        target_arrays: Names of target arrays present (``target`` plus any ``target__*``).
        has_coords: Whether the coords table exists at its registered location, or on the
            canonical ``tables/`` path when it is not registered.
        has_specificity: Whether the specificity table exists at its registered location, or
            on the canonical ``tables/`` path when it is not registered.
        coords_source: ``"native"``, ``"registered-parquet"``, ``"unregistered-parquet"`` (a
            legacy sidecar with no integrity record) or ``"absent"``.
        specificity_source: As ``coords_source``, for the specificity table.
    """

    name: str
    n_samples: int
    output_bins: int
    n_celltypes: int
    target_arrays: tuple[str, ...]
    has_coords: bool
    has_specificity: bool
    coords_source: str = "absent"
    specificity_source: str = "absent"


@dataclass(frozen=True, repr=False)
class RegRexDataset:
    """Light, read-only handle describing a RegRex dataset's layout.

    Holds discovered metadata only (no open array handles), so it is cheap to create and
    safe to pass around. Use :meth:`describe` for a readable summary, or
    :meth:`regrex.data.zarr_dataset.SingleSpecieDataset.from_dataset_dir` to load samples.

    Attributes:
        store_path: Path to the resolved ``*.zarr`` store root.
        tables_dir: Co-located ``tables/`` directory where *legacy* Parquet sidecars live.
        schema_version: Store schema version (:data:`UNSPECIFIED_SCHEMA_VERSION` for legacy).
        species: Per-species discovered metadata.
        inventory: Registered sidecar tables (empty for datasets built before the inventory).
    """

    store_path: str
    tables_dir: str
    schema_version: int
    species: tuple[SpeciesInfo, ...]
    inventory: TableInventory = EMPTY_INVENTORY

    @property
    def dataset_dir(self) -> str:
        """Directory holding the store and its co-located ``tables/``."""
        return rparent(self.store_path)

    @property
    def is_self_contained(self) -> bool:
        """True when every table this dataset registers lives inside its dataset directory.

        False for legacy datasets with no inventory: absence of registration is unknown
        provenance, not evidence of self-containment.
        """
        return self.inventory.is_self_contained

    @property
    def registered_tables(self) -> tuple[TableEntry, ...]:
        """Sidecar tables registered by this dataset."""
        return self.inventory.entries

    def verify_tables(self) -> tuple[TableStatus, ...]:
        """Check every registered table for presence and content drift.

        Reads each registered sidecar once, so callers decide when to pay the cost
        (dataset open, preview, or a pre-flight check) rather than paying it per sample.

        Returns:
            One :class:`~regrex.data.table_inventory.TableStatus` per registered table.
        """
        return tuple(check_entry(entry, self.dataset_dir, self.store_path) for entry in self.inventory.entries)

    def native_table_info(self, species: str, kind: TableKind) -> NativeTableInfo | None:
        """Declared shape/columns/provenance of a native table, from attrs only.

        Reads no column, sequence or target data. ``None`` when the species has no native table
        of that kind (registered or not).
        """
        root = zarr.open_group(self.store_path, mode="r")
        if species not in root:
            return None
        table = open_native_table(cast(zarr.Group, root[species]), kind)
        return None if table is None else describe_native_table(table)

    @property
    def species_names(self) -> list[str]:
        """Discovered species group names."""
        return [s.name for s in self.species]

    def describe(self) -> str:
        """Return a readable multi-line summary of the dataset layout."""
        version = f"{self.schema_version}" if self.schema_version else f"{self.schema_version} (unspecified/legacy)"
        lines = [
            f"RegRexDataset(schema_version={version})",
            f"  store:  {self.store_path}",
            f"  tables: {self.tables_dir}",
            f"  registered tables: {len(self.inventory.entries)} "
            f"(self_contained={'yes' if self.is_self_contained else 'no'})",
            f"  species ({len(self.species)}):",
        ]
        lines += [
            f"    [{e.kind}] {e.species}  rows={e.n_rows}  {e.storage}  sha256={e.sha256[:12]}  "
            f"{'external' if e.external else e.path}"
            for e in self.inventory.entries
        ]
        lines += [
            f"    {s.name}  N={s.n_samples}  bins={s.output_bins}  C={s.n_celltypes}  "
            f"targets={list(s.target_arrays)}  "
            f"coords={_present(s.coords_source)}  specificity={_present(s.specificity_source)}"
            for s in self.species
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.describe()


def open_dataset(path: str | Path) -> RegRexDataset:
    """Open a RegRex dataset and describe its layout without loading arrays.

    Args:
        path: A ``*.zarr`` store, or a dataset directory containing exactly one.

    Returns:
        A :class:`RegRexDataset` handle with discovered species, target arrays, sidecar
        availability, and schema version.

    Raises:
        ValueError: The store contains no species group (no ``seq``+``target`` group), or a
            ``target`` array is not the canonical rank-3 ``(N, output_bins, C)``.
    """
    store_path = resolve_store_path(path)
    root = zarr.open_group(store_path, mode="r")
    schema_version = read_schema_version(root)
    inventory = read_inventory(root)
    tables_dir = resolve_tables_dir(store_path)

    species: list[SpeciesInfo] = []
    for name in sorted(root.group_keys()):
        grp = cast(zarr.Group, root[name])
        # A species group holds both sequence and target arrays. Other top-level groups
        # (e.g. #411's 'target_processing/') lack these and are skipped.
        if "seq" not in grp or "target" not in grp:
            continue
        tgt_shape = tuple(int(x) for x in cast(zarr.Array, grp["target"]).shape)
        if len(tgt_shape) != 3:
            msg = f"[{name}] 'target' must be rank-3 (N, output_bins, C); got shape {tgt_shape}"
            logger.error(msg)
            raise ValueError(msg)
        n_samples, output_bins, n_celltypes = tgt_shape
        coords_source = _table_source(inventory, store_path, root, name, "coords")
        specificity_source = _table_source(inventory, store_path, root, name, "specificity")
        target_arrays = tuple(k for k in sorted(grp.array_keys()) if k == "target" or k.startswith("target__"))
        species.append(
            SpeciesInfo(
                name=name,
                n_samples=n_samples,
                output_bins=output_bins,
                n_celltypes=n_celltypes,
                target_arrays=target_arrays,
                has_coords=coords_source != "absent",
                has_specificity=specificity_source != "absent",
                coords_source=coords_source,
                specificity_source=specificity_source,
            )
        )

    if not species:
        found = sorted(root.group_keys())
        msg = f"No species groups (with 'seq'+'target') in Zarr store {store_path!r}; groups found: {found}"
        logger.error(msg)
        raise ValueError(msg)

    logger.info(
        "Opened RegRex dataset %s (schema_version=%d, species=%s, registered_tables=%d)",
        store_path,
        schema_version,
        [s.name for s in species],
        len(inventory.entries),
    )
    return RegRexDataset(
        store_path=str(store_path),
        tables_dir=str(tables_dir),
        schema_version=schema_version,
        species=tuple(species),
        inventory=inventory,
    )
