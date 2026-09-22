"""Self-describing, native-only RegRex dataset format and one-call loader.

Current datasets are one Zarr store. Each species group contains aligned ``seq``, ``target`` and
``id`` arrays plus a required registered native ``tables/coords`` table and an optional registered
native ``tables/specificity`` table. Runtime loading never discovers or falls back to legacy
Parquet sidecars; migrate an old dataset with ``scripts/migrate_dataset_tables.py`` first.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import zarr

from regrex.data.native_tables import NativeTableInfo, describe_native_table
from regrex.data.table_access import resolve_table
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
        has_coords: Always true for a successfully opened dataset.
        has_specificity: Whether a native specificity table is registered.
        coords_source: Always ``"native"`` for a successfully opened dataset.
        specificity_source: ``"native"`` or ``"absent"``.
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
        schema_version: Store schema version.
        species: Per-species discovered metadata.
        inventory: Registered native tables.
    """

    store_path: str
    schema_version: int
    species: tuple[SpeciesInfo, ...]
    inventory: TableInventory = EMPTY_INVENTORY

    @property
    def dataset_dir(self) -> str:
        """Directory holding the store."""
        return rparent(self.store_path)

    @property
    def is_self_contained(self) -> bool:
        """True when every table this dataset registers lives inside its dataset directory.

        Successfully opened runtime datasets contain only native, in-store tables.
        """
        return self.inventory.is_self_contained

    @property
    def registered_tables(self) -> tuple[TableEntry, ...]:
        """Native tables registered by this dataset."""
        return self.inventory.entries

    def verify_tables(self) -> tuple[TableStatus, ...]:
        """Check every registered table for presence and content drift.

        Reads each registered native table once, so callers decide when to pay the cost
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
        entry = self.inventory.entry_for(species, kind)
        if entry is None or not entry.is_native:
            return None
        root = zarr.open_group(self.store_path, mode="r")
        try:
            table = root[entry.path]
        except KeyError:
            return None
        return describe_native_table(table) if isinstance(table, zarr.Group) else None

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
        A :class:`RegRexDataset` handle with discovered species, target arrays, native table
        availability, and schema version.

    Raises:
        ValueError: The store contains no species group (no ``seq``+``target`` group), or a
            ``target`` array is not the canonical rank-3 ``(N, output_bins, C)``.
    """
    store_path = resolve_store_path(path)
    root = zarr.open_group(store_path, mode="r")
    schema_version = read_schema_version(root)
    inventory = read_inventory(root)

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
        resolve_table(store_path, name, "coords", root=root, inventory=inventory, verify=False)
        specificity_entry = inventory.entry_for(name, "specificity")
        if specificity_entry is not None:
            resolve_table(store_path, name, "specificity", root=root, inventory=inventory, verify=False)
        coords_source = "native"
        specificity_source = "native" if specificity_entry is not None else "absent"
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
        schema_version=schema_version,
        species=tuple(species),
        inventory=inventory,
    )
