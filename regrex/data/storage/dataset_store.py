"""Dataset store opening, schema/layout validation and annotation inventory primitives.

A dataset is one Zarr store. Each species group holds ``seq``, ``target`` and ``id`` arrays and
its annotations (see :mod:`regrex.data.storage.annotations`)::

    data.zarr/                      attrs: regrex_dataset_schema_version, regrex_annotations
    └── <species>/
        ├── seq, target, id
        └── annotations/
            ├── sequences/<generation>
            └── tracks/<generation>

The inventory (``regrex_annotations`` root attr) names the authoritative generation of every
annotation together with its row count and logical digest. Generation loading, verification and
publication live in :mod:`regrex.data.storage.annotation_storage`; core arrays and sequence
integrity live in :mod:`regrex.data.storage.store_arrays` and :mod:`regrex.data.storage.sequence_integrity`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

import zarr
from zarr.core.common import JSON
from zarr.storage import FsspecStore, LocalStore

from regrex.data.storage import annotations as ann
from regrex.data.storage.annotations import AxisName, InvalidAnnotationError
from regrex.data.storage.validation import invalidate_validation
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DATASET_SCHEMA_VERSION = 2
"""Schema version of the store layout this codebase reads and writes."""

DATASET_ZARR_FORMAT: Literal[3] = 3
"""Physical Zarr format, independent of the RegRex dataset schema version."""

SCHEMA_VERSION_ATTR = "regrex_dataset_schema_version"
"""Root attr holding the store's schema version."""

INVENTORY_ATTR = "regrex_annotations"
"""Root attr holding the annotation inventory."""

ANNOTATIONS_GROUP = "annotations"

CONVERSION_HINT = (
    "Convert datasets with Parquet annotations using `python scripts/convert_parquet_annotations.py "
    "--store <store>`, or rebuild the dataset."
)


PRE_RELEASE_AXIS = "regions"
"""Axis name used by stores written during development of the annotation layout."""

PRE_RELEASE_MESSAGE = (
    "[{species}] this store has 'annotations/regions', a development layout that is not supported; "
    "rebuild the dataset from its original inputs to get 'annotations/sequences'."
)


class UnsupportedDatasetError(ValueError):
    """The store uses an unsupported Zarr format, dataset schema or annotation layout."""


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def read_schema_version(root: zarr.Group) -> int | None:
    """Schema version stamped on the store root, or ``None`` when absent."""
    raw = root.attrs.get(SCHEMA_VERSION_ATTR)
    return None if raw is None else int(cast(int, raw))


def require_supported_schema(root: zarr.Group, store_path: str) -> None:
    """Raise unless the store carries :data:`DATASET_SCHEMA_VERSION`.

    Raises:
        UnsupportedDatasetError: Absent or different schema version.
    """
    version = read_schema_version(root)
    if version != DATASET_SCHEMA_VERSION:
        found = "no schema version" if version is None else f"schema version {version}"
        _fail(
            UnsupportedDatasetError,
            f"{store_path} has {found}; this RegRex reads schema version {DATASET_SCHEMA_VERSION}. {CONVERSION_HINT}",
        )


def stamp_schema_version(root: zarr.Group) -> None:
    """Stamp :data:`DATASET_SCHEMA_VERSION` onto a store being built.

    A no-op when already stamped: ``zarr.Group.attrs`` writes back its whole client-side snapshot,
    so re-stamping through a long-lived handle would erase inventory entries registered meanwhile
    through another handle.

    Raises:
        UnsupportedDatasetError: The store uses an unsupported format, schema or layout.
    """
    require_supported_layout(root)
    fresh = zarr.open_group(store=root.store, mode="a")
    version = read_schema_version(fresh)
    if version is None:
        invalidate_validation(fresh)
        fresh = zarr.open_group(store=root.store, mode="a")
        root.attrs.put({**dict(fresh.attrs), SCHEMA_VERSION_ATTR: DATASET_SCHEMA_VERSION})
    elif version != DATASET_SCHEMA_VERSION:
        _fail(
            UnsupportedDatasetError,
            f"Store carries schema version {version}, current is {DATASET_SCHEMA_VERSION}; refusing to write into it.",
        )


def store_path_of(root: zarr.Group) -> str:
    """Local path or fsspec URL (e.g. ``gs://bucket/x.zarr``) of an open store root.

    Raises:
        ValueError: The store is neither local nor fsspec-backed.
    """
    store = root.store
    if isinstance(store, LocalStore):
        return str(store.root)
    if isinstance(store, FsspecStore):
        return str(store.fs.unstrip_protocol(store.path))
    return _fail(ValueError, f"Cannot derive a path for a {type(store).__name__}; open the dataset from a path or URL.")


@dataclass(frozen=True)
class AnnotationEntry:
    """Inventory record of the authoritative generation of one annotation.

    Attributes:
        species: Species group.
        axis: ``"sequences"`` or ``"tracks"``.
        path: Store-relative path of the generation group.
        n_rows: Rows along the axis at registration.
        sha256: Logical digest at registration.
        produced_by: Component that wrote this generation.
        regrex_version: RegRex version that wrote this generation.
    """

    species: str
    axis: AxisName
    path: str
    n_rows: int
    sha256: str
    produced_by: str
    regrex_version: str

    def to_dict(self) -> dict[str, JSON]:
        """Attr-compatible representation."""
        return {
            "species": self.species,
            "axis": self.axis,
            "path": self.path,
            "n_rows": self.n_rows,
            "sha256": self.sha256,
            "produced_by": self.produced_by,
            "regrex_version": self.regrex_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnnotationEntry:
        """Rebuild an entry; malformed records raise :class:`InvalidAnnotationError`.

        Raises:
            UnsupportedDatasetError: The entry uses the ``regions`` axis of stores written before
                the axis was named ``sequences``.
        """
        if isinstance(data, Mapping) and data.get("axis") == PRE_RELEASE_AXIS:
            _fail(UnsupportedDatasetError, PRE_RELEASE_MESSAGE.format(species=data.get("species")))
        try:
            axis = ann.get_axis(str(data["axis"])).name
            return cls(
                species=str(data["species"]),
                axis=axis,
                path=str(data["path"]),
                n_rows=int(data["n_rows"]),
                sha256=str(data["sha256"]),
                produced_by=str(data["produced_by"]),
                regrex_version=str(data["regrex_version"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            return _fail(InvalidAnnotationError, f"Malformed annotation inventory entry {data!r}: {exc}")

    def identity(self) -> dict[str, object]:
        """Content identity for cache keys, free of filesystem paths."""
        return {"axis": self.axis, "n_rows": self.n_rows, "sha256": self.sha256}


@dataclass(frozen=True)
class AnnotationInventory:
    """Registered annotations of one dataset, at most one entry per ``(species, axis)``."""

    entries: tuple[AnnotationEntry, ...] = ()

    def __post_init__(self) -> None:
        keys = [(e.species, e.axis) for e in self.entries]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            _fail(InvalidAnnotationError, f"Annotation inventory registers {duplicates} more than once.")

    def entry_for(self, species: str, axis: AxisName) -> AnnotationEntry | None:
        """Registered entry, or ``None``."""
        return next((e for e in self.entries if e.species == species and e.axis == axis), None)

    def with_entry(self, entry: AnnotationEntry) -> AnnotationInventory:
        """Copy in which ``entry`` replaces any entry for the same ``(species, axis)``."""
        kept = [e for e in self.entries if (e.species, e.axis) != (entry.species, entry.axis)]
        return AnnotationInventory(tuple(sorted([*kept, entry], key=lambda e: (e.species, e.axis))))

    def to_dict(self) -> dict[str, JSON]:
        """Attr-compatible representation."""
        return {"entries": [e.to_dict() for e in self.entries]}


def read_inventory(root: zarr.Group) -> AnnotationInventory:
    """Annotation inventory of a store root (empty when none is registered yet).

    Raises:
        InvalidAnnotationError: The inventory attr is malformed or has duplicate entries.
    """
    raw = root.attrs.get(INVENTORY_ATTR)
    if raw is None:
        return AnnotationInventory()
    entries = raw.get("entries") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list):
        return _fail(InvalidAnnotationError, f"Malformed {INVENTORY_ATTR!r} attr: expected {{'entries': [...]}}.")
    return AnnotationInventory(tuple(AnnotationEntry.from_dict(cast(Mapping[str, Any], e)) for e in entries))


def species_group(root: zarr.Group, species: str) -> zarr.Group:
    """The species group of an open store root."""
    node = root.get(species)
    if not isinstance(node, zarr.Group):
        return _fail(KeyError, f"Store has no species group {species!r}.")
    return node


def open_store(store_path: str | Path, mode: Literal["r", "a"] = "r") -> zarr.Group:
    """Open a dataset store root, requiring Zarr format 3 and the supported schema and layout.

    Runtime readers and annotation writers share this boundary. Builders and conversion use
    :func:`require_supported_layout` before stamping or upgrading the dataset schema.

    Raises:
        UnsupportedDatasetError: Another physical format or schema version, or a species
            carrying the development ``annotations/regions`` layout (registered or not).
    """
    root = zarr.open_group(str(store_path), mode=mode)
    require_supported_layout(root)
    require_supported_schema(root, str(store_path))
    return root


def require_supported_layout(root: zarr.Group) -> None:
    """Reject unsupported physical formats and annotation layouts without changing the store.

    Does not require a RegRex schema attribute, so builders and the Parquet converter can
    validate the physical store before writing or upgrading that attribute.
    """
    if root.metadata.zarr_format != DATASET_ZARR_FORMAT:
        _fail(
            UnsupportedDatasetError,
            f"RegRex requires Zarr format {DATASET_ZARR_FORMAT}; found format {root.metadata.zarr_format}. "
            "Rebuild into a fresh Zarr format 3 store from the original inputs. "
            "Parquet annotation conversion does not migrate the physical Zarr format.",
        )
    for name in root.group_keys():
        if isinstance(root.get(f"{name}/{ANNOTATIONS_GROUP}/{PRE_RELEASE_AXIS}"), zarr.Group):
            _fail(UnsupportedDatasetError, PRE_RELEASE_MESSAGE.format(species=name))
