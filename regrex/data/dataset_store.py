"""Store contract of a RegRex dataset: schema version, annotation inventory and publication.

A dataset is one Zarr store. Each species group holds ``seq``, ``target`` and ``id`` arrays and
its annotations (see :mod:`regrex.data.annotations`)::

    data.zarr/                      attrs: regrex_dataset_schema_version, regrex_annotations
    └── <species>/
        ├── seq, target, id
        └── annotations/
            ├── regions/<generation>
            └── tracks/<generation>

The inventory (``regrex_annotations`` root attr) names the authoritative generation of every
annotation together with its row count and logical digest. Replacing an annotation writes a new
generation, verifies it, and only then switches the inventory entry to it; a failed write or
verification leaves the previous generation authoritative. The superseded generation is deleted
after the switch.

Replacing annotations is a preparation step run by one writer while no process reads the dataset.
Concurrent writers, or reading while writing, are unsupported. On local disk and object stores
the inventory update is a single atomic metadata-object replacement.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from zarr.core.common import JSON
from zarr.storage import FsspecStore, LocalStore

from regrex.data import annotations as ann
from regrex.data.annotations import (
    PROVENANCE_ATTR,
    ROLE_SPLIT,
    AnnotationAxis,
    AxisName,
    InvalidAnnotationError,
    MissingAnnotationError,
    Role,
    VariableInfo,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DATASET_SCHEMA_VERSION = 2
"""Schema version of the store layout this codebase reads and writes."""

SCHEMA_VERSION_ATTR = "regrex_dataset_schema_version"
"""Root attr holding the store's schema version."""

INVENTORY_ATTR = "regrex_annotations"
"""Root attr holding the annotation inventory."""

ANNOTATIONS_GROUP = "annotations"

CONVERSION_HINT = (
    "Convert datasets with Parquet annotations using `python scripts/convert_parquet_annotations.py "
    "--store <store>`, or rebuild the dataset."
)


class UnsupportedDatasetError(ValueError):
    """The store does not use the dataset schema version this codebase supports."""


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
        UnsupportedDatasetError: The store carries a different schema version.
    """
    version = read_schema_version(root)
    if version is None:
        root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION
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
        axis: ``"regions"`` or ``"tracks"``.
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
        """Rebuild an entry; malformed records raise :class:`InvalidAnnotationError`."""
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


@dataclass(frozen=True)
class AnnotationStatus:
    """Verification outcome of one registered annotation.

    Attributes:
        entry: The checked entry.
        state: ``"ok"``, ``"missing"`` (registered group absent) or ``"invalid"`` (malformed,
            misaligned, wrong row count or digest mismatch).
        detail: Explanation for non-``"ok"`` states.
    """

    entry: AnnotationEntry
    state: Literal["ok", "missing", "invalid"]
    detail: str = ""


def _label(species: str, axis: AxisName) -> str:
    return f"[{species}] {axis} annotation"


def _species_group(root: zarr.Group, species: str) -> zarr.Group:
    node = root.get(species)
    if not isinstance(node, zarr.Group):
        return _fail(KeyError, f"Store has no species group {species!r}.")
    return node


def _check_aligned(ds: xr.Dataset, axis: AnnotationAxis, species_group: zarr.Group, *, label: str) -> None:
    """Regions must match ``<species>/id`` row for row (and ``seq``/``target`` row counts); tracks
    must match ``target``'s track axis."""
    if axis.name == "regions":
        n_rows = int(ds.sizes[axis.dim])
        for name in ("seq", "target"):
            n_array = int(cast(zarr.Array, species_group[name]).shape[0])
            if n_array != n_rows:
                _fail(InvalidAnnotationError, f"{label}: {n_rows} regions but {name!r} has {n_array} rows.")
        ann.check_alignment(ds, axis, np.asarray(cast(zarr.Array, species_group["id"])[:]), label=label)
        return
    n_tracks = int(cast(zarr.Array, species_group["target"]).shape[-1])
    if int(ds.sizes[axis.dim]) != n_tracks:
        _fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} tracks but 'target' has {n_tracks}.")


def _load_checked(root: zarr.Group, entry: AnnotationEntry) -> xr.Dataset:
    """Load a registered generation and apply the full verification contract.

    Raises:
        MissingAnnotationError: The registered group is absent.
        InvalidAnnotationError: Malformed, wrong row count, misaligned, or digest mismatch.
    """
    label = _label(entry.species, entry.axis)
    require_present(root, entry)
    axis = ann.get_axis(entry.axis)
    ds = ann.read(root.store, entry.path, axis, label=label)
    if int(ds.sizes[axis.dim]) != entry.n_rows:
        _fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} rows but {entry.n_rows} are registered.")
    _check_aligned(ds, axis, _species_group(root, entry.species), label=label)
    digest = ann.annotation_digest(ds, axis)
    if digest.sha256 != entry.sha256:
        _fail(
            InvalidAnnotationError,
            f"{label}: content changed since registration (digest {entry.sha256[:12]} -> {digest.sha256[:12]}); "
            "re-run the step that wrote it.",
        )
    return ds


def check_entry(root: zarr.Group, entry: AnnotationEntry) -> AnnotationStatus:
    """Apply the verification contract to one entry and report the outcome instead of raising.

    Only contract violations are reported; I/O failures propagate.
    """
    try:
        _load_checked(root, entry)
    except MissingAnnotationError as exc:
        return AnnotationStatus(entry, "missing", str(exc))
    except InvalidAnnotationError as exc:
        return AnnotationStatus(entry, "invalid", str(exc))
    return AnnotationStatus(entry, "ok")


class AnnotationRef:
    """A resolved, registered annotation. Content is loaded at most once per reference."""

    def __init__(self, root: zarr.Group, entry: AnnotationEntry, ds: xr.Dataset | None) -> None:
        self.root = root
        self.entry = entry
        self.axis = ann.get_axis(entry.axis)
        self.verified = ds is not None
        self._ds = ds

    @property
    def species(self) -> str:
        """Species group."""
        return self.entry.species

    def dataset(self) -> xr.Dataset:
        """The annotation as an in-memory :class:`xarray.Dataset`."""
        if self._ds is None:
            self._ds = ann.read(self.root.store, self.entry.path, self.axis, label=_label(self.species, self.axis.name))
        return self._ds

    def read(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """DataFrame view with the ID column first and a default RangeIndex."""
        return ann.to_frame(self.dataset(), self.axis, columns)

    def identity(self) -> dict[str, object]:
        """Content identity for cache keys.

        A verified reference reuses the registered digest. An unverified one is digested from the
        loaded content and marked ``verified: False``, so a cache never matches changed content.
        """
        if self.verified:
            return self.entry.identity()
        digest = ann.annotation_digest(self.dataset(), self.axis)
        return {"axis": self.axis.name, "n_rows": digest.n_rows, "sha256": digest.sha256, "verified": False}


def require_present(root: zarr.Group, entry: AnnotationEntry) -> zarr.Group:
    """The registered generation group, without reading values.

    Raises:
        MissingAnnotationError: The registered group is absent.
    """
    group = root.get(entry.path)
    if not isinstance(group, zarr.Group):
        _fail(
            MissingAnnotationError,
            f"{_label(entry.species, entry.axis)}: registered generation {entry.path!r} is missing from the store.",
        )
    return group


def variable_names(root: zarr.Group, entry: AnnotationEntry) -> tuple[str, ...]:
    """Variable names of a registered annotation, read from group metadata only (no values)."""
    group = require_present(root, entry)
    dim = ann.get_axis(entry.axis).dim
    return tuple(sorted(str(name) for name in group.array_keys() if name != dim))


def open_store(store_path: str | Path, mode: Literal["r", "a"] = "r") -> zarr.Group:
    """Open a dataset store root and require the supported schema version."""
    root = zarr.open_group(str(store_path), mode=mode)
    require_supported_schema(root, str(store_path))
    return root


def resolve(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    *,
    root: zarr.Group | None = None,
    inventory: AnnotationInventory | None = None,
    verify: bool = True,
) -> AnnotationRef:
    """Resolve a registered annotation.

    Presence is always checked. With ``verify=True`` the full contract is applied (row count,
    alignment, digest) and the loaded content is kept on the reference.

    Args:
        store_path: Dataset store.
        species: Species group.
        axis: Annotation axis.
        root: Already-open store root to reuse.
        inventory: Already-read inventory to reuse.
        verify: Apply the full verification contract.

    Raises:
        UnsupportedDatasetError: The store uses another schema version.
        MissingAnnotationError: Not registered, or the registered group is absent.
        InvalidAnnotationError: Verification failed.
    """
    root = root if root is not None else open_store(store_path)
    inventory = inventory if inventory is not None else read_inventory(root)
    entry = inventory.entry_for(species, axis)
    label = _label(species, axis)
    if entry is None:
        _fail(MissingAnnotationError, f"{label} is not registered in {store_path}; rebuild the dataset.")
    if verify:
        return AnnotationRef(root, entry, _load_checked(root, entry))
    require_present(root, entry)
    return AnnotationRef(root, entry, None)


def publish(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    ds: xr.Dataset,
    *,
    produced_by: str,
    provenance: Mapping[str, Any] | None = None,
) -> AnnotationEntry:
    """Write, verify and register a new generation of an annotation, replacing the previous one.

    Steps: validate and check alignment in memory; delete unregistered generations left by earlier
    failed attempts; write a new generation; read it back through the full verification contract;
    switch the inventory entry to it; delete the superseded generation. A failure before the
    switch leaves the previous generation authoritative, and a retry succeeds.

    Args:
        store_path: Dataset store.
        species: Species group (must hold ``id`` and ``target``).
        axis: Annotation axis.
        ds: The annotation.
        produced_by: Component writing it (recorded in the inventory).
        provenance: JSON mapping stored as the dataset-level provenance attr; when omitted the
            attr already on ``ds`` (if any) is kept.

    Returns:
        The registered entry.
    """
    import regrex

    schema = ann.get_axis(axis)
    label = _label(species, axis)
    ds = ann.validate(ds, schema, label=label)
    if provenance is not None:
        ds.attrs[PROVENANCE_ATTR] = dict(provenance)
    try:
        json.dumps(ds.attrs)
        json.dumps({str(n): ds[n].attrs for n in ds.variables})
    except TypeError as exc:
        _fail(InvalidAnnotationError, f"{label}: attrs must be JSON-serializable: {exc}")

    root = open_store(store_path, mode="a")
    species_group = _species_group(root, species)
    _check_aligned(ds, schema, species_group, label=label)
    previous = read_inventory(root).entry_for(species, axis)

    axis_group = species_group.require_group(ANNOTATIONS_GROUP).require_group(axis)
    for name in list(axis_group.group_keys()):
        stale = f"{species}/{ANNOTATIONS_GROUP}/{axis}/{name}"
        if previous is None or stale != previous.path:
            logger.info("%s: deleting unregistered generation %s.", label, stale)
            del axis_group[name]

    path = f"{species}/{ANNOTATIONS_GROUP}/{axis}/{uuid4().hex}"
    ann.write(ds, str(store_path), path, schema)
    expected = ann.annotation_digest(ds, schema)
    entry = AnnotationEntry(
        species=species,
        axis=axis,
        path=path,
        n_rows=expected.n_rows,
        sha256=expected.sha256,
        produced_by=produced_by,
        regrex_version=regrex.__version__,
    )
    # A fresh handle: a long-lived root would write back stale cached attrs.
    fresh = zarr.open_group(str(store_path), mode="a")
    _load_checked(fresh, entry)
    fresh.attrs[INVENTORY_ATTR] = read_inventory(fresh).with_entry(entry).to_dict()
    logger.info("%s: registered %s (%d rows).", label, path, entry.n_rows)

    if previous is not None and previous.path != path and isinstance(fresh.get(previous.path), zarr.Group):
        del fresh[previous.path]
    return entry


def publish_frame(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    frame: pd.DataFrame,
    *,
    description: str,
    variables: Mapping[str, str | VariableInfo] | None = None,
    produced_by: str,
    provenance: Mapping[str, Any] | None = None,
) -> AnnotationEntry:
    """:func:`publish` a DataFrame holding the axis ID column (``id`` or ``track_id``).

    Args:
        store_path: Dataset store.
        species: Species group.
        axis: Annotation axis.
        frame: One row per axis entry.
        description: One line describing the annotation.
        variables: Per column, its description or a :class:`VariableInfo` (for a role or attrs).
            Coordinates may be omitted; they get canonical descriptions.
        produced_by: Component writing it.
        provenance: JSON mapping describing how it was produced.

    Example:
        >>> publish_frame(store, "human", "regions", frame, description="ATAC peaks, hg38",
        ...               variables={"split": split_info("Chromosome holdout"), "gc": "GC fraction"},
        ...               produced_by="notebook")  # doctest: +SKIP
    """
    schema = ann.get_axis(axis)
    ds = ann.from_frame(frame, schema, label=_label(species, axis), description=description, variables=variables)
    return publish(store_path, species, axis, ds, produced_by=produced_by, provenance=provenance)


@dataclass(frozen=True)
class AnnotationVariable:
    """Values of one annotation variable together with its metadata.

    Attributes:
        values: 1-D values, one per axis entry.
        description: One line saying what the values mean.
        role: Optional role (``"coordinate"`` or ``"split"``).
        attrs: Further JSON-serializable attrs, e.g. method parameters.
    """

    values: Any
    description: str
    role: Role | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)


def set_annotation_variables(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    variables: Mapping[str, AnnotationVariable],
    *,
    produced_by: str,
    overwrite: bool = False,
    annotation_description: str | None = None,
) -> AnnotationEntry:
    """Add (or, with ``overwrite``, replace) variables of an annotation in one publication.

    All other variables, their attrs and the annotation's provenance are kept. A replaced
    variable's attrs are replaced too, so metadata describing the old values does not survive.
    ``produced_by`` is recorded on every written variable. A species without a regions annotation
    gets one, indexed by ``<species>/id`` and described by ``annotation_description``.

    Raises:
        InvalidAnnotationError: A variable already exists and ``overwrite`` is False, or values
            or metadata violate the schema.
        MissingAnnotationError: The annotation does not exist and cannot be created (tracks, or
            no ``annotation_description``).
    """
    schema = ann.get_axis(axis)
    label = _label(species, axis)
    ds = _existing_or_new(store_path, species, schema, annotation_description, label=label)
    ann.check_not_reserved(list(variables), schema, label=label)
    existing = sorted(set(variables) & {str(n) for n in ds.data_vars})
    if existing and not overwrite:
        _fail(
            InvalidAnnotationError,
            f"{label} already has variable(s) {existing}; pass overwrite=True to replace them, or use new names.",
        )
    updated = ds.assign(
        {
            name: (
                schema.dim,
                ann.normalize_values(f"{label} {name!r}", var.values, kind=schema.coordinates.get(name)),
                {
                    **VariableInfo(var.description, role=var.role, attrs=var.attrs).to_attrs(),
                    "produced_by": produced_by,
                },
            )
            for name, var in variables.items()
        }
    )
    return publish(store_path, species, axis, updated, produced_by=produced_by)


def _existing_or_new(
    store_path: str | Path, species: str, schema: AnnotationAxis, description: str | None, *, label: str
) -> xr.Dataset:
    """The registered annotation, or a new, empty regions annotation indexed by ``<species>/id``."""
    root = open_store(store_path)
    entry = read_inventory(root).entry_for(species, schema.name)
    if entry is not None:
        return resolve(store_path, species, schema.name, root=root).dataset()
    if schema.name != "regions":
        _fail(MissingAnnotationError, f"{label} is not registered; publish it with publish_frame (it needs track_id).")
    if description is None:
        _fail(
            MissingAnnotationError,
            f"{label} does not exist yet; pass annotation_description=... to create it from '{species}/id'.",
        )
    ids = np.asarray(cast(zarr.Array, _species_group(root, species)["id"])[:], dtype=object)
    return xr.Dataset(coords={schema.dim: ids}, attrs={ann.DESCRIPTION_ATTR: description})


INTERACTIVE_PRODUCER = "interactive"
"""Default ``produced_by`` for single-variable writes from notebooks and scripts."""


def add_annotation_variable(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    name: str,
    values: Any,
    *,
    description: str,
    role: Role | None = None,
    overwrite: bool = False,
    produced_by: str = INTERACTIVE_PRODUCER,
    annotation_description: str | None = None,
    **attrs: Any,
) -> AnnotationEntry:
    """Add one variable to an annotation (see :func:`set_annotation_variables`).

    Extra keyword arguments are stored as the variable's attrs.

    Example:
        >>> add_annotation_variable(store, "human", "regions", "gc", gc, description="GC fraction")  # doctest: +SKIP
    """
    variable = AnnotationVariable(values, description, role=role, attrs=attrs)
    return set_annotation_variables(
        store_path,
        species,
        axis,
        {name: variable},
        produced_by=produced_by,
        overwrite=overwrite,
        annotation_description=annotation_description,
    )


def add_split(
    store_path: str | Path,
    species: str,
    name: str,
    values: Any,
    *,
    description: str,
    overwrite: bool = False,
    produced_by: str = INTERACTIVE_PRODUCER,
    annotation_description: str | None = None,
    **attrs: Any,
) -> AnnotationEntry:
    """Add a split scheme (role ``split``) to a species' regions annotation.

    Values must be ``train``, ``val``, ``test`` or ``unassigned``. Select the scheme for training
    with ``split_config: {method: annotation, column: <name>}``.

    Example:
        >>> add_split(store, "human", "fold_0", folds, description="Orthology split, seed 0")  # doctest: +SKIP
    """
    return add_annotation_variable(
        store_path,
        species,
        "regions",
        name,
        values,
        description=description,
        role=ROLE_SPLIT,
        overwrite=overwrite,
        produced_by=produced_by,
        annotation_description=annotation_description,
        **attrs,
    )
