"""Registered annotation loading, verification and generation publication.

The inventory names the authoritative generation of every annotation. Publication stages and
verifies all candidates before switching the inventory once, then deletes superseded generations.
A failure before the switch leaves the previous generations authoritative.

Public convenience writes live in :mod:`regrex.data.storage.annotation_access`. Replacing
annotations requires one writer while no process reads the dataset; concurrent writers and
reading while writing are unsupported. The inventory update is a single atomic metadata-object
replacement on local disk and object stores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from regrex.data.storage import annotations as ann
from regrex.data.storage import dataset_store as store
from regrex.data.storage import sequence_integrity, store_arrays
from regrex.data.storage.annotations import (
    PROVENANCE_ATTR,
    AnnotationAxis,
    AxisName,
    InvalidAnnotationError,
    MissingAnnotationError,
)
from regrex.data.storage.dataset_store import DATASET_ZARR_FORMAT, _fail
from regrex.data.storage.validation import invalidate_validation
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

ANNOTATION_CHUNK_ROWS = 65_536
"""Rows per stored chunk. Annotations are read whole, so larger chunks mean fewer objects per read
(which dominates on cloud storage). Not tuned against measured workloads; chunking and sharding of
annotations versus long profiles is follow-up work."""


@dataclass(frozen=True)
class AnnotationStatus:
    """Verification outcome of one registered annotation.

    Attributes:
        entry: The checked entry.
        state: ``"ok"``, ``"missing"`` (registered group absent) or ``"invalid"`` (malformed,
            misaligned, wrong row count or digest mismatch).
        detail: Explanation for non-``"ok"`` states.
    """

    entry: store.AnnotationEntry
    state: Literal["ok", "missing", "invalid"]
    detail: str = ""


def annotation_label(species: str, axis: AxisName) -> str:
    """Prefix used in log and error messages about one annotation."""
    return f"[{species}] {axis} annotation"


def check_store_alignment(ds: xr.Dataset, axis: AnnotationAxis, group: zarr.Group, *, label: str) -> None:
    """Check a validated annotation against a species' signal arrays without writing.

    Sequence rows match ``id (N,)``, ``seq (N, L)`` and ``target (N, output_bins, C)``;
    track rows match ``C``. Reads IDs but only inspects the signal arrays' shapes.

    Raises:
        InvalidAnnotationError: Annotation IDs or row counts do not match the stored arrays.
    """
    n_samples, _output_bins, n_tracks = store_arrays.validate_species_arrays(group, label=label)
    if axis.name == "sequences":
        n_rows = int(ds.sizes[axis.dim])
        if n_samples != n_rows:
            store._fail(InvalidAnnotationError, f"{label}: {n_rows} sequences but core arrays have {n_samples} rows.")
        ann.check_alignment(ds, axis, np.asarray(cast(zarr.Array, group["id"])[:]), label=label)
        return
    if int(ds.sizes[axis.dim]) != n_tracks:
        store._fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} tracks but 'target' has {n_tracks}.")


def _load_checked(root: zarr.Group, entry: store.AnnotationEntry) -> xr.Dataset:
    """Load a registered generation and apply the full verification contract.

    Raises:
        MissingAnnotationError: The registered group is absent.
        InvalidAnnotationError: Malformed, wrong row count, misaligned, or digest mismatch.
    """
    label = annotation_label(entry.species, entry.axis)
    require_present(root, entry)
    axis = ann.get_axis(entry.axis)
    ds = _read_annotation(root.store, entry.path, axis, label=label)
    if int(ds.sizes[axis.dim]) != entry.n_rows:
        store._fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} rows but {entry.n_rows} are registered.")
    group = store.species_group(root, entry.species)
    check_store_alignment(ds, axis, group, label=label)
    if entry.axis == "sequences":
        sequence_integrity._verify_sequence_integrity(ds, group, label=label, required=True)
    digest = ann.annotation_digest(ds, axis)
    if digest.sha256 != entry.sha256:
        store._fail(
            InvalidAnnotationError,
            f"{label}: content changed since registration (digest {entry.sha256[:12]} -> {digest.sha256[:12]}); "
            "re-run the step that wrote it.",
        )
    return ds


def check_entry(root: zarr.Group, entry: store.AnnotationEntry) -> AnnotationStatus:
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

    def __init__(self, root: zarr.Group, entry: store.AnnotationEntry, ds: xr.Dataset | None) -> None:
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
            self._ds = _read_annotation(
                self.root.store, self.entry.path, self.axis, label=annotation_label(self.species, self.axis.name)
            )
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


def require_present(root: zarr.Group, entry: store.AnnotationEntry) -> zarr.Group:
    """The registered generation group, without reading values.

    Raises:
        MissingAnnotationError: The registered group is absent.
    """
    group = root.get(entry.path)
    if not isinstance(group, zarr.Group):
        store._fail(
            MissingAnnotationError,
            f"{annotation_label(entry.species, entry.axis)}: registered generation {entry.path!r} is missing from the store.",
        )
    return group


def variable_names(root: zarr.Group, entry: store.AnnotationEntry) -> tuple[str, ...]:
    """Variable names of a registered annotation, read from group metadata only (no values)."""
    group = require_present(root, entry)
    dim = ann.get_axis(entry.axis).dim
    return tuple(sorted(str(name) for name in group.array_keys() if name != dim))


def resolve(
    store_path: str | Path,
    species: str,
    axis: AxisName,
    *,
    root: zarr.Group | None = None,
    inventory: store.AnnotationInventory | None = None,
    verify: bool = True,
) -> AnnotationRef:
    """Resolve a registered annotation.

    Presence is always checked. With ``verify=True`` the full contract is applied (row count,
    alignment, digest) and the loaded content is kept on the reference.

    Args:
        store_path: Dataset store.
        species: Species group.
        axis: Annotation axis.
        root: Root returned by :func:`regrex.data.storage.dataset_store.open_store`, reused without revalidating
            the store layout.
        inventory: Already-read inventory to reuse.
        verify: Apply the full verification contract.

    Raises:
        UnsupportedDatasetError: Opening the store finds an unsupported format, schema or layout.
        MissingAnnotationError: Not registered, or the registered group is absent.
        InvalidAnnotationError: Verification failed.
    """
    root = root if root is not None else store.open_store(store_path)
    inventory = inventory if inventory is not None else store.read_inventory(root)
    entry = inventory.entry_for(species, axis)
    label = annotation_label(species, axis)
    if entry is None:
        store._fail(MissingAnnotationError, f"{label} is not registered in {store_path}; rebuild the dataset.")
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
    relabel_tracks: bool = False,
    duplicate_sequence_policy: sequence_integrity.DuplicateSequencePolicy | None = None,
) -> store.AnnotationEntry:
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
        relabel_tracks: Allow replacing a registered tracks annotation with a different
            ``track_id`` order (see :func:`publish_many`).
        duplicate_sequence_policy: Persisted duplicate handling for sequence rows. ``auto``
            allows duplicates only at distinct complete genomic coordinates; ``allow`` and
            ``reject`` override it. Valid only for the ``sequences`` axis.

    Returns:
        The registered entry.
    """
    schema = ann.get_axis(axis)
    label = annotation_label(species, axis)
    ds = ann.validate(ds, schema, label=label)
    if provenance is not None:
        ds.attrs[PROVENANCE_ATTR] = dict(provenance)
    if duplicate_sequence_policy is not None:
        if axis != "sequences":
            store._fail(ValueError, "duplicate_sequence_policy is only valid for the sequences annotation.")
        ds.attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR] = duplicate_sequence_policy
    return publish_many(store_path, {(species, axis): ds}, produced_by=produced_by, relabel_tracks=relabel_tracks)[
        (species, axis)
    ]


def _check_track_order_kept(
    registered: xr.Dataset, candidate: xr.Dataset, schema: AnnotationAxis, *, label: str
) -> None:
    """Reject a tracks replacement whose ``track_id`` order differs from the registered one."""
    old = [str(value) for value in registered[schema.dim].values]
    new = [str(value) for value in candidate[schema.dim].values]
    if old != new:
        i = next((i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b), min(len(old), len(new)))
        store._fail(
            InvalidAnnotationError,
            f"{label}: replacing the registered tracks would change the track_id order at position {i} "
            f"({old[i] if i < len(old) else None!r} -> {new[i] if i < len(new) else None!r}) while the "
            "'target' channels stay in place. Keep the registered order, or pass relabel_tracks=True "
            "after rewriting 'target' to the new order.",
        )


def publish_many(
    store_path: str | Path,
    datasets: Mapping[tuple[str, AxisName], xr.Dataset],
    *,
    produced_by: str,
    relabel_tracks: bool = False,
) -> dict[tuple[str, AxisName], store.AnnotationEntry]:
    """Atomically register several annotations after staging and verifying every generation.

    The inventory is switched once, after every candidate passes the same validation and
    read-back checks as :func:`publish`. If staging or verification fails, all prior inventory
    entries and their generations remain authoritative; a retry removes unregistered staged
    generations before writing fresh candidates.

    Replacing a registered tracks annotation must keep its ``track_id`` order: the labels would
    otherwise move while the ``target`` channels stay put. ``relabel_tracks=True`` allows a new
    order, for a ``target`` that was rewritten to match it.

    Raises:
        InvalidAnnotationError: A candidate fails validation or alignment, or would reorder a
            registered tracks annotation without ``relabel_tracks``.
    """
    import regrex

    if not datasets:
        return {}

    prepared: dict[tuple[str, AxisName], tuple[xr.Dataset, AnnotationAxis, str]] = {}
    for (species, axis), candidate in datasets.items():
        schema = ann.get_axis(axis)
        label = annotation_label(species, axis)
        validated = ann.validate(candidate, schema, label=label)
        prepared[(species, axis)] = (validated, schema, label)

    root = store.open_store(store_path, mode="a")
    initial_inventory = store.read_inventory(root)
    previous: dict[tuple[str, AxisName], store.AnnotationEntry | None] = {}
    for key, (candidate, schema, label) in prepared.items():
        species, axis = key
        group = store.species_group(root, species)
        check_store_alignment(candidate, schema, group, label=label)
        if axis == "sequences":
            candidate = sequence_integrity.check_sequence_integrity(candidate, group, label=label)
            prepared[key] = (candidate, schema, label)
        ann.check_metadata_serializable(candidate, label=label)
        previous[key] = initial_inventory.entry_for(species, axis)
        if axis == "tracks" and previous[key] is not None and not relabel_tracks:
            registered = resolve(store_path, species, axis, root=root, inventory=initial_inventory).dataset()
            _check_track_order_kept(registered, candidate, schema, label=label)

    invalidate_validation(root)
    for key in prepared:
        species, axis = key
        group = store.species_group(root, species)
        label = annotation_label(species, axis)
        axis_group = group.require_group(store.ANNOTATIONS_GROUP).require_group(axis)
        for name in list(axis_group.group_keys()):
            stale = f"{species}/{store.ANNOTATIONS_GROUP}/{axis}/{name}"
            if previous[key] is None or stale != previous[key].path:
                logger.info("%s: deleting unregistered generation %s.", label, stale)
                del axis_group[name]

    staged: dict[tuple[str, AxisName], store.AnnotationEntry] = {}
    for key, (candidate, schema, _label) in prepared.items():
        species, axis = key
        path = f"{species}/{store.ANNOTATIONS_GROUP}/{axis}/{uuid4().hex}"
        _write_annotation(candidate, str(store_path), path, schema)
        expected = ann.annotation_digest(candidate, schema)
        entry = store.AnnotationEntry(
            species=species,
            axis=axis,
            path=path,
            n_rows=expected.n_rows,
            sha256=expected.sha256,
            produced_by=produced_by,
            regrex_version=regrex.__version__,
        )
        fresh = zarr.open_group(str(store_path), mode="a")
        _load_checked(fresh, entry)
        staged[key] = entry

    # Build the complete replacement in memory and write the root attr exactly once.
    fresh = zarr.open_group(str(store_path), mode="a")
    updated_inventory = store.read_inventory(fresh)
    for entry in staged.values():
        updated_inventory = updated_inventory.with_entry(entry)
    fresh.attrs[store.INVENTORY_ATTR] = updated_inventory.to_dict()

    for key, entry in staged.items():
        label = prepared[key][2]
        logger.info("%s: registered %s (%d rows).", label, entry.path, entry.n_rows)
        old = previous[key]
        if old is not None and old.path != entry.path and isinstance(fresh.get(old.path), zarr.Group):
            del fresh[old.path]
    return staged


def _write_annotation(ds: xr.Dataset, store: Any, group: str, axis: AnnotationAxis) -> None:
    """Write a validated annotation as a new Zarr group; refuses to overwrite an existing one."""
    n_rows = int(ds.sizes[axis.dim])
    chunks = (max(1, min(n_rows, ANNOTATION_CHUNK_ROWS)),)
    encoding = {str(name): {"chunks": chunks} for name in ds.variables}
    ds.to_zarr(store, group=group, mode="w-", consolidated=False, zarr_format=DATASET_ZARR_FORMAT, encoding=encoding)


def _read_partition_column(
    store_path: str | Path,
    species: str,
    column: str,
    *,
    rows: Sequence[int] | None = None,
) -> pd.Series:
    """Read a split or chromosome column for partition counts, without certifying integrity.

    Only selected values are materialized (Zarr may decode their containing chunks).
    IDs, other annotation variables and DNA are not read. Full readers still use
    ``resolve``; this preview never populates a validation session. Concurrent writes
    remain unsupported, even though observable generation changes are rejected.
    """
    axis = ann.SEQUENCES
    label = annotation_label(species, axis.name)
    ann.check_not_reserved([column], axis, label=label)
    root = store.open_store(store_path)
    entry = store.read_inventory(root).entry_for(species, axis.name)
    if entry is None:
        store._fail(MissingAnnotationError, f"{label} is not registered in {store_path}; rebuild the dataset.")
    group = require_present(root, entry)
    if entry.n_rows < 0:
        store._fail(InvalidAnnotationError, f"{label}: registered row count must be non-negative.")
    selection: np.ndarray | slice = slice(None)
    if rows is not None:
        positions = np.asarray(rows)
        if positions.ndim != 1 or (positions.size and positions.dtype.kind not in "iu"):
            store._fail(ValueError, f"{label}: preview rows must be a one-dimensional sequence of integer positions.")
        if np.any(positions >= entry.n_rows) or np.any(positions < -entry.n_rows):
            store._fail(IndexError, f"{label}: preview row positions are out of bounds for {entry.n_rows} rows.")
        selection = positions.astype(np.intp)
        selection = np.where(selection < 0, selection + entry.n_rows, selection)

    array = group.get(column)
    where = f"{label} {column!r}"
    if not isinstance(array, zarr.Array):
        store._fail(InvalidAnnotationError, f"{where}: requested partition variable is missing or not a Zarr array.")
    if array.shape != (entry.n_rows,) or getattr(array.metadata, "dimension_names", None) != (axis.dim,):
        store._fail(InvalidAnnotationError, f"{where}: expected dimension {axis.dim!r} and shape ({entry.n_rows},).")
    role = ann.ROLE_COORDINATE if column == "chromosome" else ann.ROLE_SPLIT
    if array.attrs.get(ann.ROLE_ATTR) != role:
        store._fail(InvalidAnnotationError, f"{where}: expected role {role!r}, got {array.attrs.get(ann.ROLE_ATTR)!r}.")
    values = ann.normalize_values(where, array.oindex[selection], kind="str")
    ann._check_variable_metadata(label, column, values, array.attrs, axis)
    if column == "chromosome" and any(not value.strip() for value in values):
        store._fail(InvalidAnnotationError, f"{where}: chromosome must be non-empty.")
    # Publication uses a separate handle; do not consult cached root attributes.
    if store.read_inventory(store.open_store(store_path)).entry_for(species, axis.name) != entry:
        store._fail(
            InvalidAnnotationError,
            f"{label}: annotation generation changed during preview; concurrent writes are unsupported. "
            "Retry after the writer has finished.",
        )
    return pd.Series(values, name=column)


def _read_annotation(
    store: Any, group: str, axis: AnnotationAxis, *, label: str, schema_verified: bool = False
) -> xr.Dataset:
    """Load an annotation, validating its schema unless a current proof already covers it.

    Raises:
        InvalidAnnotationError: The stored group is not a valid annotation of this axis.
    """
    try:
        ds = xr.open_zarr(
            store, group=group, consolidated=False, chunks=None, mask_and_scale=False, decode_times=False
        ).load()
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(InvalidAnnotationError, f"{label}: {group!r} is not a readable annotation: {exc}")
    for variable in ds.variables.values():
        # Decoding exposes the storage fill value as an attr; it is not annotation metadata.
        variable.attrs.pop("_FillValue", None)
    if schema_verified:
        # Preserve the schema reader's string representation without repeating value checks.
        return ds.assign({name: ds[name].astype(object) for name in ds.variables if ds[name].dtype.kind in "UT"})
    return ann.validate(ds, axis, label=label)
