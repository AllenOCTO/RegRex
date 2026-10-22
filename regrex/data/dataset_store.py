"""Store contract of a RegRex dataset: schema version, annotation inventory and publication.

A dataset is one Zarr store. Each species group holds ``seq``, ``target`` and ``id`` arrays and
its annotations (see :mod:`regrex.data.annotations`)::

    data.zarr/                      attrs: regrex_dataset_schema_version, regrex_annotations
    └── <species>/
        ├── seq, target, id
        └── annotations/
            ├── sequences/<generation>
            └── tracks/<generation>

The inventory (``regrex_annotations`` root attr) names the authoritative generation of every
annotation together with its row count and logical digest. Replacing an annotation writes a new
generation, verifies it, and only then switches the inventory entry to it; a failed write or
verification leaves the previous generation authoritative. The superseded generation is deleted
after the switch.

Public write operations (``add_split``, ``publish_frame``, ...) live in
:mod:`regrex.data.annotation_access`; every one of them ends in :func:`publish` or
:func:`publish_many`.

Replacing annotations is a preparation step run by one writer while no process reads the dataset.
Concurrent writers, or reading while writing, are unsupported. On local disk and object stores
the inventory update is a single atomic metadata-object replacement.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, NoReturn, cast
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
import zarr
from zarr.core.common import JSON
from zarr.storage import FsspecStore, LocalStore

from regrex.data import annotations as ann
from regrex.data.annotations import (
    PROVENANCE_ATTR,
    AnnotationAxis,
    AxisName,
    InvalidAnnotationError,
    MissingAnnotationError,
)
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES, PADDING_INDEX, one_hot_to_indices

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


ANNOTATION_CHUNK_ROWS = 65_536
"""Rows per stored chunk. Annotations are read whole, so larger chunks mean fewer objects per read
(which dominates on cloud storage). Not tuned against measured workloads; chunking and sharding of
annotations versus long profiles is follow-up work."""

SEQUENCE_HASH_VARIABLE = "seq_sha256"
"""Per-row SHA-256 of the canonical serialization of the stored ``seq`` row."""

DUPLICATE_SEQUENCE_POLICY_ATTR = ann.DUPLICATE_SEQUENCE_POLICY_ATTR
"""Sequence-annotation attr controlling duplicate stored-sequence handling."""

DuplicateSequencePolicy = Literal["auto", "allow", "reject"]
_DUPLICATE_SEQUENCE_POLICIES = frozenset({"auto", "allow", "reject"})
_SEQUENCE_HASH_TAG = b"regrex-sequence-sha256-v1\0"
SEQUENCE_HASH_BATCH_BYTES = 64 * 1024 * 1024
"""Maximum uncompressed sequence bytes read in one hash batch."""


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


def annotation_label(species: str, axis: AxisName) -> str:
    """Prefix used in log and error messages about one annotation."""
    return f"[{species}] {axis} annotation"


def species_group(root: zarr.Group, species: str) -> zarr.Group:
    """The species group of an open store root."""
    node = root.get(species)
    if not isinstance(node, zarr.Group):
        return _fail(KeyError, f"Store has no species group {species!r}.")
    return node


def validate_species_arrays(group: zarr.Group, *, label: str) -> tuple[int, int, int]:
    """Validate one species' core arrays using metadata only.

    The accepted sequence representations are integer indices ``(N, L)`` and channels-last
    one-hot values ``(N, L, 4)``. Targets use ``(N, output_bins, C)`` and IDs use ``(N,)``.

    Returns:
        ``(N, output_bins, C)`` from the validated target shape.

    Raises:
        InvalidAnnotationError: A core node is missing, is not an array, has an invalid shape or
            dtype, or the arrays disagree on ``N``.
    """
    seq, target, ids = (_species_array(group, name, label=label) for name in ("seq", "target", "id"))
    seq_shape = tuple(int(value) for value in seq.shape)
    target_shape = tuple(int(value) for value in target.shape)
    id_shape = tuple(int(value) for value in ids.shape)

    if len(id_shape) != 1:
        _fail(InvalidAnnotationError, f"{label} 'id' must have shape (N,); got {id_shape}.")
    if len(target_shape) != 3:
        _fail(
            InvalidAnnotationError,
            f"{label} 'target' must have shape (N, output_bins, C); got {target_shape}.",
        )
    seq_dtype = np.dtype(seq.dtype)
    integer_indices = len(seq_shape) == 2 and np.issubdtype(seq_dtype, np.integer)
    onehot_dtype = np.issubdtype(seq_dtype, np.floating)
    channels_last_onehot = len(seq_shape) == 3 and seq_shape[-1] == NUM_BASES and onehot_dtype
    if not (integer_indices or channels_last_onehot):
        _fail(
            InvalidAnnotationError,
            f"{label} 'seq' must be integer (N, L) or floating-point one-hot (N, L, {NUM_BASES}); "
            f"got shape {seq_shape} and dtype {seq.dtype}.",
        )

    n_rows = {"seq": seq_shape[0], "target": target_shape[0], "id": id_shape[0]}
    if len(set(n_rows.values())) != 1:
        detail = ", ".join(f"{name!r} has {count} rows" for name, count in n_rows.items())
        _fail(InvalidAnnotationError, f"{label} core arrays disagree on N: {detail}.")
    return target_shape


Rows = npt.NDArray[np.intp] | slice
"""Stored positions to read along one axis: an index array in read order, or ``slice(None)`` for all."""


def stored_shift_pad(seq: zarr.Array, *, label: str) -> int:
    """The validated ``shift_pad`` flank stored on each side of the model-input window.

    Stores built before stochastic shift lack the attr; their stored window is exactly the
    model input, so absence means ``0``.

    Raises:
        InvalidAnnotationError: ``shift_pad`` is not a non-negative integer leaving a positive length.
    """
    width = int(seq.shape[1])
    shift_pad = seq.attrs.get("shift_pad", 0)
    if isinstance(shift_pad, bool) or not isinstance(shift_pad, int) or shift_pad < 0 or width - 2 * shift_pad < 1:
        _fail(
            InvalidAnnotationError,
            f"{label} 'seq' attr shift_pad={shift_pad!r} must be a non-negative integer leaving a positive "
            f"input length for stored width {width}; rebuild the dataset.",
        )
    return shift_pad


def model_input_length(seq: zarr.Array, *, label: str) -> int:
    """Model-input length ``L``: stored ``seq`` width minus the ``shift_pad`` flank on each side."""
    return int(seq.shape[1]) - 2 * stored_shift_pad(seq, label=label)


def _species_array(group: zarr.Group, name: str, *, label: str) -> zarr.Array:
    node = group.get(name)
    if not isinstance(node, zarr.Array):
        found = "missing" if node is None else type(node).__name__
        _fail(InvalidAnnotationError, f"{label} {name!r} must be a Zarr array; found {found}.")
    return node


def _n_selected(rows: Rows, size: int) -> int:
    return len(range(size)[rows]) if isinstance(rows, slice) else len(rows)


def read_seq(group: zarr.Group, rows: Rows, *, label: str) -> npt.NDArray[np.int64]:
    """Read the model-input window of the selected ``seq`` rows as canonical integer DNA ``(B, L)``.

    Only the selected rows and the window inside the ``shift_pad`` flanks are read. Integer and
    one-hot storage both decode to ``int64``, keeping N and padding. The estimated peak array
    allocation is checked against available memory before materializing values.

    Raises:
        InvalidAnnotationError: ``seq`` is missing or its ``shift_pad`` is invalid.
        MemoryError: The estimated array allocation exceeds detected available memory.
    """
    seq = _species_array(group, "seq", label=label)
    shift_pad = stored_shift_pad(seq, label=label)
    input_length = int(seq.shape[1]) - 2 * shift_pad
    n_rows = _n_selected(rows, int(seq.shape[0]))
    dtype = np.dtype(seq.dtype)
    index_itemsize = np.dtype(np.int64).itemsize
    if seq.ndim == 3:
        # one_hot_to_indices retains two masks, argmax, and both nested np.where results.
        bytes_per_base = NUM_BASES * dtype.itemsize + 2 * np.dtype(bool).itemsize + 3 * index_itemsize
    else:
        # astype(copy=False) reuses native int64 storage; other dtypes need a second array.
        bytes_per_base = dtype.itemsize + (0 if dtype == np.dtype(np.int64) else index_itemsize)
    require_memory(
        n_rows * input_length * bytes_per_base,
        what=f"{label} reading 'seq' as {n_rows} x {input_length} int64",
        remedy="select fewer sequences or read them in batches",
    )
    window = (rows, slice(shift_pad, shift_pad + input_length)) + (slice(None),) * (seq.ndim - 2)
    values = np.asarray(seq.oindex[window])
    indices = one_hot_to_indices(values) if values.ndim == 3 else values.astype(np.int64, copy=False)
    assert indices.shape == (n_rows, input_length), indices.shape
    return indices


_TARGET_PREFIX = "target__"


def is_target_array_name(name: object) -> bool:
    """Whether ``name`` is ``"target"`` or a non-empty ``"target__<name>"``."""
    return isinstance(name, str) and (
        name == "target" or (name.startswith(_TARGET_PREFIX) and len(name) > len(_TARGET_PREFIX))
    )


def target_array_names(group: zarr.Group) -> tuple[str, ...]:
    """Sorted names of the stored target arrays (see :func:`is_target_array_name`), from metadata only."""
    return tuple(name for name in sorted(group.array_keys()) if is_target_array_name(name))


def target_array(group: zarr.Group, name: str, *, label: str) -> zarr.Array:
    """The stored target array ``name``, checked from metadata to align with ``target`` on ``N`` and ``C``.

    ``name`` may have its own ``output_bins``; axes are never remapped or broadcast.

    Raises:
        KeyError: ``name`` is not a stored target array.
        ValueError: ``name`` is not aligned with ``target`` on ``N`` and ``C``.
    """
    available = target_array_names(group)
    if name not in available:
        _fail(KeyError, f"{label} target array {name!r} is not stored; available: {list(available)}.")
    target = _species_array(group, name, label=label)
    reference = tuple(int(size) for size in _species_array(group, "target", label=label).shape)
    shape = tuple(int(size) for size in target.shape)
    if len(shape) != 3 or shape[0] != reference[0] or shape[2] != reference[2]:
        _fail(
            ValueError,
            f"{label} target array {name!r} has shape {shape}; it needs "
            f"(N={reference[0]}, output_bins, C={reference[2]}) aligned with 'target'.",
        )
    return target


def read_target(group: zarr.Group, name: str, rows: Rows, tracks: Rows, *, label: str) -> npt.NDArray[np.generic]:
    """Read ``(B, output_bins, C)`` values of target array ``name`` for the selected rows and tracks.

    ``name`` may have its own ``output_bins`` but must match ``target`` on ``N`` and ``C``; axes are
    never remapped or broadcast. The stored dtype is kept, and the result's size is checked against
    available memory before anything is read. Materialization records are not consulted here; see
    :func:`regrex.data.target_storage.verify_materialization`.

    Raises:
        KeyError: ``name`` is not a stored target array.
        ValueError: ``name`` is not aligned with ``target`` on ``N`` and ``C``.
        MemoryError: The estimated array allocation exceeds detected available memory.
    """
    target = target_array(group, name, label=label)
    shape = tuple(int(size) for size in target.shape)
    n_rows, n_tracks = _n_selected(rows, shape[0]), _n_selected(tracks, shape[2])
    require_memory(
        n_rows * shape[1] * n_tracks * np.dtype(target.dtype).itemsize,
        what=f"{label} reading {name!r} as {n_rows} x {shape[1]} x {n_tracks} {target.dtype}",
        remedy="select fewer sequences or tracks, or read them in batches",
    )
    return np.asarray(target.oindex[rows, :, tracks])


_CANONICAL_DNA = np.array(sorted({*NUC_TO_IDX.values(), PADDING_INDEX}), dtype=np.int8)


def validate_sequence_input(
    seq: npt.NDArray[np.generic],
    *,
    ids: Sequence[str],
    label: str,
) -> int:
    """Validate canonical integer DNA ``(N, L)`` and ID count without writing; return N."""
    if seq.dtype.kind not in "iu":
        _fail(
            TypeError,
            f"{label} seq must hold canonical integer DNA (A=0, C=1, G=2, T=3, N=4, padding=-1); "
            f"got dtype {seq.dtype}. One-hot or float DNA is not converted.",
        )
    if seq.ndim != 2 or seq.shape[1] == 0:
        _fail(ValueError, f"{label} seq must have shape (N, L) with L > 0; got {seq.shape}.")
    invalid = np.argwhere(~np.isin(seq, _CANONICAL_DNA))
    if invalid.size:
        row, column = (int(i) for i in invalid[0])
        _fail(
            ValueError,
            f"{label} seq[{row}, {column}] = {seq[row, column]} is not a canonical index "
            f"{_CANONICAL_DNA.tolist()} ({len(invalid)} invalid value(s)).",
        )
    n_rows = int(seq.shape[0])
    if len(ids) != n_rows:
        _fail(ValueError, f"{label} {len(ids)} sequence IDs for seq with N={n_rows} rows.")
    return n_rows


def _validate_target_input(
    name: str,
    array: npt.NDArray[np.generic],
    *,
    n_rows: int,
    n_tracks: int | None,
    label: str,
) -> None:
    if array.dtype.kind not in "iuf":
        _fail(TypeError, f"{label} target {name!r} must be integer or float; got dtype {array.dtype}.")
    if array.ndim != 3 or array.shape[0] != n_rows or (n_tracks is not None and array.shape[2] != n_tracks):
        _fail(
            ValueError,
            f"{label} target {name!r} has shape {array.shape}; it needs (N={n_rows}, output_bins, C) with "
            "the same C as 'target'. Axes are never remapped or broadcast.",
        )


def validate_target_inputs(
    targets: Mapping[str, npt.NDArray[np.generic]],
    *,
    n_rows: int,
    label: str,
) -> int:
    """Validate named targets ``(N, output_bins, C)`` without writing; return C."""
    names = list(targets)
    bad_names = [name for name in names if not is_target_array_name(name)]
    if bad_names or "target" not in names:
        _fail(
            ValueError,
            f"{label} target arrays are named 'target' (required) or '{_TARGET_PREFIX}<name>'; got {names}.",
        )
    primary = targets["target"]
    _validate_target_input("target", primary, n_rows=n_rows, n_tracks=None, label=label)
    n_tracks = int(primary.shape[2])
    for name, array in targets.items():
        if name != "target":
            _validate_target_input(name, array, n_rows=n_rows, n_tracks=n_tracks, label=label)
    return n_tracks


def write_species_arrays(
    store_path: str | Path,
    species: str,
    *,
    seq: npt.NDArray[np.generic],
    targets: Mapping[str, npt.NDArray[np.generic]],
    ids: Sequence[str],
    array_attrs: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Create one new species group's core arrays, stamping the current schema on a new store.

    DNA is stored as ``int8`` canonical indices ``(N, L)``; targets keep their dtype. Annotations
    are published separately (:func:`publish`). Run as the only writer while no process reads
    the store.

    Args:
        store_path: Dataset store; created when absent.
        species: New species group name.
        seq: Canonical integer DNA (A=0, C=1, G=2, T=3, N=4, padding=-1), shape ``(N, L)``.
        targets: Arrays named ``target`` (required) or ``target__<name>``, each integer or float
            with shape ``(N, output_bins, C)`` and the same ``C``; ``output_bins`` may differ.
        ids: The ``N`` sequence IDs, in row order.
        array_attrs: Attrs to set per array name (``"seq"`` or a target name), for example the
            ``shift_pad`` flank that marks the model-input window inside a wider stored row. The
            ``seq`` attrs are validated as the loader reads them (:func:`stored_shift_pad`).

    Raises:
        TypeError: ``seq`` is not integer, or a target is not integer or float.
        ValueError: ``species`` already exists, a shape, name or DNA value is invalid, or
            ``array_attrs`` names an array that is not written.
        InvalidAnnotationError: The ``seq`` attrs declare an invalid ``shift_pad``.
    """
    label = f"[{species}]"
    n_rows = validate_sequence_input(seq, ids=ids, label=label)
    validate_target_inputs(targets, n_rows=n_rows, label=label)
    attrs = {name: dict(values) for name, values in (array_attrs or {}).items()}
    unknown = sorted(set(attrs) - {"seq", *targets})
    if unknown:
        _fail(ValueError, f"{label} array_attrs name arrays that are not written: {unknown}.")

    root = zarr.open_group(str(store_path), mode="a")
    stamp_schema_version(root)
    if species in root:
        _fail(ValueError, f"{label} species group already exists in {store_path}; refusing to overwrite it.")
    group = root.create_group(species)
    seq_array = group.create_array("seq", data=seq.astype(np.int8, copy=False))
    seq_array.attrs.update(attrs.get("seq", {}))
    stored_shift_pad(seq_array, label=label)
    for name, array in sorted(targets.items()):
        group.create_array(name, data=array).attrs.update(attrs.get(name, {}))
    stored_ids = group.create_array("id", shape=(n_rows,), dtype=str)
    stored_ids[:] = np.asarray(list(ids), dtype=object)
    validate_species_arrays(group, label=label)


def check_store_alignment(ds: xr.Dataset, axis: AnnotationAxis, group: zarr.Group, *, label: str) -> None:
    """Check a validated annotation against a species' signal arrays without writing.

    Sequence rows match ``id (N,)``, ``seq (N, L)`` and ``target (N, output_bins, C)``;
    track rows match ``C``. Reads IDs but only inspects the signal arrays' shapes.

    Raises:
        InvalidAnnotationError: Annotation IDs or row counts do not match the stored arrays.
    """
    n_samples, _output_bins, n_tracks = validate_species_arrays(group, label=label)
    if axis.name == "sequences":
        n_rows = int(ds.sizes[axis.dim])
        if n_samples != n_rows:
            _fail(InvalidAnnotationError, f"{label}: {n_rows} sequences but core arrays have {n_samples} rows.")
        ann.check_alignment(ds, axis, np.asarray(cast(zarr.Array, group["id"])[:]), label=label)
        return
    if int(ds.sizes[axis.dim]) != n_tracks:
        _fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} tracks but 'target' has {n_tracks}.")


def _stored_sequence_hashes(group: zarr.Group, *, label: str) -> np.ndarray:
    """Return one deterministic SHA-256 digest per stored sequence row.

    The serialization is a version tag, little-endian NumPy dtype string, row shape, and
    C-contiguous little-endian row bytes. Reading is chunked by rows, avoiding a full ``seq``
    array load for large stores. Batches retain storage-row locality where possible and are
    capped at :data:`SEQUENCE_HASH_BATCH_BYTES` of uncompressed sequence data.
    """
    sequence = cast(zarr.Array, group["seq"])
    n_rows = int(sequence.shape[0])
    row_shape = tuple(int(size) for size in sequence.shape[1:])
    dtype = np.dtype(sequence.dtype).newbyteorder("<")
    header = _SEQUENCE_HASH_TAG + f"{dtype.str}\0{','.join(map(str, row_shape))}\0".encode()
    row_bytes = max(1, int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize)
    storage_chunk_rows = int(sequence.chunks[0])
    batch_rows = max(1, min(storage_chunk_rows, SEQUENCE_HASH_BATCH_BYTES // row_bytes))
    hashes = np.empty(n_rows, dtype="<U64")
    for start in range(0, n_rows, batch_rows):
        stop = min(start + batch_rows, n_rows)
        values = np.asarray(sequence[start:stop], dtype=dtype)
        for index, row in enumerate(values, start=start):
            hasher = hashlib.sha256(header)
            hasher.update(np.ascontiguousarray(row).tobytes())
            hashes[index] = hasher.hexdigest()
    if hashes.size != n_rows:
        _fail(InvalidAnnotationError, f"{label}: could not hash every stored sequence row.")
    return hashes


def _duplicate_sequence_policy(ds: xr.Dataset, *, label: str, required: bool) -> DuplicateSequencePolicy:
    """Read and validate a sequence annotation's persisted duplicate policy."""
    policy = ds.attrs.get(DUPLICATE_SEQUENCE_POLICY_ATTR)
    if policy is None and not required:
        return "auto"
    if not isinstance(policy, str) or policy not in _DUPLICATE_SEQUENCE_POLICIES:
        suffix = (
            " Republish the sequences annotation through publish_frame() to add hashes and a policy."
            if required and policy is None
            else ""
        )
        _fail(
            InvalidAnnotationError,
            f"{label}: {DUPLICATE_SEQUENCE_POLICY_ATTR!r} must be one of "
            f"{sorted(_DUPLICATE_SEQUENCE_POLICIES)}; got {policy!r}.{suffix}",
        )
    return cast(DuplicateSequencePolicy, policy)


def _verify_sequence_integrity(
    ds: xr.Dataset,
    group: zarr.Group,
    *,
    label: str,
    required: bool,
    expected_hashes: np.ndarray | None = None,
) -> None:
    """Verify generated hashes and apply the coordinate-aware duplicate policy."""
    if SEQUENCE_HASH_VARIABLE not in ds.data_vars:
        if required:
            _fail(
                InvalidAnnotationError,
                f"{label}: missing required {SEQUENCE_HASH_VARIABLE!r}. Republish the sequences annotation "
                "from its original source with publish_frame() so RegRex can derive hashes from stored seq.",
            )
        return
    hashes = np.asarray(ds[SEQUENCE_HASH_VARIABLE].values, dtype=object)
    expected = _stored_sequence_hashes(group, label=label) if expected_hashes is None else expected_hashes
    mismatches = np.flatnonzero(hashes != expected)
    if mismatches.size:
        index = int(mismatches[0])
        identifier = str(ds[ann.SEQUENCES.dim].values[index])
        _fail(
            InvalidAnnotationError,
            f"{label}: {SEQUENCE_HASH_VARIABLE!r} does not match stored seq at row {index} "
            f"(id {identifier!r}; {mismatches.size} mismatch(es)). Republish the annotation after changing seq.",
        )
    policy = _duplicate_sequence_policy(ds, label=label, required=required)
    if policy == "allow":
        return
    ids = np.asarray(ds[ann.SEQUENCES.dim].values, dtype=object)
    seen: dict[str, list[str]] = {}
    for identifier, digest in zip(ids, hashes, strict=True):
        seen.setdefault(str(digest), []).append(str(identifier))
    if policy == "reject":
        conflicts = next((identifiers for identifiers in seen.values() if len(identifiers) > 1), None)
        if conflicts is None:
            return
        _fail(
            InvalidAnnotationError,
            f"{label}: duplicate stored sequence for IDs {conflicts!r} under policy='reject'. "
            "Use duplicate_sequence_policy='auto' for distinct genomic loci, or 'allow' for intentional duplicates.",
        )
    coordinates = ann.SEQUENCES.coordinates
    if not all(name in ds.data_vars for name in coordinates):
        conflicts = next((identifiers for identifiers in seen.values() if len(identifiers) > 1), None)
        if conflicts is None:
            return
        _fail(
            InvalidAnnotationError,
            f"{label}: duplicate stored sequence for IDs {conflicts!r} under policy='auto' without complete "
            "genomic coordinates. Use duplicate_sequence_policy='allow' for intentional non-genomic replicates.",
        )
    genomic_locations: dict[str, dict[tuple[str, int, int], list[str]]] = {}
    for index, (identifier, digest) in enumerate(zip(ids, hashes, strict=True)):
        location = (
            str(ds["chromosome"].values[index]),
            int(ds["start"].values[index]),
            int(ds["end"].values[index]),
        )
        genomic_locations.setdefault(str(digest), {}).setdefault(location, []).append(str(identifier))
    conflict = next(
        (
            (location, identifiers)
            for locations in genomic_locations.values()
            for location, identifiers in locations.items()
            if len(identifiers) > 1
        ),
        None,
    )
    if conflict is not None:
        location, conflict_ids = conflict
        _fail(
            InvalidAnnotationError,
            f"{label}: duplicate stored sequence for IDs {conflict_ids!r} at the same genomic coordinate "
            f"{location!r} under policy='auto'. Use duplicate_sequence_policy='allow' only for intentional duplicates.",
        )


def check_sequence_integrity(ds: xr.Dataset, group: zarr.Group, *, label: str) -> xr.Dataset:
    """Return a validated sequence annotation after a read-only integrity check.

    Hashes are derived from the stored ``seq`` array, the default duplicate policy is persisted in
    memory, and the same duplicate rules used during registered reads are applied. The store is not
    modified.
    """
    attrs = dict(ds.attrs)
    _duplicate_sequence_policy(ds, label=label, required=False)
    attrs.setdefault(DUPLICATE_SEQUENCE_POLICY_ATTR, "auto")
    hashes = _stored_sequence_hashes(group, label=label)
    prepared = ds.assign(
        {
            SEQUENCE_HASH_VARIABLE: (
                ann.SEQUENCES.dim,
                hashes,
                {ann.DESCRIPTION_ATTR: "SHA-256 of the canonical serialization of the stored sequence row."},
            )
        }
    ).assign_attrs(attrs)
    prepared = ann.validate(prepared, ann.SEQUENCES, label=label)
    _verify_sequence_integrity(prepared, group, label=label, required=True, expected_hashes=hashes)
    return prepared


def _load_checked(root: zarr.Group, entry: AnnotationEntry) -> xr.Dataset:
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
        _fail(InvalidAnnotationError, f"{label}: {ds.sizes[axis.dim]} rows but {entry.n_rows} are registered.")
    group = species_group(root, entry.species)
    check_store_alignment(ds, axis, group, label=label)
    if entry.axis == "sequences":
        _verify_sequence_integrity(ds, group, label=label, required=True)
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


@dataclass(frozen=True)
class ValidationReport:
    """Work and outcomes for one setup operation, not a reusable integrity certificate.

    ``statuses`` records full checks only, never presence-only reads. ``completed``
    means setup succeeded, not that an unverified setup performed full checks.
    """

    store_path: str
    statuses: tuple[AnnotationStatus, ...]
    cache_hits: int
    elapsed_seconds: float
    completed: bool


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


class ValidationSession:
    """Share verified annotations within one setup, with exclusive read access assumed.

    Fresh handles detect inventory and array-metadata changes; they cannot detect arbitrary
    in-place chunk writes. Concurrent writers are unsupported. Never retain this session
    for another setup or send it to workers; datasets retain only resolved references.
    """

    def __init__(self, store_path: str, species: Sequence[str]) -> None:
        self.store_path = store_path
        self.root = open_store(store_path)
        self.inventory = read_inventory(self.root)
        self._species = tuple(species)
        self._metadata = self._snapshot(self.root)
        self._refs: dict[tuple[str, AxisName, bool], AnnotationRef] = {}
        self._statuses: list[AnnotationStatus] = []
        self._cache_hits = 0
        self._started = perf_counter()
        self._elapsed: float | None = None
        self._active = True
        self._completed = False

    def _snapshot(self, root: zarr.Group) -> dict[str, object]:
        snapshot: dict[str, object] = {}
        for name in self._species:
            group = species_group(root, name)
            snapshot[name] = {
                "attrs": dict(group.attrs),
                "arrays": {key: array.metadata.to_dict() for key, array in group.arrays()},
            }
        return snapshot

    def assert_current(self) -> None:
        """Fail on observable changes rather than mixing annotation generations."""
        if not self._active:
            _fail(RuntimeError, "Validation session is closed; start a fresh setup.")
        fresh = open_store(self.store_path)
        if read_inventory(fresh) != self.inventory or self._snapshot(fresh) != self._metadata:
            self.close()
            _fail(InvalidAnnotationError, f"{self.store_path}: dataset changed during setup; retry without writers.")
        for entry in self.inventory.entries:
            if entry.species in self._species:
                require_present(fresh, entry)

    def resolve(self, species: str, axis: AxisName, *, verify: bool = True) -> AnnotationRef:
        """Resolve through the existing full validator, reusing only this operation's successes."""
        self.assert_current()
        if species not in self._species:
            _fail(ValueError, f"Species {species!r} is outside this validation session.")
        key = (species, axis, verify)
        if key in self._refs:
            self._cache_hits += 1
            return self._refs[key]
        entry = self.inventory.entry_for(species, axis)
        try:
            ref = resolve(self.store_path, species, axis, root=self.root, inventory=self.inventory, verify=verify)
        except (MissingAnnotationError, InvalidAnnotationError) as exc:
            if verify and entry is not None:
                state: Literal["missing", "invalid"] = (
                    "missing" if isinstance(exc, MissingAnnotationError) else "invalid"
                )
                self._statuses.append(AnnotationStatus(entry, state, str(exc)))
            self.close()
            raise
        except Exception:
            self.close()
            raise
        self.assert_current()
        if verify:
            self._statuses.append(AnnotationStatus(ref.entry, "ok"))
        self._refs[key] = ref
        return ref

    def finish(self) -> None:
        """Check the final generation boundary before publishing constructed datasets."""
        self.assert_current()
        self._completed = True
        self.close()

    def close(self) -> None:
        """Drop reusable results, including after any setup failure."""
        self._refs.clear()
        self._active = False
        if self._elapsed is None:
            self._elapsed = perf_counter() - self._started

    @property
    def report(self) -> ValidationReport:
        """An immutable summary with no array handles or reusable verification state."""
        return ValidationReport(
            self.store_path,
            tuple(self._statuses),
            self._cache_hits,
            self._elapsed if self._elapsed is not None else perf_counter() - self._started,
            self._completed,
        )


def require_present(root: zarr.Group, entry: AnnotationEntry) -> zarr.Group:
    """The registered generation group, without reading values.

    Raises:
        MissingAnnotationError: The registered group is absent.
    """
    group = root.get(entry.path)
    if not isinstance(group, zarr.Group):
        _fail(
            MissingAnnotationError,
            f"{annotation_label(entry.species, entry.axis)}: registered generation {entry.path!r} is missing from the store.",
        )
    return group


def variable_names(root: zarr.Group, entry: AnnotationEntry) -> tuple[str, ...]:
    """Variable names of a registered annotation, read from group metadata only (no values)."""
    group = require_present(root, entry)
    dim = ann.get_axis(entry.axis).dim
    return tuple(sorted(str(name) for name in group.array_keys() if name != dim))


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
        root: Root returned by :func:`open_store`, reused without revalidating the store layout.
        inventory: Already-read inventory to reuse.
        verify: Apply the full verification contract.

    Raises:
        UnsupportedDatasetError: Opening the store finds an unsupported format, schema or layout.
        MissingAnnotationError: Not registered, or the registered group is absent.
        InvalidAnnotationError: Verification failed.
    """
    root = root if root is not None else open_store(store_path)
    inventory = inventory if inventory is not None else read_inventory(root)
    entry = inventory.entry_for(species, axis)
    label = annotation_label(species, axis)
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
    relabel_tracks: bool = False,
    duplicate_sequence_policy: DuplicateSequencePolicy | None = None,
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
            _fail(ValueError, "duplicate_sequence_policy is only valid for the sequences annotation.")
        ds.attrs[DUPLICATE_SEQUENCE_POLICY_ATTR] = duplicate_sequence_policy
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
        _fail(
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
) -> dict[tuple[str, AxisName], AnnotationEntry]:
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

    root = open_store(store_path, mode="a")
    initial_inventory = read_inventory(root)
    previous: dict[tuple[str, AxisName], AnnotationEntry | None] = {}
    for key, (candidate, schema, label) in prepared.items():
        species, axis = key
        group = species_group(root, species)
        check_store_alignment(candidate, schema, group, label=label)
        if axis == "sequences":
            candidate = check_sequence_integrity(candidate, group, label=label)
            prepared[key] = (candidate, schema, label)
        ann.check_metadata_serializable(candidate, label=label)
        previous[key] = initial_inventory.entry_for(species, axis)
        if axis == "tracks" and previous[key] is not None and not relabel_tracks:
            registered = resolve(store_path, species, axis, root=root, inventory=initial_inventory).dataset()
            _check_track_order_kept(registered, candidate, schema, label=label)

        axis_group = group.require_group(ANNOTATIONS_GROUP).require_group(axis)
        for name in list(axis_group.group_keys()):
            stale = f"{species}/{ANNOTATIONS_GROUP}/{axis}/{name}"
            if previous[key] is None or stale != previous[key].path:
                logger.info("%s: deleting unregistered generation %s.", label, stale)
                del axis_group[name]

    staged: dict[tuple[str, AxisName], AnnotationEntry] = {}
    for key, (candidate, schema, _label) in prepared.items():
        species, axis = key
        path = f"{species}/{ANNOTATIONS_GROUP}/{axis}/{uuid4().hex}"
        _write_annotation(candidate, str(store_path), path, schema)
        expected = ann.annotation_digest(candidate, schema)
        entry = AnnotationEntry(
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
    updated_inventory = read_inventory(fresh)
    for entry in staged.values():
        updated_inventory = updated_inventory.with_entry(entry)
    fresh.attrs[INVENTORY_ATTR] = updated_inventory.to_dict()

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
    root = open_store(store_path)
    entry = read_inventory(root).entry_for(species, axis.name)
    if entry is None:
        _fail(MissingAnnotationError, f"{label} is not registered in {store_path}; rebuild the dataset.")
    group = require_present(root, entry)
    if entry.n_rows < 0:
        _fail(InvalidAnnotationError, f"{label}: registered row count must be non-negative.")
    selection: np.ndarray | slice = slice(None)
    if rows is not None:
        positions = np.asarray(rows)
        if positions.ndim != 1 or (positions.size and positions.dtype.kind not in "iu"):
            _fail(ValueError, f"{label}: preview rows must be a one-dimensional sequence of integer positions.")
        if np.any(positions >= entry.n_rows) or np.any(positions < -entry.n_rows):
            _fail(IndexError, f"{label}: preview row positions are out of bounds for {entry.n_rows} rows.")
        selection = positions.astype(np.intp)
        selection = np.where(selection < 0, selection + entry.n_rows, selection)

    array = group.get(column)
    where = f"{label} {column!r}"
    if not isinstance(array, zarr.Array):
        _fail(InvalidAnnotationError, f"{where}: requested partition variable is missing or not a Zarr array.")
    if array.shape != (entry.n_rows,) or getattr(array.metadata, "dimension_names", None) != (axis.dim,):
        _fail(InvalidAnnotationError, f"{where}: expected dimension {axis.dim!r} and shape ({entry.n_rows},).")
    role = ann.ROLE_COORDINATE if column == "chromosome" else ann.ROLE_SPLIT
    if array.attrs.get(ann.ROLE_ATTR) != role:
        _fail(InvalidAnnotationError, f"{where}: expected role {role!r}, got {array.attrs.get(ann.ROLE_ATTR)!r}.")
    values = ann.normalize_values(where, array.oindex[selection], kind="str")
    ann._check_variable_metadata(label, column, values, array.attrs, axis)
    if column == "chromosome" and any(not value.strip() for value in values):
        _fail(InvalidAnnotationError, f"{where}: chromosome must be non-empty.")
    # Publication uses a separate handle; do not consult cached root attributes.
    if read_inventory(open_store(store_path)).entry_for(species, axis.name) != entry:
        _fail(
            InvalidAnnotationError,
            f"{label}: annotation generation changed during preview; concurrent writes are unsupported. "
            "Retry after the writer has finished.",
        )
    return pd.Series(values, name=column)


def _read_annotation(store: Any, group: str, axis: AnnotationAxis, *, label: str) -> xr.Dataset:
    """Load an annotation group into memory and validate it against its axis schema.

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
    return ann.validate(ds, axis, label=label)
