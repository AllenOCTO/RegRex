"""Core array validation, construction and selected reads for dataset stores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import zarr

from regrex.data.storage import dataset_store as store
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.data.storage.validation import invalidate_validation
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory
from regrex.utils.sequence_encoding import NUC_TO_IDX, NUM_BASES, PADDING_INDEX, one_hot_to_indices

logger = setup_logger(__name__)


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
        store._fail(InvalidAnnotationError, f"{label} 'id' must have shape (N,); got {id_shape}.")
    if len(target_shape) != 3:
        store._fail(
            InvalidAnnotationError,
            f"{label} 'target' must have shape (N, output_bins, C); got {target_shape}.",
        )
    seq_dtype = np.dtype(seq.dtype)
    integer_indices = len(seq_shape) == 2 and np.issubdtype(seq_dtype, np.integer)
    onehot_dtype = np.issubdtype(seq_dtype, np.floating)
    channels_last_onehot = len(seq_shape) == 3 and seq_shape[-1] == NUM_BASES and onehot_dtype
    if not (integer_indices or channels_last_onehot):
        store._fail(
            InvalidAnnotationError,
            f"{label} 'seq' must be integer (N, L) or floating-point one-hot (N, L, {NUM_BASES}); "
            f"got shape {seq_shape} and dtype {seq.dtype}.",
        )

    n_rows = {"seq": seq_shape[0], "target": target_shape[0], "id": id_shape[0]}
    if len(set(n_rows.values())) != 1:
        detail = ", ".join(f"{name!r} has {count} rows" for name, count in n_rows.items())
        store._fail(InvalidAnnotationError, f"{label} core arrays disagree on N: {detail}.")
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
        store._fail(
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
        store._fail(InvalidAnnotationError, f"{label} {name!r} must be a Zarr array; found {found}.")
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
        store._fail(KeyError, f"{label} target array {name!r} is not stored; available: {list(available)}.")
    target = _species_array(group, name, label=label)
    reference = tuple(int(size) for size in _species_array(group, "target", label=label).shape)
    shape = tuple(int(size) for size in target.shape)
    if len(shape) != 3 or shape[0] != reference[0] or shape[2] != reference[2]:
        store._fail(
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
    :func:`regrex.data.storage.target_storage.verify_materialization`.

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


class SelectedTrackReader:
    """Read one row's selected tracks, decoding only the track chunks that hold them.

    For a single track chunk, orthogonal indexing returns only the selected columns, though
    decoding the full chunk is unavoidable. For track-chunked or sharded layouts, this reader
    groups sorted positions into basic slices that skip untouched chunks, then restores the
    selection order.

    Args:
        target: Target array of shape ``(N, output_bins, C)``.
        tracks: Selected track positions on the ``C`` axis, unique and in selection order.
    """

    def __init__(self, target: zarr.Array, tracks: Sequence[int]) -> None:
        positions = np.asarray(tracks, dtype=np.intp)
        ordered = np.unique(positions)
        if positions.ndim != 1 or not positions.size or ordered.size != positions.size:
            message = "Selected track positions must be a non-empty sequence of unique integers."
            logger.error(message)
            raise ValueError(message)
        n_tracks = int(target.shape[-1])
        if ordered[0] < 0 or ordered[-1] >= n_tracks:
            message = f"Selected track positions must lie in [0, {n_tracks})."
            logger.error(message)
            raise IndexError(message)
        chunk = int(target.chunks[-1])
        runs = np.split(ordered, np.flatnonzero(np.diff(ordered // chunk) > 1) + 1)
        self.target = target
        self.single_chunk_tracks = positions if chunk >= n_tracks else None
        self.slices = tuple(slice(int(run[0]), int(run[-1]) + 1) for run in runs)
        starts = np.array([part.start for part in self.slices], dtype=np.intp)
        offsets = np.cumsum([0, *(part.stop - part.start for part in self.slices[:-1])])
        run = np.searchsorted(starts, positions, side="right") - 1
        self.columns = offsets[run] + positions - starts[run]

    def __call__(self, row: int) -> npt.NDArray[np.generic]:
        """Return ``(output_bins, len(tracks))`` values for ``row`` in selection order."""
        if self.single_chunk_tracks is not None:
            return np.asarray(self.target.oindex[row, :, self.single_chunk_tracks])
        parts = [np.asarray(self.target[row, :, part]) for part in self.slices]
        values = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-1)
        return values[:, self.columns]


_CANONICAL_DNA = np.array(sorted({*NUC_TO_IDX.values(), PADDING_INDEX}), dtype=np.int8)


def validate_sequence_input(
    seq: npt.NDArray[np.generic],
    *,
    ids: Sequence[str],
    label: str,
) -> int:
    """Validate canonical integer DNA ``(N, L)`` and ID count without writing; return N."""
    if seq.dtype.kind not in "iu":
        store._fail(
            TypeError,
            f"{label} seq must hold canonical integer DNA (A=0, C=1, G=2, T=3, N=4, padding=-1); "
            f"got dtype {seq.dtype}. One-hot or float DNA is not converted.",
        )
    if seq.ndim != 2 or seq.shape[1] == 0:
        store._fail(ValueError, f"{label} seq must have shape (N, L) with L > 0; got {seq.shape}.")
    invalid = np.argwhere(~np.isin(seq, _CANONICAL_DNA))
    if invalid.size:
        row, column = (int(i) for i in invalid[0])
        store._fail(
            ValueError,
            f"{label} seq[{row}, {column}] = {seq[row, column]} is not a canonical index "
            f"{_CANONICAL_DNA.tolist()} ({len(invalid)} invalid value(s)).",
        )
    n_rows = int(seq.shape[0])
    if len(ids) != n_rows:
        store._fail(ValueError, f"{label} {len(ids)} sequence IDs for seq with N={n_rows} rows.")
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
        store._fail(TypeError, f"{label} target {name!r} must be integer or float; got dtype {array.dtype}.")
    if array.ndim != 3 or array.shape[0] != n_rows or (n_tracks is not None and array.shape[2] != n_tracks):
        store._fail(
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
        store._fail(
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
    are published separately (:func:`regrex.data.storage.annotation_storage.publish`). Run as the only writer
    while no process reads the store.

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
        store._fail(ValueError, f"{label} array_attrs name arrays that are not written: {unknown}.")

    root = zarr.open_group(str(store_path), mode="a")
    if species in root:
        store._fail(ValueError, f"{label} species group already exists in {store_path}; refusing to overwrite it.")
    store.stamp_schema_version(root)
    invalidate_validation(root)
    group = root.create_group(species)
    seq_array = group.create_array("seq", data=seq.astype(np.int8, copy=False))
    seq_array.attrs.update(attrs.get("seq", {}))
    stored_shift_pad(seq_array, label=label)
    for name, array in sorted(targets.items()):
        group.create_array(name, data=array).attrs.update(attrs.get(name, {}))
    stored_ids = group.create_array("id", shape=(n_rows,), dtype=str)
    stored_ids[:] = np.asarray(list(ids), dtype=object)
    validate_species_arrays(group, label=label)
