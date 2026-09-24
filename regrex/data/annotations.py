"""Region and track annotations of a RegRex dataset, stored with Xarray inside the Zarr store.

Each species group carries two annotation axes next to its ``seq``, ``target`` and ``id`` arrays:

* ``regions`` -- one row per window, dimension ``region``, indexed by ``id``. Row ``i`` describes
  ``<species>/seq[i]``, ``target[i]`` and ``id[i]``. Requires ``chromosome``, ``start``, ``end``;
  optional variables include split assignments (``split``, ``fold_0``, ...) and specificity
  (``specificity_score``, ``is_specific``).
* ``tracks`` -- one row per output track, dimension ``track``, indexed by ``track_id``. Row ``j``
  describes ``target[:, :, j]``.

An annotation is an :class:`xarray.Dataset` of 1-D variables along the axis dimension. Only
integer, float, boolean and string variables are supported. Missing values are explicit: a float
variable may hold ``NaN`` (missing) unless it is required; integer, boolean and string variables
cannot be missing. Values violating these rules are rejected before anything is written.

Integrity
---------
:func:`annotation_digest` hashes the logical content -- variable names, logical dtypes and values
-- so rechunking or moving the store leaves it unchanged, while any change to a value, dtype,
variable or row order changes it. Attrs (provenance) are excluded.

Where annotations live in the store and which stored copy is authoritative is decided by
:mod:`regrex.data.dataset_store`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np
import pandas as pd
import xarray as xr

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

AxisName = Literal["regions", "tracks"]
VariableKind = Literal["int", "float", "bool", "str"]

ANNOTATION_CHUNK_ROWS = 65_536
"""Rows per stored chunk. Annotations are read whole, so larger chunks mean fewer objects per read
(which dominates on cloud storage). Not tuned against measured workloads; chunking and sharding of
annotations versus long profiles is follow-up work."""

SPLIT_NAMES = ("train", "val", "test")
"""Values a split variable assigns to regions used for training, validation and testing."""

UNASSIGNED_SPLIT = "unassigned"
"""Split value of regions excluded from every split (string variables cannot be missing)."""

PROVENANCE_ATTR = "regrex_provenance"
"""Dataset-level attr holding a JSON mapping describing how the annotation was produced."""

_DIGEST_TAG = b"regrex-annotation-v1"


class MissingAnnotationError(FileNotFoundError):
    """A required annotation is not registered or not present in the store."""


class InvalidAnnotationError(ValueError):
    """Annotation content violates the schema, is misaligned, or no longer matches its digest."""


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


@dataclass(frozen=True)
class AnnotationAxis:
    """Schema of one annotation axis.

    Attributes:
        name: Axis name, also the store group name under ``<species>/annotations``.
        dim: Xarray dimension name.
        id_name: Name of the index coordinate (and of the ID column in DataFrame form).
        required: Variables every annotation of this axis must carry, with their kinds.
    """

    name: AxisName
    dim: str
    id_name: str
    required: Mapping[str, VariableKind]

    def column_order(self, names: Sequence[str]) -> list[str]:
        """Deterministic column order: required variables first, then the rest sorted."""
        rest = sorted(n for n in names if n not in self.required)
        return [n for n in self.required if n in names] + rest


REGIONS = AnnotationAxis("regions", "region", "id", {"chromosome": "str", "start": "int", "end": "int"})
TRACKS = AnnotationAxis("tracks", "track", "track_id", {})
AXES: dict[str, AnnotationAxis] = {axis.name: axis for axis in (REGIONS, TRACKS)}


def get_axis(name: str) -> AnnotationAxis:
    """Axis schema by name."""
    if name not in AXES:
        return _fail(ValueError, f"Unknown annotation axis {name!r}; expected one of {sorted(AXES)}.")
    return AXES[name]


@dataclass(frozen=True)
class AnnotationDigest:
    """Logical content digest of one annotation."""

    n_rows: int
    sha256: str


def _kind(values: np.ndarray) -> VariableKind | None:
    kind = values.dtype.kind
    if kind in "iu":
        return "int"
    if kind == "f":
        return "float"
    if kind == "b":
        return "bool"
    if kind in "OUT":
        return "str"
    return None


def _as_strings(label: str, values: np.ndarray) -> np.ndarray:
    """Object array of ``str``; rejects ``None``/``NaN``/non-string entries."""
    out = np.asarray(values, dtype=object)
    bad = [i for i, v in enumerate(out) if not isinstance(v, str)]
    if bad:
        _fail(
            InvalidAnnotationError,
            f"{label}: string values cannot be missing or non-string; first offending row {bad[0]} "
            f"holds {out[bad[0]]!r} ({len(bad)} row(s) total).",
        )
    return out


def normalize_values(label: str, values: Any, *, required: VariableKind | None) -> np.ndarray:
    """Convert one column to a supported NumPy array, enforcing the missing-value rules."""
    if isinstance(values, pd.Series | pd.Index):
        dtype = values.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            _fail(InvalidAnnotationError, f"{label}: categorical values are unsupported; cast to str first.")
        if isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(dtype, pd.StringDtype):
            if bool(np.asarray(values.isna()).any()):
                _fail(
                    InvalidAnnotationError,
                    f"{label}: {dtype} holds missing values; only float variables may be missing (as NaN).",
                )
            values = values.to_numpy(dtype=dtype.numpy_dtype)  # type: ignore[attr-defined]
        else:
            values = values.to_numpy()
    arr = np.asarray(values)
    if arr.ndim != 1:
        _fail(InvalidAnnotationError, f"{label}: expected a 1-D variable, got shape {arr.shape}.")
    kind = _kind(arr)
    if kind is None:
        _fail(InvalidAnnotationError, f"{label}: unsupported dtype {arr.dtype}; use int, float, bool or str.")
    if kind == "str":
        arr = _as_strings(label, arr)
    if required is not None and kind != required:
        _fail(InvalidAnnotationError, f"{label}: required variable must be {required}, got {arr.dtype}.")
    if kind == "float" and required is not None and np.isnan(arr).any():
        _fail(InvalidAnnotationError, f"{label}: required variable cannot hold NaN.")
    return arr


def validate(ds: xr.Dataset, axis: AnnotationAxis, *, label: str) -> xr.Dataset:
    """Check an annotation against its axis schema and return it with normalized dtypes.

    Raises:
        InvalidAnnotationError: Wrong dimensions, missing/duplicate IDs, missing required
            variables, unsupported dtypes or disallowed missing values.
    """
    if set(ds.dims) != {axis.dim}:
        _fail(InvalidAnnotationError, f"{label}: expected the single dimension {axis.dim!r}, got {dict(ds.sizes)}.")
    if axis.dim not in ds.coords:
        _fail(InvalidAnnotationError, f"{label}: missing the {axis.dim!r} index coordinate ({axis.id_name}).")
    missing = [name for name in axis.required if name not in ds.data_vars]
    if missing:
        _fail(InvalidAnnotationError, f"{label}: missing required variable(s) {missing}.")
    ids = _as_strings(f"{label} {axis.id_name}", ds[axis.dim].values)
    if len(set(ids)) != len(ids):
        _fail(InvalidAnnotationError, f"{label}: {axis.id_name} values must be unique.")
    extra_coords = [name for name in ds.coords if name != axis.dim]
    if extra_coords:
        _fail(InvalidAnnotationError, f"{label}: unexpected coordinate(s) {extra_coords}; store them as variables.")
    variables = {
        name: (
            axis.dim,
            normalize_values(f"{label} {name!r}", ds[name].values, required=axis.required.get(str(name))),
            dict(ds[name].attrs),
        )
        for name in ds.data_vars
    }
    return xr.Dataset(variables, coords={axis.dim: ids}, attrs=dict(ds.attrs))


def from_frame(
    frame: pd.DataFrame,
    axis: AnnotationAxis,
    *,
    label: str,
    attrs: Mapping[str, Any] | None = None,
    variable_attrs: Mapping[str, Mapping[str, Any]] | None = None,
) -> xr.Dataset:
    """Build a validated annotation from a DataFrame holding the ID column ``axis.id_name``.

    The DataFrame index is ignored. Row order is preserved.
    """
    columns = [str(c) for c in frame.columns]
    duplicates = sorted({c for c in columns if columns.count(c) > 1})
    if duplicates:
        _fail(InvalidAnnotationError, f"{label}: duplicate column name(s) {duplicates}.")
    if axis.id_name not in columns:
        _fail(InvalidAnnotationError, f"{label}: missing the ID column {axis.id_name!r}.")
    ids = frame[axis.id_name]
    if isinstance(ids.dtype, pd.CategoricalDtype):
        _fail(InvalidAnnotationError, f"{label}: categorical {axis.id_name} values are unsupported; cast to str.")
    ids_arr = _as_strings(f"{label} {axis.id_name}", ids.to_numpy())
    variable_attrs = variable_attrs or {}
    variables = {
        name: (
            axis.dim,
            normalize_values(f"{label} {name!r}", frame[name], required=axis.required.get(name)),
            dict(variable_attrs.get(name, {})),
        )
        for name in columns
        if name != axis.id_name
    }
    ds = xr.Dataset(variables, coords={axis.dim: ids_arr}, attrs=dict(attrs or {}))
    return validate(ds, axis, label=label)


def to_frame(ds: xr.Dataset, axis: AnnotationAxis, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """DataFrame view with the ID column first and a default RangeIndex.

    Args:
        ds: A validated annotation.
        axis: Its axis schema.
        columns: Variables to include (default: all, required first then sorted).
    """
    names = axis.column_order([str(n) for n in ds.data_vars]) if columns is None else list(columns)
    unknown = [n for n in names if n not in ds.data_vars and n != axis.id_name]
    if unknown:
        _fail(
            KeyError,
            f"Annotation {axis.name!r} has no variable(s) {unknown}; available: {sorted(map(str, ds.data_vars))}.",
        )
    data = {axis.id_name: np.asarray(ds[axis.dim].values, dtype=object)}
    data.update({n: ds[n].values for n in names if n != axis.id_name})
    return pd.DataFrame(data)


def _hash_values(hasher: Any, values: np.ndarray) -> None:
    kind = _kind(values)
    if kind == "str":
        for value in values:
            encoded = str(value).encode("utf-8")
            hasher.update(len(encoded).to_bytes(8, "little"))
            hasher.update(encoded)
        return
    if kind == "float":
        # Canonicalize NaN payloads so every missing value hashes identically.
        values = np.where(np.isnan(values), np.nan, values)
    little = values.astype(values.dtype.newbyteorder("<"), copy=False)
    hasher.update(np.ascontiguousarray(little).tobytes())


def annotation_digest(ds: xr.Dataset, axis: AnnotationAxis) -> AnnotationDigest:
    """Logical content digest of a validated annotation (see module docstring)."""
    hasher = hashlib.sha256(_DIGEST_TAG)
    n_rows = int(ds.sizes[axis.dim])
    hasher.update(f"{axis.name}\0{n_rows}\0".encode())
    items = [(axis.id_name, np.asarray(ds[axis.dim].values, dtype=object))]
    items += [(str(name), ds[name].values) for name in sorted(ds.data_vars, key=str)]
    for name, values in items:
        dtype = "str" if _kind(values) == "str" else values.dtype.newbyteorder("<").str
        hasher.update(f"{name}\0{dtype}\0".encode())
        _hash_values(hasher, values)
    return AnnotationDigest(n_rows=n_rows, sha256=hasher.hexdigest())


def check_alignment(ds: xr.Dataset, axis: AnnotationAxis, expected_ids: np.ndarray, *, label: str) -> None:
    """Require the annotation's IDs to equal ``expected_ids`` row for row.

    Raises:
        InvalidAnnotationError: Row count or any ID differs.
    """
    ids = np.asarray(ds[axis.dim].values, dtype=object)
    expected = np.asarray(expected_ids, dtype=object)
    if ids.shape != expected.shape:
        _fail(InvalidAnnotationError, f"{label}: {ids.shape[0]} rows but the dataset has {expected.shape[0]}.")
    mismatch = np.flatnonzero(ids != expected)
    if mismatch.size:
        i = int(mismatch[0])
        _fail(
            InvalidAnnotationError,
            f"{label}: {axis.id_name} differs from the dataset at row {i} ({ids[i]!r} != {expected[i]!r}; "
            f"{mismatch.size} row(s) differ).",
        )


def write(ds: xr.Dataset, store: Any, group: str, axis: AnnotationAxis) -> None:
    """Write a validated annotation as a new Zarr group; refuses to overwrite an existing one."""
    n_rows = int(ds.sizes[axis.dim])
    chunks = (max(1, min(n_rows, ANNOTATION_CHUNK_ROWS)),)
    encoding = {str(name): {"chunks": chunks} for name in ds.variables}
    ds.to_zarr(store, group=group, mode="w-", consolidated=False, zarr_format=3, encoding=encoding)


def read(store: Any, group: str, axis: AnnotationAxis, *, label: str) -> xr.Dataset:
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
    return validate(ds, axis, label=label)
