"""Sequence and track annotations of a RegRex dataset, stored with Xarray inside the Zarr store.

Each species group carries two annotation axes next to its ``seq``, ``target`` and ``id`` arrays:

* ``sequences`` -- one row per sequence (a genomic window or a synthetic construct), dimension
  ``sequence``, indexed by ``id``. Row ``i`` describes ``<species>/seq[i]``, ``target[i]`` and
  ``id[i]``. Genome coordinates (``chromosome``, ``start``, ``end``) are optional but
  all-or-none; other variables include split schemes
  (``split``, ``fold_0``, ...) and specificity (``specificity_score``, ``is_specific``).
* ``tracks`` -- one row per output track, dimension ``track``, indexed by ``track_id``. Row ``j``
  describes ``target[:, :, j]``.

The sequences annotation is optional. A tracks annotation is required by
:class:`regrex.data.loading.zarr_dataset.SingleSpecieDataset`, because it supplies the authoritative
target-axis labels; builders may create the arrays before publishing it. An annotation is an
:class:`xarray.Dataset` of 1-D variables along the axis dimension, described by a required
``description`` attr, as is every variable.
A variable may declare a ``role`` that RegRex checks and uses:

* ``coordinate`` -- ``chromosome`` (str), ``start`` and ``end`` (int, BED convention).
* ``split`` -- values in ``train``/``val``/``test``/``unassigned``; selectable for training.
* ``strand`` -- tracks only, at most one per annotation: each track's BED strand ``+``, ``-``
  or ``.`` (unstranded).

The sequence variables ``left_pad``/``right_pad`` and ``tgt_n_left_invalid``/
``tgt_n_right_invalid`` are recognized by name, not role: the loader turns them into the
geometric ``content_mask`` and ``target_mask`` (see :func:`declared_target_invalidity`).

Only integer, float, boolean and string variables are supported. Only float variables that are
not coordinates may hold missing values (``NaN``); integer, boolean and string variables always
carry a value. Values violating these rules are rejected before anything is written.

Integrity
---------
:func:`annotation_digest` hashes the logical content -- variable names, logical dtypes, roles and
values, plus the sequence duplicate policy -- so rechunking or moving the store leaves it
unchanged, while any semantic change invalidates it. Descriptions and provenance are excluded.

This module holds the schema only; storage lives in :mod:`regrex.data.storage.annotation_storage` and the
public write operations in :mod:`regrex.data.storage.annotation_access`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn

import numpy as np
import pandas as pd
import xarray as xr
from tqdm.auto import tqdm

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

AxisName = Literal["sequences", "tracks"]
VariableKind = Literal["int", "float", "bool", "str"]

SPLIT_NAMES = ("train", "val", "test")
"""Values a split variable assigns to sequences used for training, validation and testing."""

UNASSIGNED_SPLIT = "unassigned"
"""Split value of sequences excluded from every split (string variables cannot be missing)."""

DESCRIPTION_ATTR = "description"
"""Attr holding the required one-line description of an annotation or variable."""

ROLE_ATTR = "role"
"""Variable attr naming its role, if any."""

Role = Literal["coordinate", "split", "strand"]
ROLE_COORDINATE: Role = "coordinate"
ROLE_SPLIT: Role = "split"
ROLE_STRAND: Role = "strand"
ROLES: tuple[Role, ...] = (ROLE_COORDINATE, ROLE_SPLIT, ROLE_STRAND)

UNSTRANDED = "."
"""Strand value of a track whose signal is not strand-specific."""

STRAND_VALUES = ("+", "-", UNSTRANDED)
"""BED strand values a strand variable may hold."""

PADDING_VARIABLES = ("left_pad", "right_pad")
"""Sequence variables giving the fill length on each side of the model-input window's content."""

STORED_PADDING_VARIABLES = ("wide_left_pad", "wide_right_pad")
"""Sequence variables giving the fill length on each side of the full stored window.

The stored ``seq`` row is ``input_length + 2 * shift_pad`` wide; these count the synthetic fill
at either end of that whole row, so a crop at any shift can mark fill in the flanks. They are
required when ``shift_pad > 0`` and equal :data:`PADDING_VARIABLES` when ``shift_pad == 0``.
"""

TARGET_INVALIDITY_VARIABLES = ("tgt_n_left_invalid", "tgt_n_right_invalid")
"""Sequence variables counting target bins outside the real genomic span on each side."""

GEOMETRY_VARIABLES = PADDING_VARIABLES + STORED_PADDING_VARIABLES + TARGET_INVALIDITY_VARIABLES
"""Sequence variable names the loader reads as padding and target-invalidity geometry."""

PROVENANCE_ATTR = "regrex_provenance"
"""Dataset-level attr holding a JSON mapping describing how the annotation was produced."""

DUPLICATE_SEQUENCE_POLICY_ATTR = "duplicate_sequence_policy"
"""Sequence-annotation attr controlling duplicate stored-sequence handling."""

_DIGEST_TAG = b"regrex-annotation-v2"
ANNOTATION_HASH_BATCH_BYTES = 64 * 1024 * 1024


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
        coordinates: Coordinate variables with their kinds; present all together or not at all.
    """

    name: AxisName
    dim: str
    id_name: str
    coordinates: Mapping[str, VariableKind]

    @property
    def reserved(self) -> tuple[str, str]:
        """Names identifying the axis (dimension and ID column); never usable as variables."""
        return (self.dim, self.id_name)

    def column_order(self, names: Sequence[str]) -> list[str]:
        """Deterministic column order: coordinates first, then the rest sorted."""
        rest = sorted(n for n in names if n not in self.coordinates)
        return [n for n in self.coordinates if n in names] + rest


SEQUENCES = AnnotationAxis("sequences", "sequence", "id", {"chromosome": "str", "start": "int", "end": "int"})
TRACKS = AnnotationAxis("tracks", "track", "track_id", {})

COORDINATE_DESCRIPTIONS = {
    "chromosome": "Chromosome of the genomic window.",
    "start": "Window start, 0-based inclusive (bp).",
    "end": "Window end, 0-based exclusive (bp).",
}
"""Canonical descriptions of the coordinate variables, used when none is given."""


@dataclass(frozen=True)
class VariableInfo:
    """Metadata of one annotation variable.

    Attributes:
        description: One line saying what the values mean (required, non-empty).
        role: Optional role RegRex checks and uses (``"coordinate"``, ``"split"`` or ``"strand"``).
        attrs: Further JSON-serializable attrs, e.g. method parameters.
    """

    description: str
    role: Role | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def to_attrs(self) -> dict[str, Any]:
        """Attrs stored on the variable."""
        attrs = {**dict(self.attrs), DESCRIPTION_ATTR: self.description}
        if self.role is not None:
            attrs[ROLE_ATTR] = self.role
        return attrs


def split_info(description: str, **attrs: Any) -> VariableInfo:
    """:class:`VariableInfo` of a split scheme."""
    return VariableInfo(description, role=ROLE_SPLIT, attrs=attrs)


AXES: dict[str, AnnotationAxis] = {axis.name: axis for axis in (SEQUENCES, TRACKS)}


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


def normalize_values(label: str, values: Any, *, kind: VariableKind | None = None) -> np.ndarray:
    """Convert one column to a supported NumPy array, enforcing the missing-value rules.

    Args:
        label: Context for error messages.
        values: 1-D values.
        kind: Required kind; such a variable also cannot hold ``NaN``.
    """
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
    actual = _kind(arr)
    if actual is None:
        _fail(InvalidAnnotationError, f"{label}: unsupported dtype {arr.dtype}; use int, float, bool or str.")
    if actual == "str":
        arr = _as_strings(label, arr)
    if kind is not None and actual != kind:
        _fail(InvalidAnnotationError, f"{label}: must be {kind}, got {arr.dtype}.")
    if actual == "float" and kind is not None and np.isnan(arr).any():
        _fail(InvalidAnnotationError, f"{label}: cannot hold NaN.")
    return arr


def _description_of(attrs: Mapping[str, Any]) -> str | None:
    value = attrs.get(DESCRIPTION_ATTR)
    return value if isinstance(value, str) and value.strip() else None


def _check_variable_metadata(
    label: str, name: str, values: np.ndarray, attrs: Mapping[str, Any], axis: AnnotationAxis
) -> None:
    where = f"{label} {name!r}"
    if _description_of(attrs) is None:
        _fail(InvalidAnnotationError, f"{where}: every variable needs a non-empty {DESCRIPTION_ATTR!r}.")
    role = attrs.get(ROLE_ATTR)
    if role is not None and role not in ROLES:
        _fail(InvalidAnnotationError, f"{where}: unknown role {role!r}; expected one of {list(ROLES)}.")
    if (role == ROLE_COORDINATE) != (name in axis.coordinates):
        allowed = list(axis.coordinates) or "none on this axis"
        _fail(InvalidAnnotationError, f"{where}: role {ROLE_COORDINATE!r} is reserved for coordinates ({allowed}).")
    check_role_values(where, role, values)


_ROLE_VALUES: dict[str, tuple[str, ...]] = {
    ROLE_SPLIT: (*SPLIT_NAMES, UNASSIGNED_SPLIT),
    ROLE_STRAND: STRAND_VALUES,
}


def check_role_values(where: str, role: object, values: np.ndarray) -> None:
    """Check the values of a variable declaring ``role`` against that role's rules.

    Shared by stored annotations and in-memory Data. ``values`` are normalized (see
    :func:`normalize_values`); roles without value rules, or no role, pass.

    Raises:
        InvalidAnnotationError: A split or strand variable does not hold strings from its allowed set.
    """
    allowed = _ROLE_VALUES.get(role) if isinstance(role, str) else None
    if allowed is None:
        return
    if _kind(values) != "str":
        _fail(InvalidAnnotationError, f"{where}: a {role} variable must hold strings.")
    unknown = sorted(set(values.tolist()) - set(allowed))
    if unknown:
        _fail(InvalidAnnotationError, f"{where}: unknown {role} value(s) {unknown}; expected {list(allowed)}.")


def strand_variable(roles: Mapping[str, object], axis: AnnotationAxis, *, label: str) -> str | None:
    """Return the variable declaring role ``strand``, given each variable's role attr.

    The role applies only to the tracks axis, and at most one variable may declare it.

    Raises:
        InvalidAnnotationError: A strand role is declared on another axis or more than once.
    """
    names = sorted(name for name, role in roles.items() if role == ROLE_STRAND)
    if names and axis.name != TRACKS.name:
        _fail(InvalidAnnotationError, f"{label}: role {ROLE_STRAND!r} applies only to tracks; found on {names}.")
    if len(names) > 1:
        _fail(InvalidAnnotationError, f"{label}: at most one variable may declare role {ROLE_STRAND!r}; got {names}.")
    return names[0] if names else None


def declared_target_invalidity(names: Sequence[str], *, label: str) -> bool:
    """Whether sequence variable ``names`` declare geometric target invalidity, from names only.

    Follows the loader's name rules: padding, stored-window padding and target-invalidity
    variables come in pairs, and both target invalidity and stored-window padding require the
    central padding. True only when the padding and target-invalidity pairs are present, which is
    when the loader emits a per-row ``target_mask``. Count ranges and the ``shift_pad`` rule (stored
    padding is required when the store carries a flank) need values and stay with the loader.

    Raises:
        InvalidAnnotationError: A pair is incomplete, or target invalidity or stored-window padding
            lacks the central padding.
    """
    present = set(names)
    for group, kind in (
        (PADDING_VARIABLES, "padding"),
        (STORED_PADDING_VARIABLES, "stored-window padding"),
        (TARGET_INVALIDITY_VARIABLES, "target-invalidity"),
    ):
        found = present.intersection(group)
        if found and len(found) != len(group):
            missing = sorted(set(group) - found)
            _fail(
                InvalidAnnotationError,
                f"{label}: sequence annotation has incomplete {kind} metadata; missing {missing}.",
            )
    has_padding = present.issuperset(PADDING_VARIABLES)
    has_invalidity = present.issuperset(TARGET_INVALIDITY_VARIABLES)
    if present.issuperset(STORED_PADDING_VARIABLES) and not has_padding:
        _fail(
            InvalidAnnotationError,
            f"{label}: stored-window padding ('wide_left_pad'/'wide_right_pad') requires "
            "'left_pad'/'right_pad' for the central model-input window.",
        )
    if has_invalidity and not has_padding:
        _fail(
            InvalidAnnotationError,
            f"{label}: target-invalidity metadata requires both 'left_pad' and 'right_pad' "
            "so target and content masks remain consistent.",
        )
    return has_invalidity


def split_variables(ds: xr.Dataset) -> list[str]:
    """Names of the variables with role ``split``."""
    return sorted(str(name) for name in ds.data_vars if ds[name].attrs.get(ROLE_ATTR) == ROLE_SPLIT)


def validate(ds: xr.Dataset, axis: AnnotationAxis, *, label: str) -> xr.Dataset:
    """Check an annotation against its axis schema and return it with normalized dtypes.

    Raises:
        InvalidAnnotationError: Wrong dimensions, missing/duplicate IDs, incomplete coordinates,
            missing descriptions, invalid roles, split or strand values, a misplaced or repeated
            strand role, unsupported dtypes or disallowed missing values.
    """
    if set(ds.dims) != {axis.dim}:
        _fail(InvalidAnnotationError, f"{label}: expected the single dimension {axis.dim!r}, got {dict(ds.sizes)}.")
    if axis.dim not in ds.coords:
        _fail(InvalidAnnotationError, f"{label}: missing the {axis.dim!r} index coordinate ({axis.id_name}).")
    if _description_of(ds.attrs) is None:
        _fail(InvalidAnnotationError, f"{label}: the annotation needs a non-empty {DESCRIPTION_ATTR!r}.")
    present = [name for name in axis.coordinates if name in ds.data_vars]
    if present and len(present) != len(axis.coordinates):
        missing = [name for name in axis.coordinates if name not in present]
        _fail(InvalidAnnotationError, f"{label}: coordinates are all-or-none; missing {missing}.")
    ids = _as_strings(f"{label} {axis.id_name}", ds[axis.dim].values)
    if len(set(ids)) != len(ids):
        _fail(InvalidAnnotationError, f"{label}: {axis.id_name} values must be unique.")
    extra_coords = [name for name in ds.coords if name != axis.dim]
    if extra_coords:
        _fail(InvalidAnnotationError, f"{label}: unexpected coordinate(s) {extra_coords}; store them as variables.")
    check_not_reserved([str(name) for name in ds.data_vars], axis, label=label)
    variables = {}
    for name in ds.data_vars:
        key = str(name)
        values = normalize_values(f"{label} {key!r}", ds[name].values, kind=axis.coordinates.get(key))
        _check_variable_metadata(label, key, values, ds[name].attrs, axis)
        variables[key] = (axis.dim, values, dict(ds[name].attrs))
    strand_variable({key: attrs.get(ROLE_ATTR) for key, (_, _, attrs) in variables.items()}, axis, label=label)
    if axis.name == SEQUENCES.name and all(name in variables for name in axis.coordinates):
        chromosome = variables["chromosome"][1]
        start = variables["start"][1]
        end = variables["end"][1]
        empty_chromosome = np.flatnonzero([not value.strip() for value in chromosome])
        if empty_chromosome.size:
            i = int(empty_chromosome[0])
            _fail(InvalidAnnotationError, f"{label}: chromosome must be non-empty; row {i} is empty.")
        negative_start = np.flatnonzero(start < 0)
        if negative_start.size:
            i = int(negative_start[0])
            _fail(InvalidAnnotationError, f"{label}: start must be nonnegative; row {i} holds {start[i]}.")
        invalid_interval = np.flatnonzero(end <= start)
        if invalid_interval.size:
            i = int(invalid_interval[0])
            _fail(
                InvalidAnnotationError,
                f"{label}: BED coordinates require end > start; row {i} holds start={start[i]}, end={end[i]}.",
            )
    return xr.Dataset(variables, coords={axis.dim: ids}, attrs=dict(ds.attrs))


def check_metadata_serializable(ds: xr.Dataset, *, label: str) -> None:
    """Require annotation and variable attrs to be JSON-serializable before publication.

    Raises:
        InvalidAnnotationError: Metadata cannot be represented in the store.
    """
    try:
        json.dumps(ds.attrs)
        json.dumps({str(name): ds[name].attrs for name in ds.variables})
    except (TypeError, ValueError) as exc:
        _fail(InvalidAnnotationError, f"{label}: attrs must be JSON-serializable: {exc}")


def from_frame(
    frame: pd.DataFrame,
    axis: AnnotationAxis,
    *,
    label: str,
    description: str,
    variables: Mapping[str, str | VariableInfo] | None = None,
    attrs: Mapping[str, Any] | None = None,
) -> xr.Dataset:
    """Build a validated annotation from a DataFrame holding the ID column ``axis.id_name``.

    Args:
        frame: One row per axis entry; the index is ignored and row order is preserved.
        axis: Axis schema.
        label: Context for error messages.
        description: One line describing the annotation.
        variables: Per column, its description or a :class:`VariableInfo`. Coordinates default
            to :data:`COORDINATE_DESCRIPTIONS` with role ``coordinate``.
        attrs: Further annotation-level attrs (e.g. provenance).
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
    infos = {name: info_of(info) for name, info in (variables or {}).items()}
    for name in axis.coordinates:
        infos.setdefault(name, VariableInfo(COORDINATE_DESCRIPTIONS[name], role=ROLE_COORDINATE))
    value_columns = [name for name in columns if name != axis.id_name]
    check_not_reserved(value_columns, axis, label=label)
    undescribed = [name for name in value_columns if name not in infos]
    if undescribed:
        _fail(InvalidAnnotationError, f"{label}: no description given for column(s) {undescribed}.")
    unknown = sorted(set(infos) - set(value_columns) - set(axis.coordinates))
    if unknown:
        _fail(InvalidAnnotationError, f"{label}: descriptions given for absent column(s) {unknown}.")
    data = {
        name: (
            axis.dim,
            normalize_values(f"{label} {name!r}", frame[name], kind=axis.coordinates.get(name)),
            infos[name].to_attrs(),
        )
        for name in value_columns
    }
    ds = xr.Dataset(data, coords={axis.dim: ids_arr}, attrs={**dict(attrs or {}), DESCRIPTION_ATTR: description})
    return validate(ds, axis, label=label)


def check_not_reserved(names: Sequence[str], axis: AnnotationAxis, *, label: str) -> None:
    """Reject variable names that would shadow the axis identifiers (see :attr:`AnnotationAxis.reserved`).

    Raises:
        InvalidAnnotationError: A name equals the axis dimension or ID column.
    """
    clashes = sorted(set(names) & set(axis.reserved))
    if clashes:
        _fail(
            InvalidAnnotationError,
            f"{label}: {clashes} identify the {axis.name} axis and cannot be used as variable names.",
        )


def info_of(info: str | VariableInfo) -> VariableInfo:
    """A plain string is shorthand for ``VariableInfo(description)``."""
    return VariableInfo(info) if isinstance(info, str) else info


def to_frame(ds: xr.Dataset, axis: AnnotationAxis, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """DataFrame view with the ID column first and a default RangeIndex.

    Args:
        ds: A validated annotation.
        axis: Its axis schema.
        columns: Variables to include (default: all, coordinates first then sorted).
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
    batch_rows = max(1, ANNOTATION_HASH_BATCH_BYTES // values.dtype.itemsize)
    for start in range(0, len(values), batch_rows):
        batch = values[start : start + batch_rows]
        if kind == "float":
            # Canonicalize NaN payloads so every missing value hashes identically.
            batch = np.where(np.isnan(batch), np.nan, batch)
        hasher.update(np.ascontiguousarray(batch, dtype=batch.dtype.newbyteorder("<")))


def annotation_digest(ds: xr.Dataset, axis: AnnotationAxis) -> AnnotationDigest:
    """Digest validated logical content, using bounded buffers for numeric columns."""
    hasher = hashlib.sha256(_DIGEST_TAG)
    n_rows = int(ds.sizes[axis.dim])
    hasher.update(f"{axis.name}\0{n_rows}\0".encode())
    if axis.name == "sequences":
        policy = ds.attrs.get(DUPLICATE_SEQUENCE_POLICY_ATTR)
        hasher.update(f"{DUPLICATE_SEQUENCE_POLICY_ATTR}\0{policy}\0".encode())
    items = [(axis.id_name, np.asarray(ds[axis.dim].values, dtype=object), "")]
    items += [
        (str(name), ds[name].values, ds[name].attrs.get(ROLE_ATTR) or "") for name in sorted(ds.data_vars, key=str)
    ]
    with tqdm(items, desc=f"Hashing {axis.name} annotations", unit="column", disable=None) as progress:
        for name, values, role in progress:
            progress.set_postfix_str(name, refresh=True)
            dtype = "str" if _kind(values) == "str" else values.dtype.newbyteorder("<").str
            hasher.update(f"{name}\0{dtype}\0{role}\0".encode())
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


@dataclass(frozen=True)
class AnnotationVariable:
    """Values of one annotation variable together with its metadata.

    Attributes:
        values: 1-D values, one per axis entry.
        description: One line saying what the values mean.
        role: Optional role (``"coordinate"``, ``"split"`` or ``"strand"``).
        attrs: Further JSON-serializable attrs, e.g. method parameters.
    """

    values: Any
    description: str
    role: Role | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def info(self) -> VariableInfo:
        """The metadata part, validated and serialized like any other variable's."""
        return VariableInfo(self.description, role=self.role, attrs=self.attrs)
