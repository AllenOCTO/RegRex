"""Zarr-native encoding of RegRex annotation tables (window coordinates, specificity).

A native table is a Zarr *group* at ``<species>/tables/<kind>`` holding one Zarr array (or
small group) per column, laid out like an AnnData ``dataframe`` (encoding-version 0.2.0) so
that ``anndata.io.read_elem`` can read it, without depending on ``anndata``. Row ``i`` of every
column describes row ``i`` of ``<species>/seq``, ``target`` and ``id``.

Column encodings (``encoding-type`` attr):

* ``array`` -- numeric or boolean values; the array dtype is the logical type.
* ``string-array`` -- variable-length UTF-8 strings without nulls (read back as ``object``).
* ``nullable-integer`` / ``nullable-boolean`` / ``nullable-string-array`` -- group with ``values``
  and ``mask``; ``mask`` is True where the value is null.
* ``categorical`` -- group with ``codes`` (``-1`` is null) and ``categories``.

The ``id`` column is the AnnData index (``_index`` attr); ``regrex_index_position`` restores its
original column slot so a round trip preserves column order. Unsupported column types raise
instead of being coerced to strings.

Integrity
---------
:func:`native_table_digest` hashes the *logical* content -- column names, order, logical dtypes
and values -- not the stored bytes, so rechunking, recompression or moving the store does not
change it, while any change to a value, dtype, column or row order does. Provenance attrs are
excluded. It is unrelated to the SHA-256 of a Parquet file and is never comparable with one.

Publication
-----------
The group-level attrs (``encoding-type``, ``column-order``, ...) are written last, after the
columns were read back and matched against the in-memory digest, so a group without them is an
interrupted write and is rejected by readers. Zarr has no transactions: this narrows, but does not
remove, the window in which a crashed writer leaves partial data. Whether a table is *published*
is decided by the dataset table inventory (:mod:`regrex.data.table_inventory`), not by this module.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn, cast

import numpy as np
import pandas as pd
import zarr

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

TABLES_GROUP = "tables"
"""Species-group child that holds the native tables."""

_STAGING_PREFIX = "__staging_"
"""Prefix for a table being rewritten, so a rewrite failure never destroys the readable one.

Never a real table kind (:data:`regrex.data.table_inventory.TABLE_KINDS` are plain identifiers
without a leading ``__``), and nothing else lists ``tables/`` children expecting only real kinds.
"""

ID_COLUMN = "id"
"""Row-identity column; must be present, unique, non-null and aligned with ``<species>/id``."""

NATIVE_TABLE_FORMAT_ATTR = "regrex_table_format"
NATIVE_TABLE_FORMAT_VERSION = 1
"""Version of the native table layout *and* of the logical digest definition."""

PROVENANCE_ATTR = "regrex_provenance"
COLUMN_DIGESTS_ATTR = "regrex_column_digests"
INDEX_POSITION_ATTR = "regrex_index_position"

DEFAULT_COLUMN_CHUNK_ROWS = 65_536
"""Rows per chunk of a stored column; a physical choice that never enters the digest."""

_DIGEST_CHUNK_ROWS = 262_144
"""Rows hashed per step. Digest streams are chunk-independent, so this only bounds memory."""

_ANNDATA_ENCODING_VERSION = "0.2.0"
_NULLABLE_ENCODING_VERSION = "0.1.0"
_DIGEST_TAG = f"regrex-native-table-v{NATIVE_TABLE_FORMAT_VERSION}"

_ARRAY = "array"
_STRING = "string-array"
_NULLABLE_INT = "nullable-integer"
_NULLABLE_BOOL = "nullable-boolean"
_NULLABLE_STRING = "nullable-string-array"
_CATEGORICAL = "categorical"

_SUPPORTED_FLOAT_ITEMSIZES = (4, 8)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


@dataclass(frozen=True)
class NativeTableDigest:
    """Logical identity of a native table.

    Attributes:
        sha256: Hex digest over schema, order and values of the whole table.
        n_rows: Number of rows ``N``.
        columns: Hex digest of each column, in column order (the ``id`` column included).
    """

    sha256: str
    n_rows: int
    columns: Mapping[str, str]


@dataclass(frozen=True)
class NativeTableInfo:
    """What a native table declares about itself, read from attrs and array metadata only.

    Attributes:
        n_rows: Number of rows ``N``.
        columns: Column names in stored order (the ``id`` column included).
        format_version: :data:`NATIVE_TABLE_FORMAT_VERSION` the table was written with.
        provenance: Small JSON descriptor supplied by the writer.
        column_digests: Per-column logical digests recorded at write time.
    """

    n_rows: int
    columns: tuple[str, ...]
    format_version: int
    provenance: Mapping[str, Any]
    column_digests: Mapping[str, str]


@dataclass(frozen=True)
class _Column:
    """A column as parts (numpy arrays when writing, Zarr arrays when reading)."""

    name: str
    encoding: str
    parts: Mapping[str, Any]
    attrs: Mapping[str, Any]

    @property
    def tag(self) -> str:
        """Logical dtype tag; the same for a column and its stored form."""
        return _column_tag(self.encoding, self.parts, self.attrs)


def _is_string_dtype(dtype: Any) -> bool:
    return getattr(dtype, "kind", None) in ("O", "U", "T")


def _column_tag(encoding: str, parts: Mapping[str, Any], attrs: Mapping[str, Any]) -> str:
    if encoding == _ARRAY:
        return str(parts["values"].dtype.name)
    if encoding == _STRING:
        return "string"
    if encoding == _NULLABLE_INT:
        return f"{_NULLABLE_INT}:{parts['values'].dtype.name}"
    if encoding == _NULLABLE_BOOL:
        return _NULLABLE_BOOL
    if encoding == _NULLABLE_STRING:
        return "nullable-string"
    if encoding == _CATEGORICAL:
        categories = parts["categories"]
        category_tag = "string" if _is_string_dtype(categories.dtype) else str(categories.dtype.name)
        order = "ordered" if attrs.get("ordered") else "unordered"
        return f"{_CATEGORICAL}[{category_tag}]:{order}"
    _fail(ValueError, f"Unknown native column encoding {encoding!r}")


# ---------------------------------------------------------------------------
# DataFrame -> columns
# ---------------------------------------------------------------------------


def _unsupported(name: str, dtype: object, hint: str = "") -> NoReturn:
    _fail(
        TypeError,
        f"Column {name!r} has dtype {dtype} which native tables do not support. "
        f"Supported: bool, int8-64, uint8-64, float32/64, str (nulls allowed), pandas nullable "
        f"Int*/UInt*/boolean, and categoricals of str/int/float/bool. {hint}".strip(),
    )


def _string_values(name: str, series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Object array of ``str`` (nulls replaced by ``""``) and the null mask."""
    is_null = series.isna().to_numpy()
    values = series.to_numpy(dtype=object)
    kind = pd.api.types.infer_dtype(values[~is_null], skipna=False)
    if kind not in ("string", "empty"):
        _unsupported(name, series.dtype, f"Non-null values must all be str, but they infer as {kind!r}.")
    values = np.where(is_null, "", values).astype(object)
    return values, is_null


def _plan_categorical(name: str, series: pd.Series) -> _Column:
    categories = series.cat.categories
    if pd.api.types.infer_dtype(categories, skipna=False) in ("string", "empty"):
        category_values: np.ndarray = categories.to_numpy(dtype=object)
    elif isinstance(categories.dtype, np.dtype) and categories.dtype.kind in "biuf":
        category_values = categories.to_numpy()
    else:
        _unsupported(name, series.dtype, f"Category dtype {categories.dtype} is not str/int/float/bool.")
    codes = series.cat.codes.to_numpy()
    return _Column(
        name,
        _CATEGORICAL,
        {"codes": codes, "categories": category_values},
        {"ordered": bool(series.cat.ordered)},
    )


def _plan_column(name: str, series: pd.Series) -> _Column:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return _plan_categorical(name, series)
    if isinstance(dtype, pd.BooleanDtype):
        return _Column(
            name,
            _NULLABLE_BOOL,
            {"values": series.to_numpy(dtype=bool, na_value=False), "mask": series.isna().to_numpy()},
            {},
        )
    if pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_integer_dtype(dtype):
        np_dtype = cast("np.dtype", dtype.numpy_dtype)  # type: ignore[union-attr]
        return _Column(
            name,
            _NULLABLE_INT,
            {"values": series.to_numpy(dtype=np_dtype, na_value=0), "mask": series.isna().to_numpy()},
            {},
        )
    if isinstance(dtype, pd.StringDtype):
        # Rejected, not silently downgraded: a string column always reads back as plain object
        # dtype (see the module docstring), so accepting StringDtype without preserving it would
        # be exactly the silent coercion the rest of this module refuses to do -- the logical
        # dtype the caller wrote would not be the one a reader gets back.
        _unsupported(
            name,
            dtype,
            "Cast to plain object dtype first (e.g. `.astype(object)`): pandas' StringDtype "
            "is not preserved distinctly by native tables and is rejected rather than silently "
            "read back as one.",
        )
    if isinstance(dtype, np.dtype) and dtype.kind == "O":
        values, mask = _string_values(name, series)
        if mask.any():
            return _Column(name, _NULLABLE_STRING, {"values": values, "mask": mask}, {})
        return _Column(name, _STRING, {"values": values}, {})
    if isinstance(dtype, np.dtype):
        if dtype.kind in "biu" or (dtype.kind == "f" and dtype.itemsize in _SUPPORTED_FLOAT_ITEMSIZES):
            return _Column(name, _ARRAY, {"values": series.to_numpy()}, {})
    _unsupported(name, dtype)


def _plan_frame(frame: pd.DataFrame) -> tuple[list[_Column], int]:
    """Validate ``frame`` and turn every column into an encodable :class:`_Column`."""
    n_rows = len(frame)
    if not frame.index.equals(pd.RangeIndex(n_rows)):
        _fail(
            ValueError,
            "Native tables need a default 0..N-1 RangeIndex so row i stays row i of the "
            "arrays; call reset_index(drop=True) after any filtering, or index by position explicitly.",
        )
    if not frame.columns.is_unique:
        _fail(
            ValueError, f"Duplicate column names: {sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})}"
        )
    for name in frame.columns:
        if not isinstance(name, str) or not name or "/" in name:
            _fail(ValueError, f"Column name {name!r} must be a non-empty str without '/'.")
    if ID_COLUMN not in frame.columns:
        _fail(ValueError, f"Native tables require an {ID_COLUMN!r} column; got {list(frame.columns)}.")
    return [_plan_column(str(name), frame[name]) for name in frame.columns], n_rows


# ---------------------------------------------------------------------------
# Logical digest
# ---------------------------------------------------------------------------


def _chunks(array: Any, n: int) -> Iterator[np.ndarray]:
    for start in range(0, n, _DIGEST_CHUNK_ROWS):
        yield np.asarray(array[start : start + _DIGEST_CHUNK_ROWS])


def _numeric_bytes(chunk: np.ndarray) -> bytes:
    """Little-endian bytes with a single canonical NaN, independent of the stored byte order."""
    little = np.ascontiguousarray(chunk, dtype=chunk.dtype.newbyteorder("<"))
    if little.dtype.kind == "f":
        little = np.where(np.isnan(little), np.array(np.nan, dtype=little.dtype), little)
    return little.tobytes()


def _feed_numeric(hasher: Any, array: Any, n: int) -> None:
    for chunk in _chunks(array, n):
        hasher.update(_numeric_bytes(chunk))


def _feed_strings(length_hasher: Any, byte_hasher: Any, array: Any, n: int, mask: Any = None) -> None:
    """Hash strings as (length stream, byte stream); masked entries hash as ``""``."""
    for start, chunk in zip(range(0, n, _DIGEST_CHUNK_ROWS), _chunks(array, n), strict=True):
        values = chunk.astype(object)
        if mask is not None:
            values = np.where(np.asarray(mask[start : start + _DIGEST_CHUNK_ROWS]), "", values)
        encoded = [str(v).encode("utf-8") for v in values.tolist()]
        length_hasher.update(np.fromiter((len(b) for b in encoded), dtype="<i8", count=len(encoded)).tobytes())
        byte_hasher.update(b"".join(encoded))


def _feed_values(hasher: Any, array: Any, n: int, mask: Any = None) -> None:
    """Feed numeric values, zeroing masked entries so unspecified null payloads cannot matter."""
    for start, chunk in zip(range(0, n, _DIGEST_CHUNK_ROWS), _chunks(array, n), strict=True):
        if mask is not None:
            null = np.asarray(mask[start : start + _DIGEST_CHUNK_ROWS], dtype=bool)
            chunk = np.where(null, np.zeros((), dtype=chunk.dtype), chunk)
        hasher.update(_numeric_bytes(chunk))


def _column_digest(column: _Column, n_rows: int) -> str:
    """SHA-256 of one column's tag, null pattern and values, independent of chunking."""
    parts, encoding = column.parts, column.encoding
    expected_parts = {
        _ARRAY: ("values",),
        _STRING: ("values",),
        _NULLABLE_INT: ("values", "mask"),
        _NULLABLE_BOOL: ("values", "mask"),
        _NULLABLE_STRING: ("values", "mask"),
        _CATEGORICAL: ("codes", "categories"),
    }[encoding]
    missing = [p for p in expected_parts if p not in parts]
    if missing:
        _fail(ValueError, f"Column {column.name!r} ({encoding}) is missing parts {missing}.")
    row_parts = [p for p in expected_parts if p != "categories"]
    for part in row_parts:
        if int(parts[part].shape[0]) != n_rows:
            _fail(
                ValueError,
                f"Column {column.name!r} part {part!r} has {parts[part].shape[0]} rows; the table has {n_rows}.",
            )

    # Each stream hashes one logical component; combining stream digests keeps the result
    # independent of how rows were chunked while hashing.
    streams: list[Any] = []

    def stream() -> Any:
        hasher = hashlib.sha256()
        streams.append(hasher)
        return hasher

    if encoding == _ARRAY:
        _feed_numeric(stream(), parts["values"], n_rows)
    elif encoding == _STRING:
        _feed_strings(stream(), stream(), parts["values"], n_rows)
    elif encoding in (_NULLABLE_INT, _NULLABLE_BOOL):
        _feed_numeric(stream(), parts["mask"], n_rows)
        _feed_values(stream(), parts["values"], n_rows, mask=parts["mask"])
    elif encoding == _NULLABLE_STRING:
        _feed_numeric(stream(), parts["mask"], n_rows)
        _feed_strings(stream(), stream(), parts["values"], n_rows, mask=parts["mask"])
    else:
        categories = parts["categories"]
        n_categories = int(categories.shape[0])
        stream().update(f"{n_categories}".encode())
        if _is_string_dtype(categories.dtype):
            _feed_strings(stream(), stream(), categories, n_categories)
        else:
            _feed_numeric(stream(), categories, n_categories)
        codes = stream()
        for chunk in _chunks(parts["codes"], n_rows):
            codes.update(_numeric_bytes(chunk.astype("<i8")))

    final = hashlib.sha256(column.tag.encode("utf-8") + b"\0")
    for hasher in streams:
        final.update(hasher.digest())
    return final.hexdigest()


def _table_digest(columns: Sequence[_Column], n_rows: int, index_position: int) -> NativeTableDigest:
    per_column = {column.name: _column_digest(column, n_rows) for column in columns}
    overall = hashlib.sha256(f"{_DIGEST_TAG}\0{n_rows}\0{ID_COLUMN}\0{index_position}\0".encode())
    for name, digest in per_column.items():
        overall.update(f"{name}\0{digest}\0".encode())
    return NativeTableDigest(sha256=overall.hexdigest(), n_rows=n_rows, columns=per_column)


# ---------------------------------------------------------------------------
# Zarr storage
# ---------------------------------------------------------------------------


def _element_attrs(encoding: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    version = _NULLABLE_ENCODING_VERSION if encoding.startswith("nullable") else _ANNDATA_ENCODING_VERSION
    return {"encoding-type": encoding, "encoding-version": version, **(extra or {})}


def _put_array(parent: zarr.Group, key: str, values: np.ndarray, chunk_rows: int, is_string: bool) -> None:
    n = int(values.shape[0])
    step = max(1, min(n, chunk_rows))
    attrs = _element_attrs(_STRING if is_string else _ARRAY)
    array = parent.create_array(
        key,
        shape=(n,),
        chunks=(step,),
        dtype=str if is_string else values.dtype,
        attributes=attrs,
    )
    for start in range(0, n, step):
        array[start : start + step] = values[start : start + step]


def _write_column(table: zarr.Group, column: _Column, chunk_rows: int) -> None:
    if column.encoding in (_ARRAY, _STRING):
        _put_array(table, column.name, column.parts["values"], chunk_rows, column.encoding == _STRING)
        return
    group = table.create_group(column.name, attributes=_element_attrs(column.encoding, column.attrs))
    for part, values in column.parts.items():
        _put_array(group, part, values, chunk_rows, _is_string_dtype(values.dtype))


def _open_column(table: zarr.Group, name: str) -> _Column:
    """Open one stored column, validating that its structure matches its declared encoding."""
    try:
        node = table[name]
    except KeyError:
        _fail(ValueError, f"Native table is missing the array for column {name!r}; the table is incomplete or corrupt.")
    encoding = str(node.attrs.get("encoding-type", ""))
    if isinstance(node, zarr.Array):
        if encoding not in (_ARRAY, _STRING):
            _fail(ValueError, f"Column {name!r} is an array with unsupported encoding-type {encoding!r}.")
        return _Column(name, encoding, {"values": node}, {})
    group = node
    part_names = {
        _NULLABLE_INT: ("values", "mask"),
        _NULLABLE_BOOL: ("values", "mask"),
        _NULLABLE_STRING: ("values", "mask"),
        _CATEGORICAL: ("codes", "categories"),
    }.get(encoding)
    if part_names is None:
        _fail(ValueError, f"Column {name!r} is a group with unsupported encoding-type {encoding!r}.")
    parts: dict[str, Any] = {}
    for part in part_names:
        if part not in group:
            _fail(ValueError, f"Column {name!r} ({encoding}) is missing its {part!r} array; the table is corrupt.")
        parts[part] = group[part]
    return _Column(name, encoding, parts, {"ordered": bool(group.attrs.get("ordered", False))})


def _open_columns(table: zarr.Group, order: Sequence[str]) -> list[_Column]:
    return [_open_column(table, name) for name in order]


def _stored_order(table: zarr.Group) -> tuple[list[str], int]:
    """Column order (index column included) and the index column's position."""
    if str(table.attrs.get("encoding-type", "")) != "dataframe":
        _fail(
            ValueError,
            "Native table has no committed 'dataframe' manifest: the write that created it was "
            "interrupted or the group is not a native table. Re-run the writer or migration.",
        )
    version = int(cast(int, table.attrs.get(NATIVE_TABLE_FORMAT_ATTR, 0)))
    if version != NATIVE_TABLE_FORMAT_VERSION:
        _fail(
            ValueError,
            f"Native table format version {version} is not supported (expected {NATIVE_TABLE_FORMAT_VERSION}); "
            "upgrade RegRex to read this dataset.",
        )
    if table.attrs.get("_index") != ID_COLUMN:
        _fail(ValueError, f"Native table declares index {table.attrs.get('_index')!r}; expected {ID_COLUMN!r}.")
    for required in ("column-order", INDEX_POSITION_ATTR):
        if required not in table.attrs:
            _fail(ValueError, f"Native table manifest lacks {required!r}; the table is corrupt.")
    order = [str(c) for c in cast(list, table.attrs["column-order"])]
    position = int(cast(int, table.attrs[INDEX_POSITION_ATTR]))
    order.insert(position, ID_COLUMN)
    return order, position


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    _fail(TypeError, f"Provenance value {value!r} ({type(value).__name__}) is not JSON serializable.")


def _n_items(values: Any) -> int:
    """Length of a numpy/Zarr array or a plain sequence (Zarr arrays define no ``len``)."""
    shape = getattr(values, "shape", None)
    return int(shape[0]) if shape else len(values)


def check_id_alignment(table_ids: Any, expected_ids: Any, *, label: str) -> None:
    """Require two id sequences to be identical in length and order.

    Compares in bounded chunks, so neither side is fully materialized. Arguments may be numpy
    arrays, Zarr arrays or lists.

    Args:
        table_ids: Ids from the table.
        expected_ids: Ids the table must be aligned with, usually ``<species>/id``.
        label: What is being compared, for the error message.

    Raises:
        ValueError: Different lengths, or a mismatch (first mismatching position is reported).
    """
    n, n_expected = _n_items(table_ids), _n_items(expected_ids)
    if n != n_expected:
        _fail(ValueError, f"{label}: {n} rows but the ids to align with have {n_expected}.")
    for start in range(0, n, _DIGEST_CHUNK_ROWS):
        stop = start + _DIGEST_CHUNK_ROWS
        # object, not str: Zarr returns variable-length strings as numpy's StringDType, which has no str cast
        left = np.asarray(table_ids[start:stop]).astype(object)
        right = np.asarray(expected_ids[start:stop]).astype(object)
        bad = np.flatnonzero(left != right)
        if bad.size:
            position = start + int(bad[0])
            _fail(
                ValueError,
                f"{label}: id mismatch at row {position}: table {str(left[bad[0]])!r} != expected {str(right[bad[0]])!r} "
                f"({bad.size} mismatches in rows {start}-{start + len(left) - 1}). "
                "Rows must stay aligned with the arrays; the table was built for different data or in another order.",
            )


def validate_frame(frame: pd.DataFrame, kind: str, expected_ids: Any) -> tuple[list[_Column], int]:
    """Everything :func:`write_native_table` checks before writing, without writing anything.

    Raises:
        TypeError: A column has an unsupported dtype.
        ValueError: The frame is not row-aligned, has duplicate or missing ids, or its ids differ
            from ``expected_ids`` in length or order.
    """
    columns, n_rows = _plan_frame(frame)
    ids = frame[ID_COLUMN]
    if ids.isna().any() or not ids.map(lambda v: isinstance(v, str)).all():
        _fail(ValueError, f"[{kind}] the {ID_COLUMN!r} column must contain only non-null str.")
    if not ids.is_unique:
        duplicated = ids[ids.duplicated()].iloc[0]
        _fail(ValueError, f"[{kind}] duplicate {ID_COLUMN!r} values (first: {duplicated!r}); ids must be unique.")
    check_id_alignment(ids.to_numpy(dtype=object), expected_ids, label=f"[{kind}] table vs species ids")
    return columns, n_rows


def write_native_table(
    species_group: zarr.Group,
    kind: str,
    frame: pd.DataFrame,
    *,
    expected_ids: Any,
    provenance: Mapping[str, Any] | None = None,
    chunk_rows: int = DEFAULT_COLUMN_CHUNK_ROWS,
) -> NativeTableDigest:
    """Write ``frame`` as the native table ``<species>/tables/<kind>``.

    Failure-safe with respect to an *existing* table of that name: everything that can be
    validated ahead of time is (dtype/alignment checks, provenance JSON-encoding), and when
    ``kind`` already exists the replacement is written under a private staging name and read back
    and matched against the digest *before* the existing table is touched at all, so a failure at
    any point -- an unsupported provenance value, a write error, an interrupted process -- leaves
    the previous table exactly as readable as it was. Zarr has no atomic rename
    (``zarr.Group.move`` is unimplemented as of zarr 3.2.1), so replacing the existing group with
    the staged one is the one remaining step that cannot itself be made atomic; by that point the
    replacement has already been proven identical to what a direct write would have produced. A
    first-ever write (no existing table to protect) skips staging and writes ``kind`` directly.

    The caller publishes the table (registers the digest in the dataset inventory) only after
    this returns.

    Args:
        species_group: Open, writable species group.
        kind: Table kind, e.g. ``"coords"`` or ``"specificity"``.
        frame: Table with a default RangeIndex, an ``id`` column and supported column dtypes.
        expected_ids: ``<species>/id`` (array or sequence) the ``id`` column must match exactly.
        provenance: Small JSON-serializable descriptor stored in attrs (never large arrays).
        chunk_rows: Rows per stored chunk (physical only).

    Returns:
        The logical digest of the stored table.

    Raises:
        TypeError: A column has an unsupported dtype, or ``provenance`` is not JSON-serializable.
        ValueError: The frame is not row-aligned, has duplicate or missing ids, or the read-back differs.
    """
    columns, n_rows = validate_frame(frame, kind, expected_ids)
    order = [column.name for column in columns]
    index_position = order.index(ID_COLUMN)
    expected = _table_digest(columns, n_rows, index_position)
    # Encoded before any zarr write: an unsupported provenance value must never destroy an
    # already-published table just because it was discovered after the destructive step.
    payload = json.loads(json.dumps(dict(provenance or {}), default=_json_default))
    attrs = {
        **_element_attrs("dataframe"),
        "_index": ID_COLUMN,
        "column-order": [name for name in order if name != ID_COLUMN],
        INDEX_POSITION_ATTR: index_position,
        NATIVE_TABLE_FORMAT_ATTR: NATIVE_TABLE_FORMAT_VERSION,
        PROVENANCE_ATTR: payload,
        COLUMN_DIGESTS_ATTR: dict(expected.columns),
    }

    tables = species_group.require_group(TABLES_GROUP)
    replacing = kind in tables
    write_name = f"{_STAGING_PREFIX}{kind}" if replacing else kind
    if write_name in tables:
        # A staging group left behind by a previous crashed rewrite; never build on top of it.
        del tables[write_name]
    target = tables.create_group(write_name)
    for column in columns:
        _write_column(target, column, chunk_rows)

    stored = _table_digest(_open_columns(target, order), n_rows, index_position)
    if stored.sha256 != expected.sha256:
        changed = [name for name in order if stored.columns[name] != expected.columns[name]]
        del tables[write_name]
        _fail(ValueError, f"[{kind}] read-back differs from the written table in columns {changed}; not publishing.")
    target.update_attributes(attrs)

    if replacing:
        del tables[kind]
        table = tables.create_group(kind)
        for column in columns:
            _write_column(table, column, chunk_rows)
        table.update_attributes(attrs)
        del tables[write_name]
    else:
        table = target

    logger.info("Wrote native table %s (%d rows, %d columns).", table.path, n_rows, len(order))
    return expected


def open_native_table(species_group: zarr.Group, kind: str) -> zarr.Group | None:
    """The group ``<species>/tables/<kind>``, or ``None`` when it does not exist."""
    if TABLES_GROUP not in species_group:
        return None
    tables = species_group[TABLES_GROUP]
    if not isinstance(tables, zarr.Group) or kind not in tables:
        return None
    table = tables[kind]
    return table if isinstance(table, zarr.Group) else None


def describe_native_table(table: zarr.Group) -> NativeTableInfo:
    """Read a table's declared shape and provenance from attrs and array metadata only."""
    order, _ = _stored_order(table)
    return NativeTableInfo(
        n_rows=int(table[ID_COLUMN].shape[0]),  # type: ignore[union-attr]
        columns=tuple(order),
        format_version=int(cast(int, table.attrs[NATIVE_TABLE_FORMAT_ATTR])),
        provenance=dict(cast(Mapping, table.attrs.get(PROVENANCE_ATTR, {}))),
        column_digests=dict(cast(Mapping, table.attrs.get(COLUMN_DIGESTS_ATTR, {}))),
    )


def native_table_digest(table: zarr.Group) -> NativeTableDigest:
    """Recompute the logical digest from stored content (reads every column once)."""
    order, position = _stored_order(table)
    columns = _open_columns(table, order)
    return _table_digest(columns, int(columns[position].parts["values"].shape[0]), position)


def _read_column(column: _Column) -> Any:
    parts = {name: np.asarray(part[:]) for name, part in column.parts.items()}
    if column.encoding == _ARRAY:
        return parts["values"]
    if column.encoding == _STRING:
        return parts["values"].astype(object)
    if column.encoding == _NULLABLE_INT:
        return pd.arrays.IntegerArray(parts["values"], parts["mask"].astype(bool))
    if column.encoding == _NULLABLE_BOOL:
        return pd.arrays.BooleanArray(parts["values"].astype(bool), parts["mask"].astype(bool))
    if column.encoding == _NULLABLE_STRING:
        values = parts["values"].astype(object)
        values[parts["mask"].astype(bool)] = None
        return values
    categories = parts["categories"]
    return pd.Categorical.from_codes(
        parts["codes"].astype(np.int64),
        categories=pd.Index(categories.astype(object) if _is_string_dtype(categories.dtype) else categories),
        ordered=bool(column.attrs.get("ordered", False)),
    )


def read_native_table(table: zarr.Group, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Materialize a native table (or some of its columns) as a DataFrame with a RangeIndex.

    Only the requested columns are read. Column order is the stored order, restricted to
    ``columns``.

    Args:
        table: Open native table group.
        columns: Column names to load; ``None`` loads all of them.

    Raises:
        ValueError: The table is incomplete/corrupt/unsupported, or a requested column is absent.
    """
    order, _ = _stored_order(table)
    if columns is not None:
        unknown = [name for name in columns if name not in order]
        if unknown:
            _fail(ValueError, f"Native table {table.path!r} has no columns {unknown}; available: {order}.")
        order = [name for name in order if name in set(columns)]
    stored = _open_columns(table, order)
    n_rows = int(table[ID_COLUMN].shape[0])  # type: ignore[union-attr]
    data = {column.name: _read_column(column) for column in stored}
    return pd.DataFrame(data, index=pd.RangeIndex(n_rows), columns=order)
