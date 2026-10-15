"""Lossless reading and column conversion of supervised sequence tables.

A supervised sequence table is a CSV/TSV with one row per sequence, a DNA column and target
column(s). This module is the lowest layer of table handling and imports no sequence container
or storage code, so both the in-memory containers and the preparation/export layer
(:mod:`regrex.data.table_preparation`) can build on it:

* :func:`read_table` fingerprints and parses the same bytes, rejects NUL bytes before the parser
  could truncate a field, and rejects repeated header names before pandas renames them; the
  returned :class:`TableSource` names rows by their file line.
* :func:`continuous_targets`, :func:`categorical_labels` and :func:`one_hot_targets` are the one
  implementation of the ``(N, 1, C)`` continuous and one-hot conventions.
* :func:`exact_sequences`, :func:`integer_column`, :func:`float_column`, :func:`supplied_ids` and
  :func:`generated_ids` convert single columns under the stored contract.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.splitters import KFoldSplitter, Splitter
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUC_TO_IDX, seq_to_indices

logger = setup_logger(__name__)

TAB_SUFFIXES = (".tsv", ".tab")
"""File suffixes read with a tab delimiter when none is declared; everything else is comma-separated."""

_GENERATED_ID_DIGEST_CHARS = 12
_CONSTRUCT_PATTERN = f"[{''.join(NUC_TO_IDX)}]+"
_INTEGER_PATTERN = r"[+-]?\d+"

RowLabel = Callable[[int], str]
"""Names one 0-based row of a frame in an error message."""


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def plain_row(index: int) -> str:
    """Name a frame row by its 0-based position (used by the in-memory datamodules after filtering)."""
    return f"row {index}"


# --------------------------------------------------------------------------- #
# Lossless reading
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TableSource:
    """A table read losslessly: every cell is text, and the fingerprint is of the parsed bytes.

    Attributes:
        path: The file that was read.
        sha256: SHA-256 of its bytes.
        n_bytes: Its size.
        delimiter: The field delimiter used.
        frame: One row per data record, all columns ``str``; the index is a ``RangeIndex``.
        lines: 1-based file line on which each data record starts, so a quoted multi-line record
            is still named by its first line.
    """

    path: Path
    sha256: str
    n_bytes: int
    delimiter: str
    frame: pd.DataFrame
    lines: npt.NDArray[np.int64]

    @property
    def label(self) -> str:
        return f"table {self.path.name}"

    def row(self, index: int) -> str:
        """Name a data row with its 0-based position and the file line it starts on."""
        return f"row {index} (line {int(self.lines[index])})"

    def provenance(self) -> dict[str, Any]:
        """The source identity recorded in annotation provenance."""
        return {"name": self.path.name, "sha256": self.sha256, "bytes": self.n_bytes, "delimiter": self.delimiter}


def _scan_records(text: str, delimiter: str) -> tuple[list[str], list[int], tuple[int, int, str] | None]:
    """Header, start line of each non-empty data record, and the first NUL-bearing field, if any.

    Blank lines are skipped as pandas skips them, so record positions match frame rows. The
    returned NUL location is ``(record_index, line, column_name)`` with ``record_index=-1`` for
    the header.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] = []
    lines: list[int] = []
    nul: tuple[int, int, str] | None = None
    line = 1
    for position, record in enumerate(reader):
        is_header = position == 0
        if is_header:
            header = record
        elif record:
            lines.append(line)
        if nul is None:
            for column, value in enumerate(record):
                if "\x00" in value:
                    name = header[column] if column < len(header) else f"#{column}"
                    nul = (-1 if is_header else len(lines) - 1, line, name)
                    break
        line = reader.line_num + 1
    return header, lines, nul


def read_table(path: str | Path, *, delimiter: str | None = None) -> TableSource:
    """Read a CSV/TSV table with every cell as text, fingerprinting the exact bytes that are parsed.

    The file is read once into memory. Its SHA-256 is computed over those bytes, and the same
    bytes are decoded as UTF-8 and parsed, so the recorded identity is exactly what was read. NUL
    bytes and repeated header names are rejected before parsing: the pandas C parser would
    otherwise silently truncate a field at a NUL and rename repeated columns. Blank lines are
    skipped; empty fields stay ``""`` and literal text such as ``"NA"`` or ``"None"`` stays text.

    Args:
        path: The table. ``.tsv``/``.tab`` files default to a tab delimiter, others to a comma.
        delimiter: Explicit single-character field delimiter.

    Raises:
        FileNotFoundError: ``path`` is not a file.
        ValueError: The bytes are not UTF-8, a field holds a NUL byte, the header is empty or
            repeats a name, or the table has no data rows. Messages name the row, file line and
            column where relevant.
    """
    path = Path(path)
    label = f"table {path.name}"
    if not path.is_file():
        _fail(FileNotFoundError, f"{label}: no table at {path}.")
    if delimiter is None:
        delimiter = "\t" if path.suffix.lower() in TAB_SUFFIXES else ","
    elif len(delimiter) != 1:
        _fail(ValueError, f"{label}: delimiter must be one character; got {delimiter!r}.")
    source = path.read_bytes()
    sha256 = hashlib.sha256(source).hexdigest()
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail(ValueError, f"{label}: not UTF-8 text at byte {exc.start}: {exc.reason}.")
    header, lines, nul = _scan_records(text, delimiter)
    if nul is not None:
        record, line, column = nul
        where = "the header" if record < 0 else f"row {record} (line {line})"
        _fail(
            ValueError,
            f"{label}: {where} column {column!r} contains a NUL byte. Fields are never truncated; fix the table.",
        )
    if not any(name.strip() for name in header):
        _fail(ValueError, f"{label}: the first line must be a header naming the columns.")
    repeated = sorted({name for name in header if header.count(name) > 1})
    if repeated:
        _fail(ValueError, f"{label}: the header repeats column name(s) {repeated}; each column needs one name.")
    frame = pd.read_csv(io.StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
    if frame.empty:
        _fail(ValueError, f"{label}: the table has no data rows.")
    if len(frame) != len(lines):
        _fail(ValueError, f"{label}: counted {len(lines)} records but parsed {len(frame)} rows; check quoting.")
    return TableSource(path, sha256, len(source), delimiter, frame, np.asarray(lines, dtype=np.int64))


def require_columns(source: TableSource, columns: Mapping[str, str | None]) -> None:
    """Check that every declared ``{role: column}`` exists once, and that no column serves two roles.

    Raises:
        ValueError: A declared column is missing (the message lists the table's columns) or is
            named for more than one role.
    """
    declared = {role: name for role, name in columns.items() if name is not None}
    names = list(declared.values())
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        _fail(ValueError, f"{source.label}: column(s) {repeated} are declared for more than one role {declared}.")
    missing = {role: name for role, name in declared.items() if name not in source.frame.columns}
    if missing:
        _fail(
            ValueError,
            f"{source.label}: column(s) {missing} not found in {source.path}; have {list(source.frame.columns)}.",
        )


# --------------------------------------------------------------------------- #
# Target conversion
# --------------------------------------------------------------------------- #


def continuous_targets(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    label: str,
    row: RowLabel = plain_row,
) -> npt.NDArray[np.float32]:
    """Convert ordered target columns to finite ``float32`` ``(N, C)``; negative and zero values are valid.

    Raises:
        ValueError: ``columns`` is empty, or a cell is missing, non-numeric, NaN, infinite or
            overflows ``float32``. The message names the first bad row and column.
    """
    if not columns:
        _fail(ValueError, f"{label}: target columns must be non-empty.")
    stored = np.empty((len(frame), len(columns)), dtype=np.float32)
    for position, column in enumerate(columns):
        text = frame[column].astype(str)
        parsed = pd.to_numeric(text.str.strip(), errors="coerce").to_numpy(dtype=np.float64)
        with np.errstate(over="ignore"):
            values = parsed.astype(np.float32)
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            index = int(bad[0])
            _fail(
                ValueError,
                f"{label}: {row(index)} column {column!r} = {text.iloc[index]!r} is not a finite float32 target "
                f"({bad.size} row(s)); target columns must be numeric and finite, so missing, non-numeric, "
                "non-finite (NaN/inf) and float32-overflowing values are rejected, not imputed or dropped.",
            )
        stored[:, position] = values
    return stored


def categorical_labels(
    frame: pd.DataFrame,
    column: str,
    class_order: Sequence[str] | None,
    *,
    label: str,
    row: RowLabel = plain_row,
) -> tuple[npt.NDArray[np.int64], list[str]]:
    """Resolve the class order and convert a label column to class indices ``(N,)``.

    ``class_order=None`` resolves the sorted distinct labels (the named default of the
    classification datamodule); a supplied order is kept exactly, including a non-alphabetical one.

    Raises:
        ValueError: The supplied order is empty, repeats a name or holds an empty name, or a label
            is not in the order. The message names the first unknown row and lists the unknown labels.
    """
    raw = frame[column].astype(str)
    if class_order is None:
        order = sorted(set(raw.tolist()))
    else:
        order = [str(name) for name in class_order]
        if not order or any(not name.strip() for name in order) or len(set(order)) != len(order):
            _fail(ValueError, f"{label}: class_names must be distinct non-empty names; got {list(class_order)}.")
    index_of = {name: i for i, name in enumerate(order)}
    unknown_rows = np.flatnonzero(~raw.isin(index_of).to_numpy())
    if unknown_rows.size:
        first = int(unknown_rows[0])
        unknown = sorted(set(raw.iloc[unknown_rows].tolist()))
        _fail(
            ValueError,
            f"{label}: {row(first)} column {column!r} = {raw.iloc[first]!r} is not in class_names {order} "
            f"({unknown_rows.size} row(s); labels not in class_names: {unknown}).",
        )
    return raw.map(index_of).to_numpy().astype(np.int64), order


def one_hot_targets(labels: npt.ArrayLike, num_classes: int) -> npt.NDArray[np.float32]:
    """One-hot class targets ``(N, 1, C)`` as ``float32`` from class indices ``(N,)``.

    The singleton bin axis lines up with a scalar model's ``(B, 1, C)`` output in the
    cross-entropy path; it is the stored and in-memory categorical target layout.

    Raises:
        ValueError: ``labels`` is not 1-D or holds an index outside ``[0, num_classes)``.
    """
    indices = np.asarray(labels, dtype=np.int64)
    if indices.ndim != 1:
        _fail(ValueError, f"labels must be 1-D class indices; got shape {indices.shape}.")
    if indices.size and (indices.min() < 0 or indices.max() >= num_classes):
        _fail(ValueError, f"labels must be in [0, {num_classes}); got range [{indices.min()}, {indices.max()}].")
    targets = np.zeros((indices.size, 1, num_classes), dtype=np.float32)
    targets[np.arange(indices.size), 0, indices] = 1.0
    return targets


def check_stratified_folds(labels: npt.NDArray[np.int64], num_classes: int, splitter: Splitter, *, label: str) -> None:
    """Reject a stratified K-fold split that some class is too small to fill.

    Raises:
        ValueError: ``splitter`` is a :class:`~regrex.data.splitters.KFoldSplitter` and the smallest
            class has fewer samples than ``n_splits``.
    """
    if not isinstance(splitter, KFoldSplitter):
        return
    min_count = int(np.bincount(labels, minlength=num_classes).min()) if num_classes else 0
    if min_count < splitter.n_splits:
        _fail(
            ValueError,
            f"{label}: smallest class has {min_count} samples < n_splits={splitter.n_splits}; "
            "stratified K-fold needs at least n_splits samples per class.",
        )


# --------------------------------------------------------------------------- #
# Strict column conversion for stored preparation
# --------------------------------------------------------------------------- #


def exact_sequences(
    frame: pd.DataFrame, column: str, length: int, *, label: str, row: RowLabel
) -> npt.NDArray[np.int8]:
    """Validate exact uppercase ``ACGTN`` strings of ``length`` bp and encode them as ``(N, length)``.

    Nothing is trimmed, case-folded, cropped or padded.

    Raises:
        ValueError: A cell is empty, holds another character, or has another length.
    """
    values = frame[column].astype(str)
    malformed = np.flatnonzero(~values.str.fullmatch(_CONSTRUCT_PATTERN).to_numpy(dtype=bool))
    if malformed.size:
        index = int(malformed[0])
        value = values.iloc[index]
        detail = "is empty" if not value else f"has character(s) {sorted(set(value) - set(NUC_TO_IDX))}"
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} {detail}; sequences must be uppercase "
            f"{''.join(NUC_TO_IDX)} ({malformed.size} malformed row(s)). Sequences are not case-folded or cleaned.",
        )
    lengths = values.str.len().to_numpy()
    wrong = np.flatnonzero(lengths != length)
    if wrong.size:
        index = int(wrong[0])
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} is {int(lengths[index])} bp, not the declared sequence "
            f"length {length} ({wrong.size} row(s) differ). Sequences are stored as supplied: nothing is "
            "appended, cropped or padded.",
        )
    return seq_to_indices("".join(values.tolist())).reshape(len(values), length)


def integer_column(frame: pd.DataFrame, column: str, *, label: str, row: RowLabel) -> npt.NDArray[np.int64]:
    """Parse a text column as integers (optional sign, digits only).

    Raises:
        ValueError: A cell is not an integer literal.
    """
    values = frame[column].astype(str)
    malformed = np.flatnonzero(~values.str.fullmatch(_INTEGER_PATTERN).to_numpy(dtype=bool))
    if malformed.size:
        index = int(malformed[0])
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} = {values.iloc[index]!r} is not an integer "
            f"({malformed.size} row(s)).",
        )
    return values.to_numpy().astype(np.int64)


def float_column(frame: pd.DataFrame, column: str, *, label: str, row: RowLabel) -> npt.NDArray[np.float64]:
    """Parse a text column as floats; an empty cell is missing (NaN), anything else must parse.

    Raises:
        ValueError: A non-empty cell is not a number.
    """
    values = frame[column].astype(str).str.strip()
    parsed = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    bad = np.flatnonzero(np.isnan(parsed) & (values != "").to_numpy())
    if bad.size:
        index = int(bad[0])
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} = {values.iloc[index]!r} is not a number ({bad.size} row(s)).",
        )
    return parsed


def supplied_ids(frame: pd.DataFrame, column: str, *, label: str, row: RowLabel) -> list[str]:
    """Return supplied IDs exactly, requiring them to be non-blank and unique.

    Raises:
        ValueError: An ID is blank or repeated (the message lists the rows sharing it).
    """
    values = frame[column].astype(str)
    empty = np.flatnonzero((values.str.strip() == "").to_numpy())
    if empty.size:
        index = int(empty[0])
        _fail(ValueError, f"{label}: {row(index)} column {column!r} is empty ({empty.size} row(s)).")
    repeated = values.duplicated(keep=False).to_numpy()
    if repeated.any():
        first = values[repeated].iloc[0]
        rows = np.flatnonzero((values == first).to_numpy()).tolist()
        _fail(
            ValueError,
            f"{label}: column {column!r} repeats ID {first!r} at rows {rows} "
            f"({int(repeated.sum())} row(s) share an ID). Supplied IDs must be unique.",
        )
    return values.tolist()


def generated_ids(source_rows: npt.ArrayLike, n_source_rows: int, source_sha256: str) -> list[str]:
    """Deterministic row IDs naming the original source row: :data:`GENERATED_ID_FORMAT`.

    Args:
        source_rows: 0-based data row in the source table of each retained row, in order.
        n_source_rows: Data rows in the source table; sets the zero padding width, so IDs are the
            same whether or not rows were filtered.
        source_sha256: SHA-256 of the source table's bytes.
    """
    rows = np.asarray(source_rows, dtype=np.int64).ravel()
    width = len(str(max(n_source_rows - 1, 0)))
    prefix = source_sha256[:_GENERATED_ID_DIGEST_CHARS]
    return [f"{prefix}-{int(index):0{width}d}" for index in rows]


GENERATED_ID_FORMAT = f"<first {_GENERATED_ID_DIGEST_CHARS} hex digits of source sha256>-<0-based source row>"
