"""Lossless reading of supervised sequence tables and literal column parsing.

This is the lowest layer of table handling: it knows CSV/TSV structure, source identity and row
locations, but nothing about DNA, targets, splits or stores. :func:`read_table` fingerprints and
parses the same bytes, rejects NUL bytes before the parser could truncate a field, rejects
repeated header names before pandas renames them, and rejects records whose width differs from
the header before pandas could turn a field into an index. The returned :class:`TableSource` is a
parsed snapshot: its frame is borrowed read-only by every consumer, and its content digest lets
preparation detect a frame that was modified after reading. :func:`integer_column` and
:func:`float_column` parse single scalar columns under the stored contract and are shared by
assay checks and export annotations.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

TAB_SUFFIXES = (".tsv", ".tab")
"""File suffixes read with a tab delimiter when none is declared; everything else is comma-separated."""

_INTEGER_PATTERN = r"[+-]?\d+"

RowLabel = Callable[[int], str]
"""Names one 0-based row of a frame in an error message."""


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def plain_row(index: int) -> str:
    """Name a frame row by its 0-based position (used by the in-memory datamodules after filtering)."""
    return f"row {index}"


@dataclass(frozen=True)
class TableIdentity:
    """What identifies a read table once its frame is no longer needed.

    Attributes:
        path: The file that was read.
        sha256: SHA-256 of its bytes.
        n_bytes: Its size.
        delimiter: The field delimiter used.
        n_rows: Data rows in the table.
    """

    path: Path
    sha256: str
    n_bytes: int
    delimiter: str
    n_rows: int

    @property
    def label(self) -> str:
        return f"table {self.path.name}"

    def provenance(self) -> dict[str, Any]:
        """The source identity recorded in annotation provenance."""
        return {"name": self.path.name, "sha256": self.sha256, "bytes": self.n_bytes, "delimiter": self.delimiter}


@dataclass(frozen=True)
class TableSource:
    """A table read losslessly: every cell is text, and the fingerprint is of the parsed bytes.

    Attributes:
        path: The file that was read.
        sha256: SHA-256 of its bytes.
        n_bytes: Its size.
        delimiter: The field delimiter used.
        frame: One row per data record, all columns ``str``; the index is a ``RangeIndex``.
            Borrowed read-only by every consumer; see :meth:`check_unchanged`.
        lines: 1-based file line on which each data record starts, so a quoted multi-line record
            is still named by its first line.
        frame_digest: Content digest of ``frame`` at read time (:func:`frame_digest`).
    """

    path: Path
    sha256: str
    n_bytes: int
    delimiter: str
    frame: pd.DataFrame
    lines: npt.NDArray[np.int64]
    frame_digest: str

    def check_unchanged(self) -> None:
        """Fail unless ``frame`` still holds exactly the values parsed from the file.

        Consumers borrow the frame read-only. A caller that edits it and then prepares or exports
        it would otherwise get provenance naming the file and its SHA-256 for values that are not in
        the file. Write the modified table and read it again instead.

        Raises:
            ValueError: The frame's columns or values differ from the parsed snapshot.
        """
        if frame_digest(self.frame) != self.frame_digest:
            _fail(
                ValueError,
                f"{self.label}: the parsed frame was modified after it was read, so its provenance would misstate "
                f"the source {self.path}. Write the modified table to a new file and read that instead.",
            )

    @property
    def identity(self) -> TableIdentity:
        """The frame-free identity of this table (path, fingerprint, size, delimiter, row count)."""
        return TableIdentity(self.path, self.sha256, self.n_bytes, self.delimiter, len(self.frame))

    @property
    def label(self) -> str:
        return self.identity.label

    def row(self, index: int) -> str:
        """Name a data row with its 0-based position and the file line it starts on."""
        return f"row {index} (line {int(self.lines[index])})"

    def provenance(self) -> dict[str, Any]:
        """The source identity recorded in annotation provenance."""
        return self.identity.provenance()


def frame_digest(frame: pd.DataFrame) -> str:
    """Content digest of a text frame (column names and cell values, in order)."""
    hasher = hashlib.sha256(repr([str(column) for column in frame.columns]).encode())
    hasher.update(pd.util.hash_pandas_object(frame.astype(str), index=False).to_numpy().tobytes())
    return hasher.hexdigest()


def _scan_records(
    text: str, delimiter: str
) -> tuple[list[str], list[int], tuple[int, int, str] | None, tuple[int, int, int] | None]:
    """Header, start line of each non-empty data record, the first NUL-bearing field and the first bad width.

    Blank lines are skipped as pandas skips them, so record positions match frame rows. The
    returned NUL location is ``(record_index, line, column_name)`` with ``record_index=-1`` for
    the header; the width location is ``(record_index, line, n_fields)`` for the first data record
    whose field count differs from the header's.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] = []
    lines: list[int] = []
    nul: tuple[int, int, str] | None = None
    width: tuple[int, int, int] | None = None
    line = 1
    for position, record in enumerate(reader):
        is_header = position == 0
        if is_header:
            header = record
        elif record:
            lines.append(line)
            if width is None and len(record) != len(header):
                width = (len(lines) - 1, line, len(record))
        if nul is None:
            for column, value in enumerate(record):
                if "\x00" in value:
                    name = header[column] if column < len(header) else f"#{column}"
                    nul = (-1 if is_header else len(lines) - 1, line, name)
                    break
        line = reader.line_num + 1
    return header, lines, nul, width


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
    header, lines, nul, width = _scan_records(text, delimiter)
    if nul is not None:
        record, line, column = nul
        where = "the header" if record < 0 else f"row {record} (line {line})"
        _fail(
            ValueError,
            f"{label}: {where} column {column!r} contains a NUL byte. Fields are never truncated; fix the table.",
        )
    if width is not None:
        record, line, n_fields = width
        _fail(
            ValueError,
            f"{label}: row {record} (line {line}) has {n_fields} field(s) but the header names {len(header)} "
            f"column(s). Every record must have one field per header column (an empty field is written as "
            "nothing between delimiters); fields are never dropped, filled or turned into an index.",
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
    return TableSource(
        path, sha256, len(source), delimiter, frame, np.asarray(lines, dtype=np.int64), frame_digest(frame)
    )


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
