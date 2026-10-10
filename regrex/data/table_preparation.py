"""Shared preparation of supervised sequence tables: lossless reading, target conversion and storage.

A supervised sequence table is a CSV/TSV with one row per sequence, a DNA column and target
column(s). Three consumers share this module:

* the in-memory table datamodules (:mod:`regrex.data.sequence_table` and its regression and
  classification subclasses), which read the table here and then apply their explicit legacy
  normalization before building :class:`~regrex.data.sequence_data.SequenceData`;
* :func:`prepare_table_store`, which writes an exact, already prepared table to a persistent
  dataset store that ``regrex.Data(path)`` opens;
* the lentiMPRA recipe in :mod:`regrex.data.mpra_preparation`, which adds assay defaults and the
  fold policy on top of :func:`prepare_table_store`.

Reading (:func:`read_table`) fingerprints and parses the same bytes, rejects NUL bytes before the
parser could truncate a field, and rejects repeated header names before pandas renames them.
Target conversion (:func:`continuous_targets`, :func:`categorical_labels`, :func:`one_hot_targets`)
is the one implementation of the ``(N, 1, C)`` continuous and one-hot conventions. Stored
validation and publication stay with :mod:`regrex.data.dataset_store`,
:mod:`regrex.data.annotation_access` and :mod:`regrex.data.target_storage`.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotations import GEOMETRY_VARIABLES, SEQUENCES, SPLIT_NAMES, VariableInfo, VariableKind, split_info
from regrex.data.dataset_store import DuplicateSequencePolicy
from regrex.data.splitters import ColumnSplitter, KFoldSplitter, Splitter, split_assignments
from regrex.data.store_assembly import AnnotationTable, write_species_dataset
from regrex.data.target_storage import TargetMetadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUC_TO_IDX, seq_to_indices

logger = setup_logger(__name__)

TAB_SUFFIXES = (".tsv", ".tab")
"""File suffixes read with a tab delimiter when none is declared; everything else is comma-separated."""

SOURCE_ROW_VARIABLE = "source_row"
"""Sequence variable holding each row's 0-based data row in the source table."""

PRODUCED_BY = "regrex.data.table_preparation.prepare_table_store"

_GENERATED_ID_DIGEST_CHARS = 12
_CONSTRUCT_PATTERN = f"[{''.join(NUC_TO_IDX)}]+"
_INTEGER_PATTERN = r"[+-]?\d+"
_EXAMPLES = 3


def _geometry_description(name: str) -> str:
    """Describe one loader geometry count; every count is 0 for an intact prepared sequence.

    The names come from :data:`~regrex.data.annotations.GEOMETRY_VARIABLES`, so a store written here
    carries whatever padding, stored-window padding and target-invalidity variables the loader
    defines, all zero: no fill, no shift flank, and every target bin covers the sequence.
    """
    return f"Loader geometry count {name!r}: 0, because prepared sequences are stored intact without fill or flank."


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


def generated_ids(n_rows: int, source_sha256: str) -> list[str]:
    """Deterministic row IDs ``<first 12 hex digits of the source SHA-256>-<zero-padded 0-based row>``."""
    width = len(str(max(n_rows - 1, 0)))
    prefix = source_sha256[:_GENERATED_ID_DIGEST_CHARS]
    return [f"{prefix}-{index:0{width}d}" for index in range(n_rows)]


GENERATED_ID_FORMAT = f"<first {_GENERATED_ID_DIGEST_CHARS} hex digits of source sha256>-<0-based row>"


# --------------------------------------------------------------------------- #
# Stored preparation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ContinuousTargets:
    """Ordered continuous target columns; each becomes one track, ``target`` is ``(N, 1, C)`` float32."""

    columns: Sequence[str]


@dataclass(frozen=True)
class CategoricalTarget:
    """One label column one-hot encoded over ``class_order``; ``None`` records the sorted labels."""

    column: str
    class_order: Sequence[str] | None = None


TargetRecipe = ContinuousTargets | CategoricalTarget


@dataclass(frozen=True)
class AnnotationColumn:
    """A source column carried into the sequences annotation.

    Attributes:
        kind: ``"str"`` keeps the text; ``"int"`` and ``"float"`` parse it. A coordinate column
            (``chromosome``, ``start``, ``end``) takes its kind from the annotation schema.
        description: One line saying what the values mean; coordinates default to the canonical
            descriptions. Pass a :class:`~regrex.data.annotations.VariableInfo` for attrs.
    """

    kind: Literal["str", "int", "float"] = "str"
    description: str | VariableInfo | None = None


@dataclass(frozen=True)
class TablePreparation:
    """Summary of a prepared table store.

    Attributes:
        store_path: The written store; open it with ``regrex.Data(store_path)``.
        species: Species group holding the sequences.
        n_rows: Number of sequences ``N``.
        split_column: The stored sequences variable with role ``split``.
        split_counts: Rows per split value, in ``train``/``val``/``test`` order.
        track_ids: Ordered track IDs (target columns, or the class order).
        source_sha256: SHA-256 of the source table's bytes.
        duplicate_sequence_rows: Rows whose sequence occurs more than once.
        cross_split_sequences: Distinct sequences that occur in more than one split.
    """

    store_path: Path
    species: str
    n_rows: int
    split_column: str
    split_counts: Mapping[str, int]
    track_ids: tuple[str, ...]
    source_sha256: str
    duplicate_sequence_rows: int
    cross_split_sequences: int


_NO_ANNOTATIONS: Mapping[str, AnnotationColumn] = {}


def _duplicates(
    sequences: pd.Series, splits: npt.NDArray[np.str_], ids: Sequence[str], *, label: str
) -> tuple[int, int]:
    """Count duplicate-sequence rows and sequences shared between splits; warn about the latter."""
    repeated = sequences.duplicated(keep=False).to_numpy()
    frame = pd.DataFrame({"seq": sequences.to_numpy(), "split": splits, "id": list(ids)})[repeated]
    split_sets = frame.groupby("seq", sort=False)["split"].nunique()
    shared = split_sets[split_sets > 1]
    if len(shared):
        examples = [
            frame.loc[frame["seq"] == seq, ["id", "split"]].to_dict("records") for seq in shared.index[:_EXAMPLES]
        ]
        logger.warning(
            "%s: %d distinct sequence(s) occur in more than one split; splits are kept as supplied. Examples: %s",
            label,
            len(shared),
            examples,
        )
    return int(repeated.sum()), len(shared)


def _splitter_provenance(splitter: Splitter, seed: int, *, strict_supplied: bool) -> dict[str, Any]:
    """Strategy type, parameters and seed, as JSON; a live object is never serialized."""
    parameters: dict[str, Any] = dataclasses.asdict(splitter) if dataclasses.is_dataclass(splitter) else {}
    record: dict[str, Any] = {
        "strategy": type(splitter).__name__,
        "parameters": parameters,
        "describe": splitter.describe(),
    }
    if strict_supplied:
        record["policy"] = "supplied"
    else:
        record["policy"] = "generated"
        record["seed"] = seed
    return record


def _annotation_values(
    source: TableSource, name: str, column: AnnotationColumn, *, label: str
) -> tuple[np.ndarray, str | VariableInfo | None]:
    kind: VariableKind = SEQUENCES.coordinates.get(name, column.kind)
    if name in SEQUENCES.coordinates and column.kind != "str" and column.kind != kind:
        _fail(ValueError, f"{label}: coordinate column {name!r} is {kind}, not {column.kind}.")
    frame = source.frame
    if kind == "int":
        return integer_column(frame, name, label=label, row=source.row), column.description
    if kind == "float":
        return float_column(frame, name, label=label, row=source.row), column.description
    return frame[name].astype(str).to_numpy(dtype=object), column.description


def prepare_table_store(
    source: str | Path | TableSource,
    output_path: str | Path,
    *,
    species: str,
    sequence_column: str,
    sequence_length: int,
    target: TargetRecipe,
    splitter: Splitter,
    duplicate_sequence_policy: DuplicateSequencePolicy,
    seed: int = 0,
    split_name: str = "split",
    id_column: str | None = None,
    annotations: Mapping[str, AnnotationColumn] = _NO_ANNOTATIONS,
    delimiter: str | None = None,
    description: str | None = None,
    produced_by: str = PRODUCED_BY,
    recipe: Mapping[str, Any] | None = None,
) -> TablePreparation:
    """Write an exact supervised sequence table to a new single-species dataset store.

    Rows keep their source order and are identified by ``id_column`` or by generated IDs
    (:data:`GENERATED_ID_FORMAT`, recorded as generated). Sequences must already be prepared:
    uppercase ``ACGTN`` of exactly ``sequence_length`` bp. The store holds ``seq`` as canonical
    integer DNA ``(N, sequence_length)``, ``target`` as ``float32`` ``(N, 1, C)`` with its kind
    declared through :mod:`regrex.data.target_storage`, and ``id`` ``(N,)``. The tracks annotation
    lists the target columns or the class order. The sequences annotation holds the split variable
    (role ``split``), :data:`SOURCE_ROW_VARIABLE`, the requested ``annotations`` and zero padding
    and target-invalidity counts, so the loader serves all-content ``content_mask`` and all-valid
    ``target_mask``. Its provenance records the source fingerprint, the declared columns and the
    target, split, ID and duplicate policies.

    Splits come from ``splitter``. A :class:`~regrex.data.splitters.ColumnSplitter` must be
    ``strict``: its column is stored under its own name with the exact ``train``/``val``/``test``
    values, and ``unassigned`` or unknown values fail. Any other strategy generates assignments
    from ``seed`` (stratified by class for a categorical target), stored under ``split_name`` in
    source order; strategy, parameters and seed are recorded. Every row must be assigned exactly once.

    The store is written into a hidden sibling directory and renamed to ``output_path`` only
    after every write succeeds; a failed run leaves nothing at ``output_path``.

    Args:
        source: The table path, or a :class:`TableSource` already read with :func:`read_table`.
        output_path: New local store path; must not exist.
        species: Species group name.
        sequence_column: Column of exact sequences.
        sequence_length: Required length of every sequence (bp).
        target: :class:`ContinuousTargets` or :class:`CategoricalTarget`.
        splitter: Split strategy.
        duplicate_sequence_policy: Stored duplicate handling: ``"reject"``, ``"allow"`` (duplicates stay
            distinct observations; cross-split duplicates are reported) or ``"auto"`` (allowed only at
            distinct complete coordinates).
        seed: Seed for a generating splitter.
        split_name: Stored split variable for a generating splitter.
        id_column: Unique non-blank IDs; ``None`` generates them.
        annotations: Further source columns to store, by name.
        delimiter: Field delimiter when ``source`` is a path; see :func:`read_table`.
        description: One line describing the sequences annotation.
        produced_by: Component recorded as the annotations' producer.
        recipe: Extra JSON provenance recorded under ``recipe`` (for example an assay's policies).

    Returns:
        The written store's summary.

    Raises:
        FileExistsError: ``output_path`` exists.
        FileNotFoundError: The table does not exist.
        ValueError: A declared column is missing, clashes with a stored name or serves two roles; a
            row has a malformed sequence, invalid target, unknown label, invalid split value or
            invalid ID; a fold strategy is infeasible; or the split does not cover every row once.
    """
    if "://" in str(output_path):
        _fail(ValueError, f"output_path must be a local filesystem path; got {str(output_path)!r}.")
    output_path = Path(output_path)
    if output_path.exists() or output_path.is_symlink():
        _fail(
            FileExistsError,
            f"{output_path} already exists; refusing to overwrite it. Choose a new output path, or remove the "
            "existing store yourself first.",
        )
    if not isinstance(source, TableSource):
        source = read_table(source, delimiter=delimiter)
    label = source.label
    row = source.row
    if not isinstance(species, str) or not species.strip():
        _fail(ValueError, f"{label}: species must be a non-empty name; got {species!r}.")
    if sequence_length < 1:
        _fail(ValueError, f"{label}: sequence_length must be positive; got {sequence_length}.")
    if duplicate_sequence_policy not in ("auto", "allow", "reject"):
        _fail(
            ValueError,
            f"{label}: duplicate_sequence_policy must be auto, allow or reject; got {duplicate_sequence_policy!r}.",
        )

    column_splitter = splitter if isinstance(splitter, ColumnSplitter) else None
    supplied_split = column_splitter is not None
    if column_splitter is not None and not column_splitter.strict:
        _fail(
            ValueError,
            f"{label}: stored preparation needs ColumnSplitter(..., strict=True), so split values are stored "
            "exactly and unknown values fail instead of being dropped.",
        )
    if column_splitter is not None and tuple(column_splitter.split_labels) != SPLIT_NAMES:
        _fail(
            ValueError,
            f"{label}: a stored split column must use the values {list(SPLIT_NAMES)}; got {column_splitter.split_labels}.",
        )
    split_column = column_splitter.split_column if column_splitter is not None else split_name
    target_columns = list(target.columns) if isinstance(target, ContinuousTargets) else [target.column]
    columns: dict[str, str | None] = {
        "sequence": sequence_column,
        **{f"target[{i}]": name for i, name in enumerate(target_columns)},
        "id": id_column,
    }
    if supplied_split:
        columns["split"] = split_column
    for name in annotations:
        columns[f"annotation[{name}]"] = name
    require_columns(source, columns)
    stored_names = [split_column, SOURCE_ROW_VARIABLE, *GEOMETRY_VARIABLES, SEQUENCES.id_name]
    clashing = sorted({*annotations} & {*stored_names} - ({split_column} if supplied_split else set()))
    if not supplied_split and split_name in annotations:
        clashing.append(split_name)
    if clashing:
        _fail(
            ValueError,
            f"{label}: annotation column(s) {sorted(set(clashing))} use names the preparation writes itself "
            f"{stored_names}; rename them in the table.",
        )
    frame = source.frame
    n_rows = len(frame)

    seq = exact_sequences(frame, sequence_column, sequence_length, label=label, row=row)
    ids = (
        supplied_ids(frame, id_column, label=label, row=row)
        if id_column is not None
        else generated_ids(n_rows, source.sha256)
    )
    target_metadata: TargetMetadata
    if isinstance(target, ContinuousTargets):
        values = continuous_targets(frame, target_columns, label=label, row=row)
        target_array = values[:, None, :]
        track_ids = tuple(target_columns)
        target_metadata = {"kind": "continuous"}
        stratify = None
        target_provenance: dict[str, Any] = {"kind": "continuous", "columns": list(target_columns)}
    else:
        labels, order = categorical_labels(frame, target.column, target.class_order, label=label, row=row)
        check_stratified_folds(labels, len(order), splitter, label=label)
        target_array = one_hot_targets(labels, len(order))
        track_ids = tuple(order)
        target_metadata = {"kind": "categorical", "class_order": list(order)}
        stratify = labels
        target_provenance = {
            "kind": "categorical",
            "column": target.column,
            "class_order": list(order),
            "class_order_policy": "supplied" if target.class_order is not None else "sorted_labels",
        }

    indices = splitter.split(frame, stratify_labels=stratify, seed=seed)
    splits = split_assignments(indices, n_rows, label=f"{label} {splitter.describe()}")

    sequences = pd.DataFrame({SEQUENCES.id_name: ids, split_column: splits})
    variables: dict[str, str | VariableInfo] = {
        split_column: split_info(
            f"Split assignment supplied in column {split_column!r} of the source table."
            if supplied_split
            else f"Split generated by {splitter.describe()} with seed {seed}, in source row order.",
            strategy=type(splitter).__name__,
        )
    }
    for name, column in annotations.items():
        sequences[name], info = _annotation_values(source, name, column, label=label)
        if info is None and name not in SEQUENCES.coordinates:
            _fail(ValueError, f"{label}: annotation column {name!r} needs a description.")
        if info is not None:
            variables[name] = info
    sequences[SOURCE_ROW_VARIABLE] = np.arange(n_rows, dtype=np.int64)
    variables[SOURCE_ROW_VARIABLE] = "0-based data row of the sequence in the source table."
    for name in GEOMETRY_VARIABLES:
        sequences[name] = np.zeros(n_rows, dtype=np.int32)
        variables[name] = _geometry_description(name)

    duplicate_rows, cross_split = _duplicates(frame[sequence_column], splits, ids, label=label)
    split_counts = {name: int((splits == name).sum()) for name in SPLIT_NAMES}
    provenance: dict[str, Any] = {
        "source": source.provenance(),
        "columns": columns,
        "sequence": {"policy": "as_supplied", "length": sequence_length},
        "target": target_provenance,
        "split": {"column": split_column, **_splitter_provenance(splitter, seed, strict_supplied=supplied_split)},
        "ids": {"policy": "supplied", "column": id_column}
        if id_column is not None
        else {"policy": "generated_row_position", "format": GENERATED_ID_FORMAT},
        "duplicates": {
            "policy": duplicate_sequence_policy,
            "duplicate_rows": duplicate_rows,
            "cross_split_sequences": cross_split,
        },
    }
    if recipe is not None:
        provenance["recipe"] = dict(recipe)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(f".{output_path.name}.partial-{uuid4().hex}")
    try:
        write_species_dataset(
            staging,
            species,
            seq=seq,
            targets={"target": target_array},
            ids=ids,
            sequences=AnnotationTable(
                sequences,
                description or f"Prepared sequences ({sequence_length} bp) from a table, in source row order.",
                variables=variables,
                provenance=provenance,
            ),
            tracks=AnnotationTable(
                pd.DataFrame({"track_id": list(track_ids)}),
                f"{target_provenance['kind'].capitalize()} target(s) from a table: {list(track_ids)}.",
                provenance={"source": provenance["source"], "target": target_provenance},
            ),
            target_metadata={"target": target_metadata},
            produced_by=produced_by,
            duplicate_sequence_policy=duplicate_sequence_policy,
        )
        os.rename(staging, output_path)
    except BaseException:
        logger.error("%s: preparation failed; removing the partial store %s.", label, staging)
        shutil.rmtree(staging, ignore_errors=True)
        raise

    logger.info(
        "%s: wrote %s (%d sequences, %d bp, %d track(s), splits %s).",
        label,
        output_path,
        n_rows,
        sequence_length,
        len(track_ids),
        split_counts,
    )
    return TablePreparation(
        store_path=output_path,
        species=species,
        n_rows=n_rows,
        split_column=split_column,
        split_counts=split_counts,
        track_ids=track_ids,
        source_sha256=source.sha256,
        duplicate_sequence_rows=duplicate_rows,
        cross_split_sequences=cross_split,
    )
