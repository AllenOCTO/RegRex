"""Shared preparation of supervised sequence tables under an explicit policy.

:func:`prepare_table` turns a read :class:`~regrex.data.preparation.table_source.TableSource` and a
:class:`TableSpecification` into one authoritative :class:`PreparedTable`: the retained rows in
source order, their final encoded sequences and content geometry, converted targets with their
ordered meaning, validated split membership and the record of what the policy did. Two consumers
build on it without preparing anything again: the table datamodules
(:mod:`regrex.data.loading.sequence_table`), whose ``setup()`` serves the prepared arrays, and table export
(:mod:`regrex.data.preparation.table_export`), which maps them into the stored schema. This module imports no
persistence or Lightning code.

Ownership: the source frame is read here and nowhere later. The result is self-contained: it owns
every array it holds (sequences, geometry, targets, membership, resolved IDs and parsed annotation
values) and keeps only the source's frame-free :class:`~regrex.data.preparation.table_source.TableIdentity`,
so a consumer can drop the source, or the file can change, without affecting what the result
describes. Neither the specification nor its splitter is retained: the names and settings the
export needs (length, split column, strategy) are copied into the result, and annotation metadata
is deep-copied, so editing the caller's objects after preparation changes nothing. The source and
the specification are never mutated. Built-in splitters are
deterministic for the explicit seed and do not mutate their input (see
:class:`~regrex.data.preparation.splitters.Splitter`).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.preparation.splitters import (
    ColumnSplitter,
    SplitIndices,
    Splitter,
    check_stratified_folds,
    split_assignments,
)
from regrex.data.preparation.table_source import (
    RowLabel,
    TableIdentity,
    TableSource,
    float_column,
    integer_column,
    require_columns,
)
from regrex.data.preparation.target_conversion import categorical_labels, continuous_targets
from regrex.data.storage.annotations import (
    COORDINATE_DESCRIPTIONS,
    ROLE_COORDINATE,
    SEQUENCES,
    SPLIT_NAMES,
    VariableInfo,
    VariableKind,
)
from regrex.data.targets.encoding import one_hot_targets
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, seq_to_indices
from regrex.utils.sequence_utils import center_pad_or_crop, content_mask_for_length

__all__ = [
    "GENERATED_ID_FORMAT",
    "PREPARATION_MODES",
    "AnnotationColumn",
    "CategoricalTarget",
    "ContinuousTargets",
    "PreparedAnnotation",
    "PreparedTable",
    "TablePreparationMode",
    "TableSpecification",
    "TargetKind",
    "TargetRecipe",
    "exact_sequences",
    "generated_ids",
    "prepare_table",
    "supplied_ids",
]

logger = setup_logger(__name__)

_CONSTRUCT_PATTERN = f"[{''.join(NUC_TO_IDX)}]+"
_CLEANED_PATTERN = f"[{''.join(NUC_TO_IDX)}{''.join(NUC_TO_IDX).lower()}]+"
_BLANK_ROWS = "blank_sequence_or_target"
_UNASSIGNED_ROWS = "unassigned_split"


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


# --------------------------------------------------------------------------- #
# Specification and policies
# --------------------------------------------------------------------------- #

TablePreparationMode = Literal["strict", "configured"]
PREPARATION_MODES: tuple[TablePreparationMode, ...] = ("strict", "configured")
"""The two preparation policies.

``"strict"`` stores the table exactly: every sequence must already be uppercase ``ACGTN`` of the
declared length, every row must have valid targets and an exact canonical split value, and nothing
is cleaned, dropped, cropped or padded.

``"configured"`` is the table datamodules' documented policy, shared by loading and export, in
this order: whitespace is removed from sequences and target cells are trimmed; rows with a blank
sequence or target are dropped; for a categorical target the class order is resolved over all
remaining rows (so an unknown label anywhere fails and the vocabulary does not depend on the
split); the splitter runs over those rows, and a tolerant
:class:`~regrex.data.preparation.splitters.ColumnSplitter` matches values ignoring case and surrounding
whitespace while leaving rows with unknown values in no split; rows in no split are excluded; only
then are the retained rows' sequences validated and centre cropped/padded to the declared length
with ``N`` fill and their continuous targets parsed. An invalid sequence or regression value on an
excluded row therefore never fails loading or export, exactly as the datamodules behaved before
export existed.
"""

TargetKind = Literal["continuous", "categorical"]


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

_GENERATED_ID_DIGEST_CHARS = 12


def supplied_ids(values: npt.ArrayLike, column: str, *, label: str, row: RowLabel) -> list[str]:
    """Return supplied IDs exactly, requiring them to be non-blank and unique.

    Raises:
        ValueError: An ID is blank or repeated (the message lists the rows sharing it).
    """
    ids = pd.Series(np.asarray(values, dtype=object)).astype(str)
    empty = np.flatnonzero((ids.str.strip() == "").to_numpy())
    if empty.size:
        index = int(empty[0])
        _fail(ValueError, f"{label}: {row(index)} column {column!r} is empty ({empty.size} row(s)).")
    repeated = ids.duplicated(keep=False).to_numpy()
    if repeated.any():
        first = ids[repeated].iloc[0]
        rows = np.flatnonzero((ids == first).to_numpy()).tolist()
        _fail(
            ValueError,
            f"{label}: column {column!r} repeats ID {first!r} at rows {rows} "
            f"({int(repeated.sum())} row(s) share an ID). Supplied IDs must be unique.",
        )
    return ids.tolist()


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


@dataclass(frozen=True)
class AnnotationColumn:
    """A source column carried into the sequences annotation.

    Attributes:
        kind: ``"str"`` keeps the text; ``"int"`` and ``"float"`` parse it. A coordinate column
            (``chromosome``, ``start``, ``end``) takes its kind from the annotation schema.
        description: One line saying what the values mean; coordinates default to the canonical
            descriptions. Pass a :class:`~regrex.data.storage.annotations.VariableInfo` for attrs.
    """

    kind: Literal["str", "int", "float"] = "str"
    description: str | VariableInfo | None = None


@dataclass(frozen=True)
class TableSpecification:
    """What a supervised table means: its columns, output geometry, target recipe and split strategy.

    The table datamodules build one from their constructor arguments; the standalone export builds
    one from its flat arguments. IDs and annotations are declared here because the prepared result
    carries them; the output location and the duplicate policy are export settings and are not part
    of it. A specification is borrowed read-only by preparation and not retained by the result.

    Attributes:
        sequence_column: Column of DNA strings.
        sequence_length: Exact length required by ``"strict"`` preparation; the centre crop/pad
            length of ``"configured"`` preparation (the model input length).
        target: :class:`ContinuousTargets` or :class:`CategoricalTarget`.
        splitter: Split strategy.
        seed: Seed for a generating splitter.
        split_name: Stored split variable for a generating splitter; a
            :class:`~regrex.data.preparation.splitters.ColumnSplitter` stores its own column name.
        id_column: Column of unique non-blank IDs; ``None`` generates IDs naming the source row
            (:data:`GENERATED_ID_FORMAT`).
        annotations: Further source columns the prepared result carries, by name, each with its
            declared kind and description.
    """

    sequence_column: str
    sequence_length: int
    target: TargetRecipe
    splitter: Splitter
    seed: int = 0
    split_name: str = "split"
    id_column: str | None = None
    annotations: Mapping[str, AnnotationColumn] = dataclasses.field(default_factory=dict)

    @property
    def target_columns(self) -> list[str]:
        """The target column(s) in track order (one column for a categorical target)."""
        return list(self.target.columns) if isinstance(self.target, ContinuousTargets) else [self.target.column]

    @property
    def column_splitter(self) -> ColumnSplitter | None:
        """The splitter when it reads a supplied split column."""
        return self.splitter if isinstance(self.splitter, ColumnSplitter) else None

    @property
    def split_column(self) -> str:
        """The stored split variable: the supplied column's name, or ``split_name`` when generated."""
        return self.column_splitter.split_column if self.column_splitter is not None else self.split_name


@dataclass(frozen=True)
class PreparedAnnotation:
    """A requested column of the retained rows, parsed under its declared kind, with its stored description.

    Attributes:
        values: One value per retained row, ``(N,)``: text as written, or parsed integers/floats.
        info: The description (and role) stored with the variable; ``None`` only for a coordinate
            column whose canonical description the annotation schema supplies.
    """

    values: np.ndarray
    info: str | VariableInfo | None


@dataclass(frozen=True)
class PreparedTable:
    """A table after one preparation policy: the authoritative values a loader serves and an export stores.

    Rows are the retained source rows in source order and every array is aligned to them. The
    result is self-contained: every array is a new object owned by it, IDs are resolved and
    annotation values parsed, and only the source's frame-free identity is kept. Consumers take
    sequences, targets, membership, IDs and annotations from here and never read the source again.
    The specification and its splitter are not retained; the settings below are copies.

    Attributes:
        source: The identity of the table that was read (path, fingerprint, size, delimiter, rows).
        preparation: The policy applied.
        sequence_length: Stored sequence length ``L`` every row was prepared to.
        split_column: The split variable's name: the supplied column, or the generated ``split_name``.
        split_from_column: Whether the split was read from a supplied column (its original-text
            companion name is then reserved).
        split_strategy: The splitter's class name.
        split_label: The splitter's one-line description.
        seed: The seed a generating splitter ran from.
        source_rows: Original 0-based data row of each retained row, ``(N,)``.
        dropped: Rows removed per reason (``blank_sequence_or_target``, ``unassigned_split``).
        ids: Unique row IDs ``(N,)``: the declared column's text as written, or generated from the
            source row.
        seq: Canonical integer DNA ``(N, sequence_length)``; ``N`` fill where padded.
        content_lengths: Biological positions per row, ``min(source length, sequence_length)``;
            the content is centred, so :meth:`padding` and :meth:`content_masks` follow from the
            canonical centre geometry, never from nucleotide values.
        splits: Canonical ``train``/``val``/``test`` per row.
        split_indices: Row positions per split, relative to the retained rows, in the splitter's
            order (a custom strategy's ordering is kept).
        split_source_values: The supplied split column's original text per row when the tolerant
            matching changed any retained value; ``None`` when values are stored as supplied or generated.
        target_kind: ``"continuous"`` or ``"categorical"``.
        track_ids: Ordered track IDs: the target columns, or the resolved class order.
        target: ``float32`` ``(N, 1, C)``.
        class_labels: Class index per row for a categorical target, else ``None``.
        annotations: The declared annotation columns' values and descriptions, by name.
        provenance: ``source``, ``columns``, ``rows``, ``sequence``, ``target``, ``split`` and ``ids``
            records describing what this preparation did (not the table itself).
    """

    source: TableIdentity
    preparation: TablePreparationMode
    sequence_length: int
    split_column: str
    split_from_column: bool
    split_strategy: str
    split_label: str
    seed: int
    source_rows: npt.NDArray[np.int64]
    dropped: Mapping[str, int]
    ids: npt.NDArray[np.object_]
    seq: npt.NDArray[np.int8]
    content_lengths: npt.NDArray[np.int64]
    splits: npt.NDArray[np.object_]
    split_indices: SplitIndices
    split_source_values: npt.NDArray[np.object_] | None
    target_kind: TargetKind
    track_ids: tuple[str, ...]
    target: npt.NDArray[np.float32]
    class_labels: npt.NDArray[np.int64] | None
    annotations: Mapping[str, PreparedAnnotation]
    provenance: Mapping[str, Any]

    @property
    def n_rows(self) -> int:
        return int(len(self.source_rows))

    def padding(self) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """Left and right fill counts per row from the centre pad geometry."""
        offsets = [center_pad_offsets(int(content), self.sequence_length) for content in self.content_lengths]
        pairs = np.asarray(offsets, dtype=np.int32).reshape(self.n_rows, 2)
        return pairs[:, 0], pairs[:, 1]

    def content_masks(self) -> npt.NDArray[np.bool_]:
        """Boolean ``(N, sequence_length)`` content masks, ``True`` at biological positions."""
        masks = [content_mask_for_length(int(content), self.sequence_length) for content in self.content_lengths]
        return np.asarray(masks, dtype=bool).reshape(self.n_rows, self.sequence_length)


# --------------------------------------------------------------------------- #
# Column conversion under each policy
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
    if not len(values):
        return np.empty((0, length), dtype=np.int8)
    return seq_to_indices("".join(values.tolist())).reshape(len(values), length)


def _configured_rows(
    source: TableSource, sequence_column: str, target_columns: Sequence[str], carried_columns: Sequence[str]
) -> tuple[pd.DataFrame, npt.NDArray[np.int64], dict[str, int]]:
    """The table datamodules' cleaning: strip sequence whitespace, trim targets, drop blank rows.

    Works on a new frame holding the sequence, target and ``carried_columns`` (the splitter's, ID and
    annotation columns); the source frame is not touched. Sequences lose *all* whitespace (wrapped or
    copy-pasted newlines are not biological); target cells are trimmed at the edges only, so internal
    spaces in labels survive; carried columns are kept as written. Rows with a blank sequence or any
    blank target are dropped and counted.
    """
    columns = list(dict.fromkeys([sequence_column, *target_columns, *carried_columns]))
    frame = source.frame[columns].copy()
    raw_seq = frame[sequence_column]
    frame[sequence_column] = raw_seq.str.replace(r"\s+", "", regex=True)
    n_internal_ws = int((frame[sequence_column] != raw_seq.str.strip()).sum())
    if n_internal_ws:
        logger.warning("Removed internal whitespace (e.g. newlines) from %d sequence(s)", n_internal_ws)
    for column in target_columns:
        frame[column] = frame[column].str.strip()
    blank = frame[sequence_column].eq("")
    for column in target_columns:
        blank = blank | frame[column].eq("")
    n_blank = int(blank.sum())
    if n_blank:
        logger.info("Dropping %d rows with a blank sequence or target", n_blank)
    keep = ~blank.to_numpy()
    cleaning = {"whitespace_removed_sequences": n_internal_ws, _BLANK_ROWS: n_blank}
    return frame[keep].reset_index(drop=True), np.flatnonzero(keep).astype(np.int64), cleaning


def _configured_sequences(
    values: pd.Series, column: str, length: int, *, label: str, row: RowLabel
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    """Encode cleaned sequences and centre crop/pad them to ``length`` with ``N`` fill, as the loader does.

    Uses the same :func:`~regrex.utils.sequence_utils.center_pad_or_crop` call as
    :class:`~regrex.data.inputs.sequence_data.SequenceData`; ``content_lengths`` is each sequence's length
    capped at ``length``, from which the content mask follows.

    Raises:
        ValueError: A sequence holds a character other than ``ACGTN`` (either case).
    """
    values = values.astype(str)
    malformed = np.flatnonzero(~values.str.fullmatch(_CLEANED_PATTERN).to_numpy(dtype=bool))
    if malformed.size:
        index = int(malformed[0])
        bad = sorted(set(values.iloc[index]) - set(_CLEANED_PATTERN[1:-2]))
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} has character(s) {bad}; sequences may hold only "
            f"ACGTN in either case ({malformed.size} malformed row(s)).",
        )
    lengths = values.str.len().to_numpy(dtype=np.int64)
    seq = np.empty((len(values), length), dtype=np.int8)
    for index, text in enumerate(values.tolist()):
        seq[index] = center_pad_or_crop(seq_to_indices(text), length, N_INDEX)
    return seq, np.minimum(lengths, length)


def _check_exact_split_values(frame: pd.DataFrame, splitter: ColumnSplitter, *, label: str, row: RowLabel) -> None:
    """Strict preparation stores split values as supplied, so they must already be canonical.

    Raises:
        ValueError: The splitter maps other labels, or a row's value is not exactly one of
            :data:`~regrex.data.storage.annotations.SPLIT_NAMES`.
    """
    if tuple(splitter.split_labels) != SPLIT_NAMES:
        _fail(
            ValueError,
            f"{label}: strict preparation stores the split column {splitter.split_column!r} as supplied, so it must "
            f"use the values {list(SPLIT_NAMES)}; the splitter maps {list(splitter.split_labels)}. Rewrite the "
            "column, or use preparation='configured' to store the resolved train/val/test assignment.",
        )
    values = frame[splitter.split_column].astype(str)
    bad = np.flatnonzero(~values.isin(SPLIT_NAMES).to_numpy(dtype=bool))
    if bad.size:
        index = int(bad[0])
        _fail(
            ValueError,
            f"{label}: {row(index)} column {splitter.split_column!r} = {values.iloc[index]!r} is not exactly one of "
            f"{list(SPLIT_NAMES)} ({bad.size} row(s)). Strict preparation stores split values as supplied and "
            "never normalizes or drops them; fix the table, or use preparation='configured', which matches "
            "values ignoring case and whitespace and leaves rows with unknown values out of every split.",
        )


def _check_exact_labels(frame: pd.DataFrame, column: str, *, label: str, row: RowLabel) -> None:
    """Strict preparation keeps labels as supplied, so a label the loader would trim is rejected.

    Raises:
        ValueError: A label has leading or trailing whitespace.
    """
    values = frame[column].astype(str)
    padded = np.flatnonzero((values != values.str.strip()).to_numpy(dtype=bool))
    if padded.size:
        index = int(padded[0])
        _fail(
            ValueError,
            f"{label}: {row(index)} column {column!r} = {values.iloc[index]!r} has surrounding whitespace "
            f"({padded.size} row(s)). Strict preparation keeps labels exactly, which would make it a class of its "
            "own, while loading trims it; trim the table, or use preparation='configured'.",
        )


def _prepared_annotation(
    frame: pd.DataFrame,
    name: str,
    column: AnnotationColumn,
    *,
    preparation: TablePreparationMode,
    length: int,
    label: str,
    row: RowLabel,
) -> PreparedAnnotation:
    """Parse requested column ``name`` of the retained rows under its declared kind and settle its description.

    Coordinates keep their canonical meaning and role; under ``configured`` preparation the
    description says they locate the source sequence before the centre crop/pad, because the
    stored window is not rewritten into genomic coordinates. A supplied
    :class:`~regrex.data.storage.annotations.VariableInfo` is deep-copied (its ``attrs`` included), so the
    caller's object is not shared with the result.

    Raises:
        ValueError: The declared kind contradicts a coordinate's schema kind, a value does not parse,
            or a non-coordinate column has no description.
    """
    kind: VariableKind = SEQUENCES.coordinates.get(name, column.kind)
    if name in SEQUENCES.coordinates and column.kind != "str" and column.kind != kind:
        _fail(ValueError, f"{label}: coordinate column {name!r} is {kind}, not {column.kind}.")
    description = copy.deepcopy(column.description)
    if name in SEQUENCES.coordinates:
        if description is None and preparation == "configured":
            description = (
                f"{COORDINATE_DESCRIPTIONS[name]} Locates the source sequence before the centre crop/pad to "
                f"{length} bp; the stored window is not rewritten into genomic coordinates."
            )
        if isinstance(description, str):
            description = VariableInfo(description, role=ROLE_COORDINATE)
        elif isinstance(description, VariableInfo) and description.role is None:
            description = dataclasses.replace(description, role=ROLE_COORDINATE)
    elif description is None:
        _fail(ValueError, f"{label}: annotation column {name!r} needs a description.")
    if kind == "int":
        values: np.ndarray = integer_column(frame, name, label=label, row=row)
    elif kind == "float":
        values = float_column(frame, name, label=label, row=row)
    else:
        values = frame[name].astype(str).to_numpy(dtype=object)
    return PreparedAnnotation(values, description)


def _remapped(indices: np.ndarray | None, kept: npt.NDArray[np.int64]) -> np.ndarray | None:
    """Positions of ``indices`` (all members of the sorted ``kept``) within ``kept``, in the same order."""
    if indices is None:
        return None
    positions = np.searchsorted(kept, np.asarray(indices, dtype=np.int64))
    assert np.array_equal(kept[positions], np.asarray(indices, dtype=np.int64)), "split index not retained"
    return positions


def _splitter_provenance(splitter: Splitter, seed: int, *, policy: str) -> dict[str, Any]:
    """Strategy type, parameters, policy and seed, as JSON; a live object is never serialized."""
    parameters: dict[str, Any] = dataclasses.asdict(splitter) if dataclasses.is_dataclass(splitter) else {}
    record: dict[str, Any] = {
        "strategy": type(splitter).__name__,
        "parameters": parameters,
        "describe": splitter.describe(),
        "policy": policy,
    }
    if policy == "generated":
        record["seed"] = seed
    return record


def _require_splitter_columns(source: TableSource, splitter: Splitter, *, label: str) -> None:
    """Every column a strategy declares must exist; declared sequence/target columns are not a collision."""
    extra = [str(name) for name in splitter.extra_columns()]
    missing = [name for name in extra if name not in source.frame.columns]
    if missing:
        _fail(
            ValueError,
            f"{label}: splitter {splitter.describe()!r} needs column(s) {missing}, which are not in the table; "
            f"have {list(source.frame.columns)}.",
        )


# --------------------------------------------------------------------------- #
# Shared preparation
# --------------------------------------------------------------------------- #


def prepare_table(
    source: TableSource, specification: TableSpecification, *, preparation: TablePreparationMode
) -> PreparedTable:
    """Prepare a read table under one explicit policy; the table datamodules and the export share it.

    See :data:`PREPARATION_MODES` for what each policy does and in which order. Rows keep their
    source order; the result records which source rows were retained and why others were left
    out. ``source`` must be the unchanged snapshot :func:`~regrex.data.preparation.table_source.read_table`
    returned: a frame modified afterwards is rejected, because the recorded provenance would
    otherwise claim the modified values came from the file. This is the only place the frame is
    read: the retained rows' IDs are resolved and their declared annotation columns parsed here,
    so the result stands on its own. Duplicate sequences are not examined here.

    Raises:
        ValueError: ``preparation`` is unknown; ``sequence_length`` is not positive; the source frame
            was modified after reading; a declared column is missing or serves two roles; the
            splitter needs an absent column; every row is blank; a retained row's sequence, target or
            label is invalid under the policy; a strict split value is not canonical; a fold strategy
            is infeasible; the splitter returned invalid membership; an ID is blank or repeated; or an
            annotation value does not parse or lacks a description.
    """
    label = source.label
    if preparation not in PREPARATION_MODES:
        _fail(ValueError, f"{label}: preparation must be one of {list(PREPARATION_MODES)}; got {preparation!r}.")
    length = specification.sequence_length
    if length < 1:
        _fail(ValueError, f"{label}: sequence_length must be positive; got {length}.")
    source.check_unchanged()
    strict = preparation == "strict"
    target = specification.target
    target_columns = specification.target_columns
    splitter = specification.splitter
    column_splitter = specification.column_splitter
    columns: dict[str, str | None] = {
        "sequence": specification.sequence_column,
        **{f"target[{i}]": name for i, name in enumerate(target_columns)},
        "id": specification.id_column,
        **{f"annotation[{name}]": name for name in specification.annotations},
    }
    declared = sorted(
        {specification.sequence_column, *target_columns, specification.id_column} & {*specification.annotations}
    )
    if declared:
        _fail(ValueError, f"{label}: annotation column(s) {declared} are already the sequence, target or ID column.")
    require_columns(source, columns)
    _require_splitter_columns(source, splitter, label=label)
    if column_splitter is not None:
        columns["split"] = column_splitter.split_column

    # 1. Rows: the strict policy keeps every row; the configured policy cleans and drops blank rows.
    dropped: dict[str, int] = {}
    if strict:
        frame = source.frame
        source_rows = np.arange(len(frame), dtype=np.int64)
        cleaning: dict[str, int] = {}
    else:
        carried = [str(c) for c in splitter.extra_columns()] + [
            name for name in (specification.id_column, *specification.annotations) if name is not None
        ]
        frame, source_rows, cleaning = _configured_rows(source, specification.sequence_column, target_columns, carried)
        if cleaning[_BLANK_ROWS]:
            dropped[_BLANK_ROWS] = cleaning[_BLANK_ROWS]
    if frame.empty:
        _fail(ValueError, f"{label}: every row has a blank sequence or target; nothing to prepare.")

    def row(index: int) -> str:
        return source.row(int(source_rows[index]))

    # 2. Class vocabulary and stratification labels over all remaining rows (before the split).
    class_labels: npt.NDArray[np.int64] | None = None
    if isinstance(target, CategoricalTarget):
        if strict:
            _check_exact_labels(frame, target.column, label=label, row=row)
        class_labels, order = categorical_labels(frame, target.column, target.class_order, label=label, row=row)
        check_stratified_folds(class_labels, len(order), splitter, label=label)
        track_ids = tuple(order)
        target_kind: TargetKind = "categorical"
        target_provenance: dict[str, Any] = {
            "kind": "categorical",
            "column": target.column,
            "class_order": list(order),
            "class_order_policy": "supplied" if target.class_order is not None else "sorted_labels",
        }
    else:
        track_ids = tuple(target_columns)
        target_kind = "continuous"
        target_provenance = {"kind": "continuous", "columns": list(target_columns)}

    # 3. Membership. Strict: exact values, every row assigned. Configured: rows in no split are excluded.
    if strict and column_splitter is not None:
        _check_exact_split_values(frame, column_splitter, label=label, row=row)
    indices = splitter.split(source.frame if strict else frame, stratify_labels=class_labels, seed=specification.seed)
    assignments = split_assignments(
        indices, len(frame), label=f"{label} {splitter.describe()}", allow_unassigned=not strict
    )
    indices = SplitIndices(*(None if a is None else np.array(a, dtype=np.int64) for a in indices))  # owned copies
    kept = np.flatnonzero(assignments != "").astype(np.int64)
    if len(kept) != len(frame):
        dropped[_UNASSIGNED_ROWS] = len(frame) - len(kept)
        logger.info("%s: %d row(s) are in no split and are left out.", label, dropped[_UNASSIGNED_ROWS])
        frame = frame.iloc[kept].reset_index(drop=True)
        source_rows = source_rows[kept]
        assignments = assignments[kept]
        if class_labels is not None:
            class_labels = class_labels[kept]
        indices = SplitIndices(
            _remapped(indices.train, kept), _remapped(indices.val, kept), _remapped(indices.test, kept)
        )

    # 4. Values of the retained rows: sequences (validated, cropped/padded) and continuous targets.
    if strict:
        seq = exact_sequences(frame, specification.sequence_column, length, label=label, row=row)
        content_lengths = np.full(len(frame), length, dtype=np.int64)
        sequence_provenance: dict[str, Any] = {"policy": "as_supplied", "length": length}
    else:
        seq, content_lengths = _configured_sequences(
            frame[specification.sequence_column], specification.sequence_column, length, label=label, row=row
        )
        source_lengths = frame[specification.sequence_column].str.len().to_numpy(dtype=np.int64)
        sequence_provenance = {
            "policy": "configured",
            "length": length,
            "cleaning": cleaning,
            "crop_pad": {
                "method": "center",
                "fill": "N",
                "padded_rows": int((source_lengths < length).sum()),
                "cropped_rows": int((source_lengths > length).sum()),
                "source_length_min": int(source_lengths.min()) if len(source_lengths) else 0,
                "source_length_max": int(source_lengths.max()) if len(source_lengths) else 0,
            },
        }
    if class_labels is not None:
        target_array = one_hot_targets(class_labels, len(track_ids))
    else:
        target_array = continuous_targets(frame, target_columns, label=label, row=row)[:, None, :]

    # 5. Identity and annotations of the retained rows, read from the frame for the last time.
    id_column = specification.id_column
    if id_column is not None:
        ids = np.asarray(supplied_ids(frame[id_column], id_column, label=label, row=row), dtype=object)
        id_provenance: dict[str, Any] = {"policy": "supplied", "column": id_column}
    else:
        ids = np.asarray(generated_ids(source_rows, len(source.frame), source.sha256), dtype=object)
        id_provenance = {"policy": "generated_source_row", "format": GENERATED_ID_FORMAT}
    annotations = {
        name: _prepared_annotation(frame, name, column, preparation=preparation, length=length, label=label, row=row)
        for name, column in specification.annotations.items()
    }

    split_source_values: npt.NDArray[np.object_] | None = None
    if column_splitter is None:
        split_policy = "generated"
    else:
        raw = source.frame[column_splitter.split_column].to_numpy(dtype=object)[source_rows]
        if strict or not (raw != assignments).any():
            split_policy = "supplied"
        else:
            split_policy = "supplied_normalized"
            split_source_values = raw
    provenance: dict[str, Any] = {
        "source": source.provenance(),
        "columns": columns,
        "rows": {"source_rows": len(source.frame), "retained_rows": len(frame), "dropped": dict(dropped)},
        "sequence": sequence_provenance,
        "target": target_provenance,
        "split": {
            "column": specification.split_column,
            **_splitter_provenance(splitter, specification.seed, policy=split_policy),
        },
        "ids": id_provenance,
    }
    return PreparedTable(
        source=source.identity,
        preparation=preparation,
        sequence_length=length,
        split_column=specification.split_column,
        split_from_column=column_splitter is not None,
        split_strategy=type(splitter).__name__,
        split_label=splitter.describe(),
        seed=specification.seed,
        source_rows=source_rows,
        dropped=dropped,
        ids=ids,
        seq=seq,
        content_lengths=content_lengths,
        splits=assignments,
        split_indices=indices,
        split_source_values=split_source_values,
        target_kind=target_kind,
        track_ids=track_ids,
        target=target_array,
        class_labels=class_labels,
        annotations=annotations,
        provenance=provenance,
    )
