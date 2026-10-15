"""Shared preparation of supervised sequence tables under an explicit policy.

:func:`prepare_table` turns a read :class:`~regrex.data.table_source.TableSource` and a
:class:`TableSpecification` into one authoritative :class:`PreparedTable`: the retained rows in
source order, their final encoded sequences and content geometry, converted targets with their
ordered meaning, validated split membership and the record of what the policy did. Two consumers
build on it without preparing anything again: the table datamodules
(:mod:`regrex.data.sequence_table`), whose ``setup()`` serves the prepared arrays, and table export
(:mod:`regrex.data.table_export`), which maps them into the stored schema. This module imports no
persistence or Lightning code.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotations import SPLIT_NAMES
from regrex.data.splitters import ColumnSplitter, SplitIndices, Splitter, check_stratified_folds, split_assignments
from regrex.data.table_source import RowLabel, TableSource, require_columns
from regrex.data.target_conversion import categorical_labels, continuous_targets, one_hot_targets
from regrex.data.target_storage import TargetMetadata
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, seq_to_indices
from regrex.utils.sequence_utils import center_pad_or_crop

__all__ = [
    "PREPARATION_MODES",
    "CategoricalTarget",
    "ContinuousTargets",
    "PreparedTable",
    "TablePreparationMode",
    "TableSpecification",
    "TargetRecipe",
    "exact_sequences",
    "prepare_table",
]

logger = setup_logger(__name__)

_CONSTRUCT_PATTERN = f"[{''.join(NUC_TO_IDX)}]+"
_CLEANED_PATTERN = f"[{''.join(NUC_TO_IDX)}{''.join(NUC_TO_IDX).lower()}]+"
_BLANK_ROWS = "blank_sequence_or_target"
_UNASSIGNED_ROWS = "unassigned_split"


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


TablePreparationMode = Literal["strict", "configured"]

PREPARATION_MODES: tuple[TablePreparationMode, ...] = ("strict", "configured")
"""The two preparation policies.

``"strict"`` stores the table exactly: every sequence must already be uppercase ``ACGTN`` of the
declared length, every row must have valid targets and an exact canonical split value, and nothing
is cleaned, dropped, cropped or padded. ``"configured"`` applies the table datamodules' own
policy: whitespace is removed from sequences, target cells are trimmed, rows with a blank
sequence or target are dropped, sequences are centre cropped/padded to the declared length with
``N`` fill, a tolerant :class:`~regrex.data.splitters.ColumnSplitter` matches split values
ignoring case and surrounding whitespace and leaves rows with unknown values out of every split.
"""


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
class TableSpecification:
    """What a supervised table means: its columns, output geometry, target recipe and split strategy.

    The table datamodules build one from their constructor arguments; :func:`prepare_table_store`
    builds one from its flat arguments. Output location, IDs, annotations and the duplicate policy
    are export settings and are not part of it.

    Attributes:
        sequence_column: Column of DNA strings.
        sequence_length: Exact length required by ``"strict"`` preparation; the centre crop/pad
            length of ``"configured"`` preparation (the model input length).
        target: :class:`ContinuousTargets` or :class:`CategoricalTarget`.
        splitter: Split strategy.
        seed: Seed for a generating splitter.
        split_name: Stored split variable for a generating splitter; a
            :class:`~regrex.data.splitters.ColumnSplitter` stores its own column name.
    """

    sequence_column: str
    sequence_length: int
    target: TargetRecipe
    splitter: Splitter
    seed: int = 0
    split_name: str = "split"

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
class PreparedTable:
    """A table after one preparation policy: the rows a loader serves and an export stores.

    Rows are the retained source rows in source order. Everything is aligned to them: ``frame``
    (the cleaned text columns), ``source_rows`` (their original 0-based data rows), ``seq`` and
    ``content_lengths`` (the final sequences and how many stored positions are biological
    content), ``target``, ``splits`` and ``class_labels``.

    Attributes:
        source: The table that was read.
        specification: The specification it was prepared under.
        preparation: The policy applied.
        frame: Retained rows with every source column, cleaned per policy; a ``RangeIndex``.
        source_rows: Original 0-based data row of each retained row, ``(N,)``.
        dropped: Rows removed per reason (``blank_sequence_or_target``, ``unassigned_split``).
        seq: Canonical integer DNA ``(N, sequence_length)``; ``N`` fill where padded.
        content_lengths: Biological positions per row, ``min(source length, sequence_length)``;
            the content is centred, so the fill is :func:`~regrex.utils.crop_geometry.center_pad_offsets`.
        splits: Canonical ``train``/``val``/``test`` per row.
        split_indices: Row positions per split, relative to ``frame``.
        split_source_values: The supplied split column's original text per row when the tolerant
            matching changed any retained value; ``None`` when values are stored as supplied or generated.
        track_ids: Ordered track IDs (target columns, or the resolved class order).
        target: ``float32`` ``(N, 1, C)``.
        target_metadata: Declared kind (and class order) of ``target``.
        class_labels: Class index per row for a categorical target, else ``None``.
        provenance: ``source``, ``columns``, ``rows``, ``sequence``, ``target`` and ``split`` records.
    """

    source: TableSource
    specification: TableSpecification
    preparation: TablePreparationMode
    frame: pd.DataFrame
    source_rows: npt.NDArray[np.int64]
    dropped: Mapping[str, int]
    seq: npt.NDArray[np.int8]
    content_lengths: npt.NDArray[np.int64]
    splits: npt.NDArray[np.object_]
    split_indices: SplitIndices
    split_source_values: npt.NDArray[np.object_] | None
    track_ids: tuple[str, ...]
    target: npt.NDArray[np.float32]
    target_metadata: TargetMetadata
    class_labels: npt.NDArray[np.int64] | None
    provenance: Mapping[str, Any]

    @property
    def n_rows(self) -> int:
        return int(len(self.frame))

    def row(self, index: int) -> str:
        """Name retained row ``index`` by its source row and file line."""
        return self.source.row(int(self.source_rows[index]))

    def padding(self) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        """Left and right fill counts per row from the centre pad geometry."""
        length = self.specification.sequence_length
        offsets = [center_pad_offsets(int(content), length) for content in self.content_lengths]
        pairs = np.asarray(offsets, dtype=np.int32).reshape(self.n_rows, 2)
        return pairs[:, 0], pairs[:, 1]


def _configured_rows(
    source: TableSource, sequence_column: str, target_columns: Sequence[str]
) -> tuple[pd.DataFrame, npt.NDArray[np.int64], dict[str, int]]:
    """The table datamodules' cleaning: strip sequence whitespace, trim targets, drop blank rows.

    Sequences lose *all* whitespace (wrapped or copy-pasted newlines are not biological); target
    cells are trimmed at the edges only, so internal spaces in labels survive. Rows with a blank
    sequence or any blank target are dropped and counted.
    """
    frame = source.frame.copy()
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
    frame: pd.DataFrame, column: str, length: int, *, label: str, row: RowLabel
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int64]]:
    """Encode cleaned sequences and centre crop/pad them to ``length`` with ``N`` fill, as the loader does.

    Uses the same :func:`~regrex.utils.sequence_utils.center_pad_or_crop` call as
    :class:`~regrex.data.sequence_data.SequenceData`; ``content_lengths`` is each sequence's length
    capped at ``length``, from which the content mask follows.

    Raises:
        ValueError: A sequence holds a character other than ``ACGTN`` (either case).
    """
    values = frame[column].astype(str)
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
            :data:`~regrex.data.annotations.SPLIT_NAMES`.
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


def _remapped(indices: np.ndarray | None, kept: npt.NDArray[np.int64]) -> np.ndarray | None:
    """Positions of ``indices`` (all members of the sorted ``kept``) within ``kept``."""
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


def prepare_table(
    source: TableSource, specification: TableSpecification, *, preparation: TablePreparationMode
) -> PreparedTable:
    """Prepare a read table under one explicit policy; the table datamodules and the export share it.

    See :data:`PREPARATION_MODES` for what each policy does. Rows keep their source order; the
    result records which source rows were retained and why others were dropped. Targets and the
    class order are resolved on the retained rows, a generating splitter runs on those rows with
    ``specification.seed`` (stratified by class for a categorical target), and duplicate sequences
    are not examined here.

    Raises:
        ValueError: ``preparation`` is unknown; ``sequence_length`` is not positive; a declared
            column is missing or serves two roles; every row is blank; a row's sequence, target or
            label is invalid under the policy; a strict split value is not canonical; a fold
            strategy is infeasible; or a row is assigned to two splits.
    """
    label = source.label
    if preparation not in PREPARATION_MODES:
        _fail(ValueError, f"{label}: preparation must be one of {list(PREPARATION_MODES)}; got {preparation!r}.")
    length = specification.sequence_length
    if length < 1:
        _fail(ValueError, f"{label}: sequence_length must be positive; got {length}.")
    strict = preparation == "strict"
    target = specification.target
    target_columns = specification.target_columns
    column_splitter = specification.column_splitter
    columns: dict[str, str | None] = {
        "sequence": specification.sequence_column,
        **{f"target[{i}]": name for i, name in enumerate(target_columns)},
    }
    if column_splitter is not None:
        columns["split"] = column_splitter.split_column
    require_columns(source, columns)

    dropped: dict[str, int] = {}
    if strict:
        frame = source.frame
        source_rows = np.arange(len(frame), dtype=np.int64)
        cleaning: dict[str, int] = {}
    else:
        frame, source_rows, cleaning = _configured_rows(source, specification.sequence_column, target_columns)
        if cleaning[_BLANK_ROWS]:
            dropped[_BLANK_ROWS] = cleaning[_BLANK_ROWS]
    if frame.empty:
        _fail(ValueError, f"{label}: every row has a blank sequence or target; nothing to prepare.")

    def row(index: int) -> str:
        return source.row(int(source_rows[index]))

    class_labels: npt.NDArray[np.int64] | None
    target_metadata: TargetMetadata
    if isinstance(target, ContinuousTargets):
        values = continuous_targets(frame, target_columns, label=label, row=row)
        target_array = values[:, None, :]
        track_ids = tuple(target_columns)
        target_metadata = {"kind": "continuous"}
        class_labels = None
        target_provenance: dict[str, Any] = {"kind": "continuous", "columns": list(target_columns)}
    else:
        if strict:
            _check_exact_labels(frame, target.column, label=label, row=row)
        class_labels, order = categorical_labels(frame, target.column, target.class_order, label=label, row=row)
        check_stratified_folds(class_labels, len(order), specification.splitter, label=label)
        target_array = one_hot_targets(class_labels, len(order))
        track_ids = tuple(order)
        target_metadata = {"kind": "categorical", "class_order": list(order)}
        target_provenance = {
            "kind": "categorical",
            "column": target.column,
            "class_order": list(order),
            "class_order_policy": "supplied" if target.class_order is not None else "sorted_labels",
        }

    if strict:
        seq = exact_sequences(frame, specification.sequence_column, length, label=label, row=row)
        content_lengths = np.full(len(frame), length, dtype=np.int64)
        sequence_provenance: dict[str, Any] = {"policy": "as_supplied", "length": length}
    else:
        seq, content_lengths = _configured_sequences(frame, specification.sequence_column, length, label=label, row=row)
        sequence_provenance = {"policy": "configured", "length": length, "cleaning": cleaning}

    splitter = specification.splitter
    if strict and column_splitter is not None:
        _check_exact_split_values(frame, column_splitter, label=label, row=row)
    indices = splitter.split(frame, stratify_labels=class_labels, seed=specification.seed)
    assignments = split_assignments(
        indices, len(frame), label=f"{label} {splitter.describe()}", allow_unassigned=not strict
    )
    kept = np.flatnonzero(assignments != "").astype(np.int64)
    if len(kept) != len(frame):
        dropped[_UNASSIGNED_ROWS] = len(frame) - len(kept)
        logger.info("%s: %d row(s) are in no split and are left out.", label, dropped[_UNASSIGNED_ROWS])
        frame = frame.iloc[kept].reset_index(drop=True)
        source_rows = source_rows[kept]
        target_array = target_array[kept]
        seq = seq[kept]
        content_lengths = content_lengths[kept]
        assignments = assignments[kept]
        if class_labels is not None:
            class_labels = class_labels[kept]
        indices = SplitIndices(
            _remapped(indices.train, kept), _remapped(indices.val, kept), _remapped(indices.test, kept)
        )

    if not strict:
        # Counted over the rows that are kept, after rows no split claims are left out.
        source_lengths = frame[specification.sequence_column].str.len().to_numpy(dtype=np.int64)
        sequence_provenance["crop_pad"] = {
            "method": "center",
            "fill": "N",
            "padded_rows": int((source_lengths < length).sum()),
            "cropped_rows": int((source_lengths > length).sum()),
            "source_length_min": int(source_lengths.min()) if len(source_lengths) else 0,
            "source_length_max": int(source_lengths.max()) if len(source_lengths) else 0,
        }

    split_source_values: npt.NDArray[np.object_] | None = None
    if column_splitter is None:
        split_policy = "generated"
    else:
        raw = frame[column_splitter.split_column].to_numpy(dtype=object)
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
    }
    return PreparedTable(
        source=source,
        specification=specification,
        preparation=preparation,
        frame=frame,
        source_rows=source_rows,
        dropped=dropped,
        seq=seq,
        content_lengths=content_lengths,
        splits=assignments,
        split_indices=indices,
        split_source_values=split_source_values,
        track_ids=track_ids,
        target=target_array,
        target_metadata=target_metadata,
        class_labels=class_labels,
        provenance=provenance,
    )
