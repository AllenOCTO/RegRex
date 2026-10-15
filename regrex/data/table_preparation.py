"""Shared preparation and export of supervised sequence tables.

Three consumers share this module:

* the in-memory table datamodules (:mod:`regrex.data.sequence_table` and its regression and
  classification subclasses), whose ``setup()`` prepares the table under the ``configured`` policy
  before building :class:`~regrex.data.sequence_data.SequenceData` containers per split;
* :func:`prepare_table_store`, which prepares a table under an explicit policy and writes it to a
  persistent dataset store that ``regrex.Data(path)`` opens;
* the lentiMPRA recipe in :mod:`regrex.data.mpra_preparation`, which adds assay defaults and the
  fold policy on top of :func:`prepare_table_store`.

Reading and column conversion live in :mod:`regrex.data.table_source` and are re-exported here.
Stored validation and publication stay with :mod:`regrex.data.store_assembly`,
:mod:`regrex.data.dataset_store`, :mod:`regrex.data.annotation_access` and
:mod:`regrex.data.target_storage`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotations import (
    GEOMETRY_VARIABLES,
    PADDING_VARIABLES,
    SEQUENCES,
    SPLIT_NAMES,
    STORED_PADDING_VARIABLES,
    TARGET_INVALIDITY_VARIABLES,
    VariableInfo,
    VariableKind,
    split_info,
)
from regrex.data.dataset_store import DuplicateSequencePolicy
from regrex.data.splitters import ColumnSplitter, SplitIndices, Splitter, split_assignments
from regrex.data.store_assembly import AnnotationTable, SpeciesPublication, publish_new_store, require_new_store_path
from regrex.data.table_source import (
    GENERATED_ID_FORMAT,
    TAB_SUFFIXES,
    RowLabel,
    TableSource,
    categorical_labels,
    check_stratified_folds,
    continuous_targets,
    exact_sequences,
    float_column,
    generated_ids,
    integer_column,
    one_hot_targets,
    plain_row,
    read_table,
    require_columns,
    supplied_ids,
)
from regrex.data.target_storage import TargetMetadata
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX, seq_to_indices
from regrex.utils.sequence_utils import center_pad_or_crop

__all__ = [
    "GENERATED_ID_FORMAT",
    "PREPARATION_MODES",
    "PRODUCED_BY",
    "SOURCE_ROW_VARIABLE",
    "TAB_SUFFIXES",
    "AnnotationColumn",
    "CategoricalTarget",
    "ContinuousTargets",
    "PreparedTable",
    "RowLabel",
    "TablePreparation",
    "TablePreparationMode",
    "TableSource",
    "TableSpecification",
    "TargetRecipe",
    "categorical_labels",
    "check_stratified_folds",
    "continuous_targets",
    "exact_sequences",
    "float_column",
    "generated_ids",
    "integer_column",
    "one_hot_targets",
    "export_table",
    "plain_row",
    "prepare_table",
    "prepare_table_store",
    "publication_from_prepared_table",
    "read_table",
    "require_columns",
    "supplied_ids",
]

logger = setup_logger(__name__)

SOURCE_ROW_VARIABLE = "source_row"
"""Sequence variable holding each row's 0-based data row in the source table."""

PRODUCED_BY = "regrex.data.table_preparation.prepare_table_store"

_EXAMPLES = 3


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


@dataclass(frozen=True)
class TablePreparation:
    """Summary of an exported table store.

    Attributes:
        store_path: The written store; open it with ``regrex.Data(store_path)``.
        species: Species group holding the sequences.
        preparation: The policy applied.
        sequence_length: Stored sequence length ``L``.
        n_source_rows: Data rows in the source table.
        n_rows: Stored sequences ``N``.
        dropped_rows: Source rows left out per reason (``configured`` only).
        padded_rows: Stored rows shorter than ``L`` in the source, centre padded.
        cropped_rows: Stored rows longer than ``L`` in the source, centre cropped.
        split_column: The stored sequences variable with role ``split``.
        split_counts: Rows per split value, in ``train``/``val``/``test`` order.
        track_ids: Ordered track IDs (target columns, or the class order).
        source_sha256: SHA-256 of the source table's bytes.
        duplicate_sequence_rows: Rows whose stored sequence occurs more than once.
        cross_split_sequences: Distinct stored sequences that occur in more than one split.
    """

    store_path: Path
    species: str
    preparation: TablePreparationMode
    sequence_length: int
    n_source_rows: int
    n_rows: int
    dropped_rows: Mapping[str, int]
    padded_rows: int
    cropped_rows: int
    split_column: str
    split_counts: Mapping[str, int]
    track_ids: tuple[str, ...]
    source_sha256: str
    duplicate_sequence_rows: int
    cross_split_sequences: int


_NO_ANNOTATIONS: Mapping[str, AnnotationColumn] = {}
_CLEANED_PATTERN = f"[{''.join(NUC_TO_IDX)}{''.join(NUC_TO_IDX).lower()}]+"
_BLANK_ROWS = "blank_sequence_or_target"
_UNASSIGNED_ROWS = "unassigned_split"


# --------------------------------------------------------------------------- #
# Shared preparation
# --------------------------------------------------------------------------- #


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
                "source_length_min": int(source_lengths.min()),
                "source_length_max": int(source_lengths.max()),
            },
        }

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


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


def _duplicates(
    seq: npt.NDArray[np.int8], splits: npt.NDArray[np.object_], ids: Sequence[str], *, label: str
) -> tuple[int, int]:
    """Count duplicate rows among the final stored sequences and sequences shared between splits; warn about the latter."""
    sequences = pd.Series([row.tobytes() for row in seq])
    repeated = sequences.duplicated(keep=False).to_numpy()
    frame = pd.DataFrame({"seq": sequences.to_numpy(), "split": splits, "id": list(ids)})[repeated]
    split_sets = frame.groupby("seq", sort=False)["split"].nunique()
    shared = split_sets[split_sets > 1]
    if len(shared):
        examples = [
            frame.loc[frame["seq"] == value, ["id", "split"]].to_dict("records") for value in shared.index[:_EXAMPLES]
        ]
        logger.warning(
            "%s: %d distinct stored sequence(s) occur in more than one split; splits are kept as resolved. "
            "Examples: %s",
            label,
            len(shared),
            examples,
        )
    return int(repeated.sum()), len(shared)


def _annotation_values(
    frame: pd.DataFrame, name: str, column: AnnotationColumn, *, label: str, row: RowLabel
) -> tuple[np.ndarray, str | VariableInfo | None]:
    kind: VariableKind = SEQUENCES.coordinates.get(name, column.kind)
    if name in SEQUENCES.coordinates and column.kind != "str" and column.kind != kind:
        _fail(ValueError, f"{label}: coordinate column {name!r} is {kind}, not {column.kind}.")
    if kind == "int":
        return integer_column(frame, name, label=label, row=row), column.description
    if kind == "float":
        return float_column(frame, name, label=label, row=row), column.description
    return frame[name].astype(str).to_numpy(dtype=object), column.description


def _geometry(prepared: PreparedTable) -> tuple[dict[str, npt.NDArray[np.int32]], dict[str, str]]:
    """Values and descriptions of every loader geometry variable for the prepared rows.

    Padding counts come from the centre pad geometry of each row's content; the stored-window
    pair equals the model-input pair because no shift flank is stored; target-invalidity counts
    are 0 because the scalar target is one bin over the whole row. Under ``"strict"`` every count
    is 0: prepared sequences are stored intact. Every name in
    :data:`~regrex.data.annotations.GEOMETRY_VARIABLES` must belong to one of those groups.
    """
    left, right = prepared.padding()
    length = prepared.specification.sequence_length
    intact = prepared.preparation == "strict"
    values: dict[str, npt.NDArray[np.int32]] = {}
    descriptions: dict[str, str] = {}
    for name in GEOMETRY_VARIABLES:
        side = "left" if "left" in name else "right"
        if name in PADDING_VARIABLES:
            values[name] = left if side == "left" else right
            descriptions[name] = (
                f"Fill positions at the {side} end of the {length} bp model-input window, from the centre pad; "
                "0 when the content reaches that end."
            )
        elif name in STORED_PADDING_VARIABLES:
            values[name] = left if side == "left" else right
            descriptions[name] = (
                f"Fill positions at the {side} end of the stored row; equal to {side}_pad because no shift flank "
                "is stored."
            )
        elif name in TARGET_INVALIDITY_VARIABLES:
            values[name] = np.zeros(prepared.n_rows, dtype=np.int32)
            descriptions[name] = (
                f"Target bins outside the sequence content at the {side}; 0 because the scalar target is one bin "
                "over the whole row."
            )
        else:
            _fail(RuntimeError, f"table preparation does not know the loader geometry variable {name!r}.")
        if intact:
            descriptions[name] += " Always 0 here: strict preparation stores sequences intact without fill."
    return values, descriptions


def publication_from_prepared_table(
    prepared: PreparedTable,
    *,
    species: str,
    duplicate_sequence_policy: DuplicateSequencePolicy,
    id_column: str | None,
    annotations: Mapping[str, AnnotationColumn],
    description: str | None,
    produced_by: str,
    recipe: Mapping[str, Any] | None,
) -> tuple[SpeciesPublication, tuple[int, int]]:
    """Map a prepared table into the stored schema: arrays, annotations, geometry and provenance.

    Returns:
        The publication and ``(duplicate_rows, cross_split_sequences)`` among the final sequences.

    Raises:
        ValueError: An ID is blank or repeated, an annotation value does not parse, or an
            annotation lacks a description.
    """
    label = prepared.source.label
    source = prepared.source
    frame = prepared.frame
    specification = prepared.specification
    length = specification.sequence_length
    split_column = specification.split_column
    ids = (
        supplied_ids(frame, id_column, label=label, row=prepared.row)
        if id_column is not None
        else generated_ids(prepared.source_rows, len(source.frame), source.sha256)
    )
    split_policy = prepared.provenance["split"]["policy"]
    if split_policy == "supplied":
        split_description = f"Split assignment supplied in column {split_column!r} of the source table."
    elif split_policy == "supplied_normalized":
        split_description = (
            f"Split assignment resolved from column {split_column!r} of the source table, matched ignoring case "
            f"and surrounding whitespace; the original text is in {_source_values_name(split_column)!r}."
        )
    else:
        split_description = (
            f"Split generated by {specification.splitter.describe()} with seed {specification.seed}, "
            "in source row order."
        )
    sequences = pd.DataFrame({SEQUENCES.id_name: ids, split_column: prepared.splits})
    variables: dict[str, str | VariableInfo] = {
        split_column: split_info(split_description, strategy=type(specification.splitter).__name__)
    }
    if prepared.split_source_values is not None:
        name = _source_values_name(split_column)
        sequences[name] = prepared.split_source_values
        variables[name] = f"Original text of split column {split_column!r} before matching."
    for name, column in annotations.items():
        sequences[name], info = _annotation_values(frame, name, column, label=label, row=prepared.row)
        if info is None and name not in SEQUENCES.coordinates:
            _fail(ValueError, f"{label}: annotation column {name!r} needs a description.")
        if info is not None:
            variables[name] = info
    sequences[SOURCE_ROW_VARIABLE] = prepared.source_rows
    variables[SOURCE_ROW_VARIABLE] = "0-based data row of the sequence in the source table."
    geometry, descriptions = _geometry(prepared)
    for name, values in geometry.items():
        sequences[name] = values
        variables[name] = descriptions[name]

    duplicate_rows, cross_split = _duplicates(prepared.seq, prepared.splits, ids, label=label)
    columns = {
        **prepared.provenance["columns"],
        "id": id_column,
        **{f"annotation[{name}]": name for name in annotations},
    }
    provenance: dict[str, Any] = {
        **prepared.provenance,
        "columns": columns,
        "ids": {"policy": "supplied", "column": id_column}
        if id_column is not None
        else {"policy": "generated_source_row", "format": GENERATED_ID_FORMAT},
        "duplicates": {
            "policy": duplicate_sequence_policy,
            "duplicate_rows": duplicate_rows,
            "cross_split_sequences": cross_split,
        },
    }
    if recipe is not None:
        provenance["recipe"] = dict(recipe)
    if description is None:
        description = (
            f"Prepared sequences ({length} bp) from a table, in source row order."
            if prepared.preparation == "strict"
            else f"Sequences centre cropped/padded to {length} bp from a cleaned table, in source row order."
        )
    kind = prepared.target_metadata["kind"]
    publication = SpeciesPublication(
        species=species,
        seq=prepared.seq,
        targets={"target": prepared.target},
        ids=ids,
        sequences=AnnotationTable(sequences, description, variables=variables, provenance=provenance),
        tracks=AnnotationTable(
            pd.DataFrame({"track_id": list(prepared.track_ids)}),
            f"{kind.capitalize()} target(s) from a table: {list(prepared.track_ids)}.",
            provenance={"source": provenance["source"], "target": prepared.provenance["target"]},
        ),
        target_metadata={"target": prepared.target_metadata},
        produced_by=produced_by,
        duplicate_sequence_policy=duplicate_sequence_policy,
    )
    return publication, (duplicate_rows, cross_split)


def _source_values_name(split_column: str) -> str:
    return f"{split_column}_source"


def export_table(
    source: str | Path | TableSource,
    output_path: str | Path,
    *,
    species: str,
    specification: TableSpecification,
    preparation: TablePreparationMode,
    duplicate_sequence_policy: DuplicateSequencePolicy,
    id_column: str | None = None,
    annotations: Mapping[str, AnnotationColumn] = _NO_ANNOTATIONS,
    delimiter: str | None = None,
    description: str | None = None,
    produced_by: str = PRODUCED_BY,
    recipe: Mapping[str, Any] | None = None,
) -> TablePreparation:
    """Prepare a table under ``preparation`` and publish it as a new single-species store.

    The one operation behind :func:`prepare_table_store` and
    :meth:`~regrex.data.sequence_table.SequenceTableDataModule.to_store`. It reads the declared
    source now (a source changed between calls gives a different store), prepares it with
    :func:`prepare_table`, maps the result into the stored schema with
    :func:`publication_from_prepared_table` and writes it with
    :func:`~regrex.data.store_assembly.publish_new_store`.

    Raises:
        FileExistsError: ``output_path`` exists.
        FileNotFoundError: The table does not exist.
        ValueError: See :func:`prepare_table_store`.
    """
    output = require_new_store_path(output_path)
    if not isinstance(source, TableSource):
        source = read_table(source, delimiter=delimiter)
    label = source.label
    if not isinstance(species, str) or not species.strip():
        _fail(ValueError, f"{label}: species must be a non-empty name; got {species!r}.")
    if duplicate_sequence_policy not in ("auto", "allow", "reject"):
        _fail(
            ValueError,
            f"{label}: duplicate_sequence_policy must be auto, allow or reject; got {duplicate_sequence_policy!r}.",
        )
    if preparation not in PREPARATION_MODES:
        _fail(ValueError, f"{label}: preparation must be one of {list(PREPARATION_MODES)}; got {preparation!r}.")
    columns: dict[str, str | None] = {"id": id_column}
    for name in annotations:
        columns[f"annotation[{name}]"] = name
    require_columns(source, columns)
    split_column = specification.split_column
    supplied_split = specification.column_splitter is not None
    stored_names = [split_column, SOURCE_ROW_VARIABLE, *GEOMETRY_VARIABLES, SEQUENCES.id_name]
    if supplied_split and preparation == "configured":
        stored_names.append(_source_values_name(split_column))
    clashing = sorted({*annotations} & {*stored_names} - ({split_column} if supplied_split else set()))
    if clashing:
        _fail(
            ValueError,
            f"{label}: annotation column(s) {clashing} use names the preparation writes itself "
            f"{stored_names}; rename them in the table.",
        )
    declared = {specification.sequence_column, *specification.target_columns, id_column} & {*annotations}
    if declared:
        _fail(
            ValueError,
            f"{label}: annotation column(s) {sorted(declared - {None})} are already the sequence, target or ID column.",
        )

    prepared = prepare_table(source, specification, preparation=preparation)
    if prepared.n_rows == 0:
        _fail(ValueError, f"{label}: no rows are left to export after preparation; dropped {dict(prepared.dropped)}.")
    publication, (duplicate_rows, cross_split) = publication_from_prepared_table(
        prepared,
        species=species,
        duplicate_sequence_policy=duplicate_sequence_policy,
        id_column=id_column,
        annotations=annotations,
        description=description,
        produced_by=produced_by,
        recipe=recipe,
    )
    publish_new_store(output, publication, label=label)

    split_counts = {name: int((prepared.splits == name).sum()) for name in SPLIT_NAMES}
    crop_pad = prepared.provenance["sequence"].get("crop_pad", {})
    logger.info(
        "%s: wrote %s (%s preparation; %d of %d source rows, %d bp, %d track(s), splits %s).",
        label,
        output,
        preparation,
        prepared.n_rows,
        len(source.frame),
        specification.sequence_length,
        len(prepared.track_ids),
        split_counts,
    )
    return TablePreparation(
        store_path=output,
        species=species,
        preparation=preparation,
        sequence_length=specification.sequence_length,
        n_source_rows=len(source.frame),
        n_rows=prepared.n_rows,
        dropped_rows=dict(prepared.dropped),
        padded_rows=int(crop_pad.get("padded_rows", 0)),
        cropped_rows=int(crop_pad.get("cropped_rows", 0)),
        split_column=split_column,
        split_counts=split_counts,
        track_ids=prepared.track_ids,
        source_sha256=source.sha256,
        duplicate_sequence_rows=duplicate_rows,
        cross_split_sequences=cross_split,
    )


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
    preparation: TablePreparationMode = "strict",
    split_name: str = "split",
    id_column: str | None = None,
    annotations: Mapping[str, AnnotationColumn] = _NO_ANNOTATIONS,
    delimiter: str | None = None,
    description: str | None = None,
    produced_by: str = PRODUCED_BY,
    recipe: Mapping[str, Any] | None = None,
) -> TablePreparation:
    """Prepare a supervised sequence table under an explicit policy and write it to a new store.

    ``preparation="strict"`` (the default) stores the table exactly: rows keep their order, every
    sequence must be uppercase ``ACGTN`` of exactly ``sequence_length`` bp, every row needs valid
    targets, and a supplied split column must hold exact ``train``/``val``/``test`` values (a
    tolerant :class:`~regrex.data.splitters.ColumnSplitter` is accepted when the values are
    already canonical; it is never replaced). Anything that would need cleaning, dropping,
    cropping or padding fails.

    ``preparation="configured"`` stores what the table datamodules serve for the same arguments:
    whitespace is removed from sequences, target cells are trimmed, rows with a blank sequence or
    target are dropped, sequences are centre cropped/padded to ``sequence_length`` with ``N``
    fill, and a tolerant ``ColumnSplitter`` matches split values ignoring case and whitespace and
    leaves rows with unknown values out of the store. Dropped rows are counted per reason; the
    stored geometry marks the fill, so the loader's ``content_mask`` is ``True`` only at
    biological positions (an appended promoter is content; a padded ``N`` is not).

    In both policies rows keep their source order and are identified by ``id_column`` or by
    generated IDs naming the original source row (:data:`GENERATED_ID_FORMAT`). The store holds
    ``seq`` as canonical integer DNA ``(N, sequence_length)``, ``target`` as ``float32``
    ``(N, 1, C)`` with its kind declared, and ``id`` ``(N,)``. The tracks annotation lists the
    target columns or the class order. The sequences annotation holds the split variable (role
    ``split``), :data:`SOURCE_ROW_VARIABLE`, the requested ``annotations`` and the loader geometry
    counts. Its provenance records the source fingerprint, the declared columns, the row, sequence,
    target, split, ID and duplicate policies and the counts each produced. It documents what this
    operation did to the table; it does not preserve the table itself or replay edits made before it.

    A generating splitter runs on the retained rows from ``seed`` (stratified by class for a
    categorical target) and is stored under ``split_name``. Duplicate handling applies to the
    final stored sequences, cropping included. The store is written into a hidden sibling
    directory and renamed to ``output_path`` only after every write succeeds.

    Args:
        source: The table path, or a :class:`TableSource` already read with :func:`read_table`.
        output_path: New local store path; must not exist.
        species: Species group name.
        sequence_column: Column of sequences.
        sequence_length: Required exact length (``strict``) or crop/pad length (``configured``), bp.
        target: :class:`ContinuousTargets` or :class:`CategoricalTarget`.
        splitter: Split strategy.
        duplicate_sequence_policy: Stored duplicate handling: ``"reject"``, ``"allow"`` (duplicates stay
            distinct observations; cross-split duplicates are reported) or ``"auto"`` (allowed only at
            distinct complete coordinates).
        seed: Seed for a generating splitter.
        preparation: ``"strict"`` or ``"configured"``; see :data:`PREPARATION_MODES`.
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
        ValueError: ``preparation`` is unknown; a declared column is missing, clashes with a stored
            name or serves two roles; a row has a malformed sequence, invalid target, unknown label
            or invalid ID; under ``strict`` a sequence has another length or case, a label has
            surrounding whitespace or a split value is not canonical; a fold strategy is
            infeasible; a row is assigned twice; or no row is left to export.
    """
    specification = TableSpecification(
        sequence_column=sequence_column,
        sequence_length=sequence_length,
        target=target,
        splitter=splitter,
        seed=seed,
        split_name=split_name,
    )
    return export_table(
        source,
        output_path,
        species=species,
        specification=specification,
        preparation=preparation,
        duplicate_sequence_policy=duplicate_sequence_policy,
        id_column=id_column,
        annotations=annotations,
        delimiter=delimiter,
        description=description,
        produced_by=produced_by,
        recipe=recipe,
    )
