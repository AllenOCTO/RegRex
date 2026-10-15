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
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.annotations import GEOMETRY_VARIABLES, SEQUENCES, SPLIT_NAMES, VariableInfo, VariableKind, split_info
from regrex.data.dataset_store import DuplicateSequencePolicy
from regrex.data.splitters import ColumnSplitter, Splitter, split_assignments
from regrex.data.store_assembly import AnnotationTable, write_species_dataset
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
from regrex.utils.logger import setup_logger

__all__ = [
    "GENERATED_ID_FORMAT",
    "PRODUCED_BY",
    "SOURCE_ROW_VARIABLE",
    "TAB_SUFFIXES",
    "AnnotationColumn",
    "CategoricalTarget",
    "ContinuousTargets",
    "RowLabel",
    "TablePreparation",
    "TableSource",
    "TargetRecipe",
    "categorical_labels",
    "check_stratified_folds",
    "continuous_targets",
    "exact_sequences",
    "float_column",
    "generated_ids",
    "integer_column",
    "one_hot_targets",
    "plain_row",
    "prepare_table_store",
    "read_table",
    "require_columns",
    "supplied_ids",
]

logger = setup_logger(__name__)

SOURCE_ROW_VARIABLE = "source_row"
"""Sequence variable holding each row's 0-based data row in the source table."""

PRODUCED_BY = "regrex.data.table_preparation.prepare_table_store"

_EXAMPLES = 3


def _geometry_description(name: str) -> str:
    """Describe one loader geometry count; every count is 0 for an intact prepared sequence.

    The names come from :data:`~regrex.data.annotations.GEOMETRY_VARIABLES`, so a store written here
    carries whatever padding, stored-window padding and target-invalidity variables the loader
    defines, all zero: no fill, no shift flank, and every target bin covers the sequence.
    """
    return f"Loader geometry count {name!r}: 0, because prepared sequences are stored intact without fill or flank."


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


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
