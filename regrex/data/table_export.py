"""Export a prepared supervised table to a new dataset store.

The standalone export entry point (:func:`prepare_table_store`) and the datamodules'
``to_store()`` both run :func:`export_table`: prepare the table with
:func:`~regrex.data.table_preparation.prepare_table`, map the :class:`PreparedTable` into the
stored schema with :func:`publication_from_prepared_table` (IDs, the split variable, requested
annotations, the source-row mapping, the loader geometry counts and export provenance) and write
it with :func:`~regrex.data.store_assembly.publish_new_store`. Nothing here reinterprets source
text: sequences, targets and membership come from the prepared result, and the writer validates
the storage contract independently of the preparation policy.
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
    COORDINATE_DESCRIPTIONS,
    GEOMETRY_VARIABLES,
    PADDING_VARIABLES,
    ROLE_COORDINATE,
    SEQUENCES,
    SPLIT_NAMES,
    STORED_PADDING_VARIABLES,
    TARGET_INVALIDITY_VARIABLES,
    VariableInfo,
    VariableKind,
    split_info,
)
from regrex.data.dataset_store import DuplicateSequencePolicy
from regrex.data.splitters import Splitter
from regrex.data.store_assembly import AnnotationTable, SpeciesPublication, publish_new_store, require_new_store_path
from regrex.data.table_preparation import (
    PREPARATION_MODES,
    PreparedTable,
    TablePreparationMode,
    TableSpecification,
    TargetRecipe,
    prepare_table,
)
from regrex.data.table_source import RowLabel, TableSource, float_column, integer_column, read_table, require_columns
from regrex.data.target_storage import TargetMetadata
from regrex.utils.logger import setup_logger

__all__ = [
    "GENERATED_ID_FORMAT",
    "PRODUCED_BY",
    "SOURCE_ROW_VARIABLE",
    "AnnotationColumn",
    "TablePreparation",
    "export_table",
    "generated_ids",
    "prepare_table_store",
    "publication_from_prepared_table",
    "supplied_ids",
]

logger = setup_logger(__name__)

SOURCE_ROW_VARIABLE = "source_row"
"""Sequence variable holding each row's 0-based data row in the source table."""

PRODUCED_BY = "regrex.data.table_export.prepare_table_store"

_GENERATED_ID_DIGEST_CHARS = 12
_EXAMPLES = 3


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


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
            descriptions. Pass a :class:`~regrex.data.annotations.VariableInfo` for attrs.
    """

    kind: Literal["str", "int", "float"] = "str"
    description: str | VariableInfo | None = None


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
    prepared: PreparedTable, name: str, column: AnnotationColumn, *, label: str
) -> tuple[np.ndarray, str | VariableInfo | None]:
    """The retained rows' values of annotation column ``name`` under its declared kind, and its description.

    Coordinates keep their canonical meaning; under ``configured`` preparation the description
    says they locate the source sequence before the centre crop/pad, because the stored window
    is not rewritten into genomic coordinates.
    """
    kind: VariableKind = SEQUENCES.coordinates.get(name, column.kind)
    if name in SEQUENCES.coordinates and column.kind != "str" and column.kind != kind:
        _fail(ValueError, f"{label}: coordinate column {name!r} is {kind}, not {column.kind}.")
    values = prepared.column(name)
    description = column.description
    if name in SEQUENCES.coordinates:
        if description is None and prepared.preparation == "configured":
            description = (
                f"{COORDINATE_DESCRIPTIONS[name]} Locates the source sequence before the centre crop/pad to "
                f"{prepared.sequence_length} bp; the stored window is not rewritten into genomic coordinates."
            )
        if isinstance(description, str):
            description = VariableInfo(description, role=ROLE_COORDINATE)
        elif isinstance(description, VariableInfo) and description.role is None:
            description = dataclasses.replace(description, role=ROLE_COORDINATE)
    frame = pd.DataFrame({name: values})
    if kind == "int":
        return integer_column(frame, name, label=label, row=prepared.row), description
    if kind == "float":
        return float_column(frame, name, label=label, row=prepared.row), description
    return frame[name].astype(str).to_numpy(dtype=object), description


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

    Sequences, targets and membership are taken from ``prepared`` as they are. IDs and annotation
    values are read from the borrowed source frame, so the source snapshot is checked again here:
    an edit between preparation and publication is rejected rather than mixed with the prepared
    values under the original file's provenance. The sequences annotation is assembled from
    generated fields (ID, split, source-row mapping, geometry, the split's original text when it
    was normalized) and the requested ``annotations``; generated names must be distinct and no
    requested column may replace one, whether this function is reached through
    :func:`export_table` or called directly.

    Returns:
        The publication and ``(duplicate_rows, cross_split_sequences)`` among the final sequences.

    Raises:
        ValueError: The source frame was modified after reading; the split name is another generated
            field; an ID is blank or repeated; an annotation value does not parse or lacks a
            description; or an annotation name collides with a generated field.
    """
    label = prepared.source.label
    source = prepared.source
    source.check_unchanged()  # IDs and annotations are read from the borrowed source frame below
    specification = prepared.specification
    length = specification.sequence_length
    split_column = specification.split_column
    _check_generated_names(specification, label=label)
    ids = (
        supplied_ids(prepared.column(id_column), id_column, label=label, row=prepared.row)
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
    generated: dict[str, np.ndarray] = {}
    variables: dict[str, str | VariableInfo] = {}

    def add(name: str, values: np.ndarray, info: str | VariableInfo | None) -> None:
        """Add a generated field; a second field of the same name is a programming error, never an overwrite."""
        if name in generated:
            _fail(ValueError, f"{label}: the export would write the field {name!r} twice; names must be distinct.")
        generated[name] = values
        if info is not None:
            variables[name] = info

    add(SEQUENCES.id_name, np.asarray(ids, dtype=object), None)
    add(split_column, prepared.splits, split_info(split_description, strategy=type(specification.splitter).__name__))
    if prepared.split_source_values is not None:
        add(
            _source_values_name(split_column),
            prepared.split_source_values,
            f"Original text of split column {split_column!r} before matching.",
        )
    add(SOURCE_ROW_VARIABLE, prepared.source_rows, "0-based data row of the sequence in the source table.")
    geometry, descriptions = _geometry(prepared)
    for name, values in geometry.items():
        add(name, values, descriptions[name])

    requested: dict[str, np.ndarray] = {}
    for name, column in annotations.items():
        if name in generated:
            _fail(
                ValueError,
                f"{label}: annotation column {name!r} would replace a field the export writes itself "
                f"({sorted(generated)}); rename it in the table.",
            )
        requested[name], info = _annotation_values(prepared, name, column, label=label)
        if info is None and name not in SEQUENCES.coordinates:
            _fail(ValueError, f"{label}: annotation column {name!r} needs a description.")
        if info is not None:
            variables[name] = info
    sequences = pd.DataFrame({**generated, **requested})
    assert list(sequences.columns) == [*generated, *requested], "generated fields must survive assembly"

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
    target_metadata: TargetMetadata = (
        {"kind": "categorical", "class_order": list(prepared.track_ids)}
        if prepared.target_kind == "categorical"
        else {"kind": "continuous"}
    )
    publication = SpeciesPublication(
        species=species,
        seq=prepared.seq,
        targets={"target": prepared.target},
        ids=ids,
        sequences=AnnotationTable(sequences, description, variables=variables, provenance=provenance),
        tracks=AnnotationTable(
            pd.DataFrame({"track_id": list(prepared.track_ids)}),
            f"{prepared.target_kind.capitalize()} target(s) from a table: {list(prepared.track_ids)}.",
            provenance={"source": provenance["source"], "target": prepared.provenance["target"]},
        ),
        target_metadata={"target": target_metadata},
        produced_by=produced_by,
        duplicate_sequence_policy=duplicate_sequence_policy,
    )
    return publication, (duplicate_rows, cross_split)


def _source_values_name(split_column: str) -> str:
    return f"{split_column}_source"


def _generated_names(specification: TableSpecification) -> list[str]:
    """Every field the export writes itself, in writing order (the split companion is reserved whenever supplied)."""
    names = [SEQUENCES.id_name, specification.split_column, SOURCE_ROW_VARIABLE, *GEOMETRY_VARIABLES]
    if specification.column_splitter is not None:
        names.append(_source_values_name(specification.split_column))
    return names


def _check_generated_names(specification: TableSpecification, *, label: str) -> None:
    """The split variable's name (supplied column or ``split_name``) may not be another generated field.

    Raises:
        ValueError: ``split_column`` equals ``id``, ``source_row``, a geometry name or its own companion name.
    """
    split_column = specification.split_column
    reserved = [SEQUENCES.id_name, SOURCE_ROW_VARIABLE, *GEOMETRY_VARIABLES]
    if specification.column_splitter is not None:
        reserved.append(_source_values_name(split_column))
    if split_column in reserved:
        kind = "split column" if specification.column_splitter is not None else "split_name"
        _fail(
            ValueError,
            f"{label}: the {kind} {split_column!r} uses a name the preparation writes itself {reserved}; choose "
            "another name so the resolved split keeps its values and role.",
        )


def _check_export_schema(
    specification: TableSpecification,
    preparation: TablePreparationMode,
    *,
    id_column: str | None,
    annotations: Mapping[str, AnnotationColumn],
    label: str,
) -> None:
    """Reject export settings that would collide in the sequences annotation, before any work is done.

    The export writes the ID column, the split variable (supplied column or ``split_name``), its
    original-text companion for a supplied split column, the source-row mapping and every loader
    geometry count. Those names must be distinct from each other, a requested annotation may not
    take any of them, and the sequence, target and ID columns are not annotations. The assembled
    frame is checked again in :func:`publication_from_prepared_table`.

    Raises:
        ValueError: A collision between separately specified options.
    """
    split_column = specification.split_column
    _check_generated_names(specification, label=label)
    # Reserved under both policies, so the accepted schema does not depend on the policy.
    written = _generated_names(specification)
    clashing = sorted({*annotations} & {*written})
    if clashing:
        _fail(
            ValueError,
            f"{label}: annotation column(s) {clashing} use names the preparation writes itself {written}; rename "
            "them in the table. The split column is stored with its resolved values and role; its original "
            f"text is kept in {_source_values_name(split_column)!r} when any value was normalized.",
        )
    declared = sorted({specification.sequence_column, *specification.target_columns, id_column} & {*annotations})
    if declared:
        _fail(ValueError, f"{label}: annotation column(s) {declared} are already the sequence, target or ID column.")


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
    _check_export_schema(specification, preparation, id_column=id_column, annotations=annotations, label=label)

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
        split_column=specification.split_column,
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
