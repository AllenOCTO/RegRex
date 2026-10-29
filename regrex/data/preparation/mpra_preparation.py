"""lentiMPRA recipe over the shared table preparation.

The input is the prepared lentiMPRA CSV written by ``scripts/mpra/prepare_lentimpra.py``: one
row per 281 bp construct (CRE + minimal promoter + barcode, assembled once there), the scalar
``mean_value`` activity, the ``train``/``val``/``test`` split and the source cross-validation
``fold``. This module adds only the assay's defaults and policies on top of
:func:`regrex.data.preparation.table_export.prepare_table_store`: the expected construct length, the
fold-to-split mapping (fold 10 test, fold 1 val, others train) that every row's supplied split
must agree with, the duplicate policy (constructs are retained as distinct observations and
cross-split duplicates are reported) and the assay provenance. Constructs, order, splits and
IDs are stored as supplied; see the shared module for the store layout.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import numpy as np

from regrex.data.preparation.splitters import ColumnSplitter
from regrex.data.preparation.table_export import TablePreparation, prepare_table_store
from regrex.data.preparation.table_preparation import AnnotationColumn, ContinuousTargets, TablePreparationMode
from regrex.data.preparation.table_source import TableSource, integer_column, read_table, require_columns
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

LENTIMPRA_CONSTRUCT_LENGTH = 281
"""Length (bp) of a prepared lentiMPRA construct: 230 bp CRE + 36 bp minimal promoter + 15 bp barcode."""

LENTIMPRA_TEST_FOLDS: tuple[int, ...] = (10,)
"""lentiMPRA cross-validation folds assigned to ``test``."""

LENTIMPRA_VAL_FOLDS: tuple[int, ...] = (1,)
"""lentiMPRA cross-validation folds assigned to ``val``; every other fold is ``train``."""

PRODUCED_BY = "regrex.data.preparation.mpra_preparation.prepare_mpra_store"


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


def check_fold_mapping(
    source: TableSource,
    *,
    fold_column: str,
    split_column: str,
    test_folds: Sequence[int],
    val_folds: Sequence[int],
) -> None:
    """Check that every row's supplied split is the one its assay fold maps to.

    Raises:
        ValueError: A fold is declared as both test and val, a fold cell is not an integer, or a
            row's split disagrees with the mapping. Splits are never reassigned.
    """
    overlap = sorted(set(test_folds) & set(val_folds))
    if overlap:
        _fail(ValueError, f"{source.label}: fold(s) {overlap} are declared as both test and val folds.")
    folds = integer_column(source.frame, fold_column, label=source.label, row=source.row)
    splits = source.frame[split_column].astype(str).to_numpy()
    expected = np.where(np.isin(folds, test_folds), "test", np.where(np.isin(folds, val_folds), "val", "train"))
    disagree = np.flatnonzero(expected != splits)
    if disagree.size:
        index = int(disagree[0])
        _fail(
            ValueError,
            f"{source.label}: {source.row(index)} has {fold_column!r} = {folds[index]} but {split_column!r} = "
            f"{splits[index]!r}; the declared mapping (test folds {list(test_folds)}, val folds "
            f"{list(val_folds)}, other folds train) gives {str(expected[index])!r} ({disagree.size} row(s) disagree). "
            "Fix the table or declare the mapping it uses; splits are never reassigned.",
        )


def prepare_mpra_store(
    table_path: str | Path,
    output_path: str | Path,
    *,
    species: str,
    sequence_column: str = "seq",
    target_column: str = "mean_value",
    split_column: str = "split",
    fold_column: str | None = "fold",
    test_folds: Sequence[int] = LENTIMPRA_TEST_FOLDS,
    val_folds: Sequence[int] = LENTIMPRA_VAL_FOLDS,
    id_column: str | None = None,
    construct_length: int = LENTIMPRA_CONSTRUCT_LENGTH,
    preparation: TablePreparationMode = "strict",
) -> TablePreparation:
    """Write a prepared lentiMPRA CSV to a new single-species store for ``regrex.Data(output_path)``.

    One continuous track named ``target_column``; ``target`` is ``float32`` ``(N, 1, 1)`` and any
    finite activity, including a negative one, is valid. Constructs must be exactly
    ``construct_length`` bp: a construct that already holds the promoter and barcode is never
    extended again. The supplied split column is stored as is and, when ``fold_column`` is given,
    checked against the fold mapping; the fold is stored as an integer annotation. Duplicate
    constructs stay distinct observations (policy ``allow``) and cross-split duplicates are
    reported. Everything else follows :func:`~regrex.data.preparation.table_export.prepare_table_store`.

    Args:
        table_path: Comma-separated table with a header row.
        output_path: New local store path; must not exist.
        species: Species group name, for example ``"Homo_sapiens"``.
        sequence_column: Full construct sequences.
        target_column: Scalar activity.
        split_column: ``train``, ``val`` or ``test`` per row.
        fold_column: Source cross-validation fold; ``None`` for a table without folds.
        test_folds: Folds whose rows must be ``test``.
        val_folds: Folds whose rows must be ``val``.
        id_column: Unique construct IDs; ``None`` generates row IDs.
        construct_length: Required length of every construct (bp).
        preparation: ``"strict"`` (the assay default: constructs are stored exactly) or
            ``"configured"`` (the table datamodules' cleaning and centre crop/pad to
            ``construct_length``); see :data:`~regrex.data.preparation.table_preparation.PREPARATION_MODES`.

    Raises:
        FileExistsError: ``output_path`` already exists.
        FileNotFoundError: ``table_path`` does not exist.
        ValueError: Invalid table content; see :func:`check_fold_mapping` and the shared operation.
    """
    source = read_table(table_path)
    annotations: dict[str, AnnotationColumn] = {}
    fold_mapping = None
    if fold_column is not None:
        if fold_column not in source.frame.columns:
            _fail(
                ValueError,
                f"{source.label}: fold column {fold_column!r} not found; have {list(source.frame.columns)}. "
                "Pass fold_column=None (--no-fold) for a table without folds.",
            )
        require_columns(source, {"fold": fold_column, "split": split_column})
        check_fold_mapping(
            source, fold_column=fold_column, split_column=split_column, test_folds=test_folds, val_folds=val_folds
        )
        annotations[fold_column] = AnnotationColumn(
            "int", f"Source cross-validation fold from column {fold_column!r}; not itself a split."
        )
        fold_mapping = {
            "test": [int(f) for f in test_folds],
            "val": [int(f) for f in val_folds],
            "train": "other folds",
        }
    return prepare_table_store(
        source,
        output_path,
        species=species,
        sequence_column=sequence_column,
        sequence_length=construct_length,
        target=ContinuousTargets([target_column]),
        splitter=ColumnSplitter(split_column, strict=True),
        duplicate_sequence_policy="allow",
        preparation=preparation,
        id_column=id_column,
        annotations=annotations,
        description=f"MPRA constructs ({construct_length} bp) from a prepared table, in source row order.",
        produced_by=PRODUCED_BY,
        recipe={
            "assay": "lentiMPRA",
            "construct": {
                "policy": "as_supplied" if preparation == "strict" else "configured",
                "length": construct_length,
            },
            "fold_mapping": fold_mapping,
        },
    )
