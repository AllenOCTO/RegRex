"""Prepare a table of MPRA constructs and scalar activities as a persistent dataset store.

The input is a prepared lentiMPRA-style CSV (see ``scripts/mpra/prepare_lentimpra.py``): one row
per construct, with the full construct sequence, one scalar activity column, a ``train``/``val``/
``test`` split column and, optionally, the source cross-validation fold and a construct ID. The
output is a single-species Zarr store that ``regrex.Data(path)`` opens, with the split chosen by
``Data(path).split(<split column>)``.

Rows, IDs, construct strings, split assignments and the target column keep their source identity:

* Constructs are stored as supplied. Nothing is appended, cropped or padded; every construct must
  already have the declared length.
* Splits are read from the split column, never generated. A supplied fold column must agree with
  the declared fold-to-split mapping.
* IDs come from a declared ID column or, without one, from the source fingerprint and row
  position (``<first 12 hex digits of the table's SHA-256>-<0-based row>``). Generated IDs are
  recorded as such in provenance, not as assay IDs.
* Duplicate sequences stay distinct observations; sequences shared between splits are reported.

The store is written through the core writers (:func:`~regrex.data.dataset_store.write_species_arrays`,
:func:`~regrex.data.annotation_access.publish_frame`,
:func:`~regrex.data.target_storage.publish_target_metadata`) into a temporary sibling directory,
which is renamed to the output path only after every write succeeds.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from uuid import uuid4

import numpy as np
import pandas as pd

from regrex.data.annotation_access import publish_frame
from regrex.data.annotations import (
    GEOMETRY_VARIABLES,
    PADDING_VARIABLES,
    SEQUENCES,
    SPLIT_NAMES,
    TARGET_INVALIDITY_VARIABLES,
    VariableInfo,
    split_info,
)
from regrex.data.dataset_store import write_species_arrays
from regrex.data.target_storage import publish_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUC_TO_IDX, seq_to_indices

logger = setup_logger(__name__)

LENTIMPRA_CONSTRUCT_LENGTH = 281
"""Length (bp) of a prepared lentiMPRA construct: 230 bp CRE + 36 bp minimal promoter + 15 bp barcode."""

LENTIMPRA_TEST_FOLDS: tuple[int, ...] = (10,)
"""lentiMPRA cross-validation folds assigned to ``test``."""

LENTIMPRA_VAL_FOLDS: tuple[int, ...] = (1,)
"""lentiMPRA cross-validation folds assigned to ``val``; every other fold is ``train``."""

SOURCE_ROW_VARIABLE = "source_row"
"""Sequence variable holding each construct's 0-based data row in the source table."""

PRODUCED_BY = "regrex.data.mpra_preparation.prepare_mpra_store"

_GENERATED_ID_DIGEST_CHARS = 12
_CONSTRUCT_PATTERN = f"[{''.join(NUC_TO_IDX)}]+"
_FOLD_PATTERN = r"[+-]?\d+"
_EXAMPLES = 3

_GEOMETRY_DESCRIPTIONS = {
    "left_pad": "Fill bases added on the left of the construct (bp); constructs are stored unpadded.",
    "right_pad": "Fill bases added on the right of the construct (bp); constructs are stored unpadded.",
    "tgt_n_left_invalid": "Target bins invalid on the left edge; the scalar activity covers the whole construct.",
    "tgt_n_right_invalid": "Target bins invalid on the right edge; the scalar activity covers the whole construct.",
}


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


@dataclass(frozen=True)
class MpraPreparation:
    """Summary of a prepared MPRA store.

    Attributes:
        store_path: The written store; open it with ``regrex.Data(store_path)``.
        species: Species group holding the constructs.
        n_rows: Number of constructs ``N``.
        split_counts: Constructs per split, in ``train``/``val``/``test`` order.
        source_sha256: SHA-256 of the source table's bytes.
        duplicate_sequence_rows: Rows whose construct sequence occurs more than once.
        cross_split_sequences: Distinct construct sequences that occur in more than one split.
    """

    store_path: Path
    species: str
    n_rows: int
    split_counts: Mapping[str, int]
    source_sha256: str
    duplicate_sequence_rows: int
    cross_split_sequences: int


def _row(index: int) -> str:
    """Name a 0-based data row with its 1-based file line (the header is line 1)."""
    return f"row {index} (line {index + 2})"


def _reject_nul(text: str, header: Sequence[str], *, label: str) -> NoReturn:
    """Name the first field holding a NUL byte; the pandas parser would silently truncate it there."""
    reader = csv.reader(io.StringIO(text))
    count, first = 0, None
    data_row = -1  # pandas skips blank lines, so only non-empty records count as data rows
    for record in reader:
        if record and reader.line_num > 1:
            data_row += 1
        for position, field in enumerate(record):
            if "\x00" in field:
                count += 1
                if first is None:
                    column = header[position] if position < len(header) else f"#{position}"
                    where = "the header" if data_row < 0 else f"row {data_row} (line {reader.line_num})"
                    first = f"{where} column {column!r}"
    _fail(
        ValueError,
        f"{label}: {first} contains a NUL byte ({count} field(s)). NUL is not valid in a construct, activity, "
        "split, fold or ID, and fields are never truncated; fix the table.",
    )


def _check_columns(
    table: pd.DataFrame,
    columns: Mapping[str, str | None],
    *,
    label: str,
) -> None:
    declared = {role: name for role, name in columns.items() if name is not None}
    names = list(declared.values())
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        _fail(ValueError, f"{label}: column(s) {repeated} are declared for more than one role {declared}.")
    reserved = {SEQUENCES.id_name, SOURCE_ROW_VARIABLE, *GEOMETRY_VARIABLES}
    stored = [declared[role] for role in ("split", "fold") if role in declared]
    clashing = [name for name in stored if name in reserved]
    if clashing:
        _fail(
            ValueError,
            f"{label}: split/fold column(s) {clashing} would be stored under names the preparation writes "
            f"itself {sorted(reserved)}; rename them in the table.",
        )
    missing = {role: name for role, name in declared.items() if name not in table.columns}
    if missing:
        hint = " Pass fold_column=None (--no-fold) for a table without folds." if "fold" in missing else ""
        _fail(
            ValueError,
            f"{label}: missing declared column(s) {missing}; the table has {list(table.columns)}.{hint}",
        )


def _constructs(values: pd.Series, *, column: str, construct_length: int, label: str) -> np.ndarray:
    """Validate construct strings and encode them as canonical integer DNA ``(N, L)``."""
    malformed = np.flatnonzero(~values.str.fullmatch(_CONSTRUCT_PATTERN).to_numpy(dtype=bool))
    if malformed.size:
        index = int(malformed[0])
        value = values.iloc[index]
        invalid = sorted(set(value) - set(NUC_TO_IDX))
        detail = "is empty" if not value else f"has character(s) {invalid}"
        _fail(
            ValueError,
            f"{label}: {_row(index)} column {column!r} {detail}; constructs must be uppercase "
            f"{''.join(NUC_TO_IDX)} ({malformed.size} malformed row(s)). Sequences are not case-folded or cleaned.",
        )
    lengths = values.str.len().to_numpy()
    wrong = np.flatnonzero(lengths != construct_length)
    if wrong.size:
        index = int(wrong[0])
        _fail(
            ValueError,
            f"{label}: {_row(index)} column {column!r} is {int(lengths[index])} bp, not the declared construct "
            f"length {construct_length} ({wrong.size} row(s) differ). Constructs are stored as supplied: nothing "
            "is appended, cropped or padded.",
        )
    encoded = seq_to_indices("".join(values.tolist())).reshape(len(values), construct_length)
    return encoded


def _activities(values: pd.Series, *, column: str, label: str) -> np.ndarray:
    """Parse the scalar activity column to finite ``float32``; negative values are valid."""
    parsed = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(over="ignore"):
        stored = parsed.astype(np.float32)
    bad = np.flatnonzero(~np.isfinite(stored))
    if bad.size:
        index = int(bad[0])
        _fail(
            ValueError,
            f"{label}: {_row(index)} column {column!r} = {values.iloc[index]!r} is not a finite float32 "
            f"activity ({bad.size} row(s)). Missing or non-finite targets are not imputed or dropped.",
        )
    return stored


def _splits(values: pd.Series, *, column: str, label: str) -> pd.Series:
    bad = np.flatnonzero(~values.isin(SPLIT_NAMES).to_numpy())
    if bad.size:
        index = int(bad[0])
        _fail(
            ValueError,
            f"{label}: {_row(index)} column {column!r} = {values.iloc[index]!r} is not one of "
            f"{list(SPLIT_NAMES)} ({bad.size} row(s)). Split names are not normalized or regenerated.",
        )
    return values


def _folds(
    values: pd.Series,
    splits: pd.Series,
    *,
    column: str,
    split_column: str,
    test_folds: Sequence[int],
    val_folds: Sequence[int],
    label: str,
) -> np.ndarray:
    """Parse integer folds and check each row's split against the declared fold mapping."""
    overlap = sorted(set(test_folds) & set(val_folds))
    if overlap:
        _fail(ValueError, f"{label}: fold(s) {overlap} are declared as both test and val folds.")
    malformed = np.flatnonzero(~values.str.fullmatch(_FOLD_PATTERN).to_numpy(dtype=bool))
    if malformed.size:
        index = int(malformed[0])
        _fail(
            ValueError,
            f"{label}: {_row(index)} column {column!r} = {values.iloc[index]!r} is not an integer fold "
            f"({malformed.size} row(s)).",
        )
    folds = values.astype(np.int64).to_numpy()
    expected = np.where(np.isin(folds, test_folds), "test", np.where(np.isin(folds, val_folds), "val", "train"))
    disagree = np.flatnonzero(expected != splits.to_numpy())
    if disagree.size:
        index = int(disagree[0])
        _fail(
            ValueError,
            f"{label}: {_row(index)} has {column!r} = {folds[index]} but {split_column!r} = "
            f"{splits.iloc[index]!r}; the declared mapping (test folds {list(test_folds)}, val folds "
            f"{list(val_folds)}, other folds train) gives {str(expected[index])!r} ({disagree.size} row(s) disagree). "
            "Fix the table or declare the mapping it uses; splits are never reassigned.",
        )
    return folds


def _ids(table: pd.DataFrame, id_column: str | None, *, source_sha256: str, label: str) -> list[str]:
    if id_column is None:
        width = len(str(max(len(table) - 1, 0)))
        prefix = source_sha256[:_GENERATED_ID_DIGEST_CHARS]
        return [f"{prefix}-{row:0{width}d}" for row in range(len(table))]
    values = table[id_column]
    empty = np.flatnonzero((values.str.strip() == "").to_numpy())
    if empty.size:
        index = int(empty[0])
        _fail(ValueError, f"{label}: {_row(index)} column {id_column!r} is empty ({empty.size} row(s)).")
    repeated = values.duplicated(keep=False).to_numpy()
    if repeated.any():
        first = values[repeated].iloc[0]
        rows = np.flatnonzero((values == first).to_numpy()).tolist()
        _fail(
            ValueError,
            f"{label}: column {id_column!r} repeats ID {first!r} at rows {rows} "
            f"({int(repeated.sum())} row(s) share an ID). Supplied IDs must be unique.",
        )
    return values.tolist()


def _duplicates(constructs: pd.Series, splits: pd.Series, ids: Sequence[str], *, label: str) -> tuple[int, int]:
    """Count duplicate-sequence rows and sequences shared between splits; warn about the latter."""
    repeated = constructs.duplicated(keep=False).to_numpy()
    frame = pd.DataFrame({"seq": constructs.to_numpy(), "split": splits.to_numpy(), "id": list(ids)})[repeated]
    split_sets = frame.groupby("seq", sort=False)["split"].nunique()
    shared = split_sets[split_sets > 1]
    if len(shared):
        examples = [
            frame.loc[frame["seq"] == seq, ["id", "split"]].to_dict("records") for seq in shared.index[:_EXAMPLES]
        ]
        logger.warning(
            "%s: %d distinct construct sequence(s) occur in more than one split; splits are kept as supplied. "
            "Examples: %s",
            label,
            len(shared),
            examples,
        )
    return int(repeated.sum()), len(shared)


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
) -> MpraPreparation:
    """Write a prepared MPRA CSV to a new single-species store for ``regrex.Data(output_path)``.

    The store holds ``seq`` as canonical integer DNA ``(N, construct_length)``, ``target`` as
    ``float32`` ``(N, 1, 1)`` declared ``continuous``, and ``id`` ``(N,)`` in source row order. The
    tracks annotation has one track whose ``track_id`` is ``target_column``. The sequences
    annotation holds ``split_column`` (role ``split``), the fold column when declared,
    :data:`SOURCE_ROW_VARIABLE`, and zero padding/target-invalidity counts, so the loader serves
    an all-content ``content_mask`` and an all-valid ``target_mask``. No genomic coordinates are
    written. Its provenance records the source fingerprint, the declared columns and the
    construct, split and ID policies. Duplicate sequences are kept (policy ``allow``).

    Args:
        table_path: UTF-8 comma-separated table with a header row. Every cell is read as text.
        output_path: New local store path, for example ``HepG2.zarr``; must not exist.
        species: Species group name, for example ``"Homo_sapiens"``.
        sequence_column: Full construct sequences: uppercase ``ACGTN``, each ``construct_length`` bp.
        target_column: Scalar activity; any finite value, including negative ones.
        split_column: ``train``, ``val`` or ``test`` per row.
        fold_column: Source cross-validation fold per row, checked against ``test_folds`` and
            ``val_folds`` (any other fold is ``train``); ``None`` for a table without folds.
        test_folds: Folds whose rows must be ``test``.
        val_folds: Folds whose rows must be ``val``.
        id_column: Unique, non-empty construct IDs; ``None`` generates row IDs from the source
            fingerprint and row position.
        construct_length: Required length of every construct (bp).

    Returns:
        The written store's summary.

    Raises:
        FileExistsError: ``output_path`` already exists.
        FileNotFoundError: ``table_path`` does not exist.
        ValueError: A declared column is missing or clashes with a written name, or a row has a
            malformed or wrong-length construct, a missing or non-finite activity, an invalid
            split, a fold that disagrees with its split, or a missing or repeated ID. Messages
            name the row and column.
    """
    table_path = Path(table_path)
    if "://" in str(output_path):
        _fail(ValueError, f"output_path must be a local filesystem path; got {str(output_path)!r}.")
    output_path = Path(output_path)
    label = f"MPRA table {table_path.name}"
    if output_path.exists() or output_path.is_symlink():
        _fail(
            FileExistsError,
            f"{output_path} already exists; refusing to overwrite it. Choose a new output path, or remove the "
            "existing store yourself first.",
        )
    if not table_path.is_file():
        _fail(FileNotFoundError, f"{label}: no table at {table_path}.")
    if not isinstance(species, str) or not species.strip():
        _fail(ValueError, f"{label}: species must be a non-empty name; got {species!r}.")
    if construct_length < 1:
        _fail(ValueError, f"{label}: construct_length must be positive; got {construct_length}.")

    test_folds, val_folds = [int(fold) for fold in test_folds], [int(fold) for fold in val_folds]
    # Fingerprint and parse the same bytes, so the recorded identity is exactly what was read.
    source = table_path.read_bytes()
    source_sha256 = hashlib.sha256(source).hexdigest()
    text = source.decode("utf-8")
    header = next(csv.reader(io.StringIO(text)), [])
    repeated = sorted({name for name in header if header.count(name) > 1})
    if repeated:
        _fail(ValueError, f"{label}: the header repeats column name(s) {repeated}; each column needs one name.")
    if "\x00" in text:
        _reject_nul(text, header, label=label)
    table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if table.empty:
        _fail(ValueError, f"{label}: the table has no data rows.")
    columns = {
        "sequence": sequence_column,
        "target": target_column,
        "split": split_column,
        "fold": fold_column,
        "id": id_column,
    }
    _check_columns(table, columns, label=label)

    seq = _constructs(table[sequence_column], column=sequence_column, construct_length=construct_length, label=label)
    target = _activities(table[target_column], column=target_column, label=label).reshape(-1, 1, 1)
    splits = _splits(table[split_column], column=split_column, label=label)
    ids = _ids(table, id_column, source_sha256=source_sha256, label=label)
    n_rows = len(table)
    sequences = pd.DataFrame({SEQUENCES.id_name: ids, split_column: splits.to_numpy()})
    variables: dict[str, str | VariableInfo] = {
        split_column: split_info(f"Split assignment supplied in column {split_column!r} of the source table."),
    }
    if fold_column is not None:
        sequences[fold_column] = _folds(
            table[fold_column],
            splits,
            column=fold_column,
            split_column=split_column,
            test_folds=test_folds,
            val_folds=val_folds,
            label=label,
        )
        variables[fold_column] = f"Source cross-validation fold from column {fold_column!r}; not itself a split."
    sequences[SOURCE_ROW_VARIABLE] = np.arange(n_rows, dtype=np.int64)
    variables[SOURCE_ROW_VARIABLE] = "0-based data row of the construct in the source table."
    for name in (*PADDING_VARIABLES, *TARGET_INVALIDITY_VARIABLES):
        sequences[name] = np.zeros(n_rows, dtype=np.int32)
        variables[name] = _GEOMETRY_DESCRIPTIONS[name]

    duplicate_rows, cross_split = _duplicates(table[sequence_column], splits, ids, label=label)
    split_counts = {name: int((splits == name).sum()) for name in SPLIT_NAMES}
    provenance: dict[str, Any] = {
        "source": {"name": table_path.name, "sha256": source_sha256, "bytes": len(source)},
        "columns": columns,
        "construct": {"policy": "as_supplied", "length": construct_length},
        "split": {
            "policy": "supplied",
            "column": split_column,
            "fold_mapping": None
            if fold_column is None
            else {"test": list(test_folds), "val": list(val_folds), "train": "other folds"},
        },
        "ids": {"policy": "supplied", "column": id_column}
        if id_column is not None
        else {
            "policy": "generated_row_position",
            "format": f"<first {_GENERATED_ID_DIGEST_CHARS} hex digits of source sha256>-<0-based row>",
        },
        "duplicates": {"policy": "allow", "duplicate_rows": duplicate_rows, "cross_split_sequences": cross_split},
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.with_name(f".{output_path.name}.partial-{uuid4().hex}")
    try:
        write_species_arrays(staging, species, seq=seq, targets={"target": target}, ids=ids)
        publish_frame(
            staging,
            species,
            "sequences",
            sequences,
            description=f"MPRA constructs ({construct_length} bp) from a prepared table, in source row order.",
            variables=variables,
            produced_by=PRODUCED_BY,
            provenance=provenance,
            duplicate_sequence_policy="allow",
        )
        publish_frame(
            staging,
            species,
            "tracks",
            pd.DataFrame({"track_id": [target_column]}),
            description=f"Scalar MPRA activity from column {target_column!r} of the source table.",
            produced_by=PRODUCED_BY,
            provenance={"source": provenance["source"], "target_column": target_column},
        )
        publish_target_metadata(staging, species, {"target": {"kind": "continuous"}})
        os.rename(staging, output_path)
    except BaseException:
        logger.error("%s: preparation failed; removing the partial store %s.", label, staging)
        shutil.rmtree(staging, ignore_errors=True)
        raise

    logger.info(
        "%s: wrote %s (%d constructs, %d bp, splits %s).",
        label,
        output_path,
        n_rows,
        construct_length,
        split_counts,
    )
    return MpraPreparation(
        store_path=output_path,
        species=species,
        n_rows=n_rows,
        split_counts=split_counts,
        source_sha256=source_sha256,
        duplicate_sequence_rows=duplicate_rows,
        cross_split_sequences=cross_split,
    )
