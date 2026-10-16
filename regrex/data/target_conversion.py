"""Shared conversion of table targets: continuous columns, class labels and one-hot encoding.

The one implementation of the ``(N, 1, C)`` continuous and one-hot target conventions, used by
table preparation and by the in-memory sequence containers. It reads nothing, splits nothing and
knows no store or Lightning; diagnostics name rows through a caller-supplied
:data:`~regrex.data.table_source.RowLabel`. Target-space transformations of stored signal
(:mod:`regrex.data.target_transforms`, :mod:`regrex.data.target_processing`) are a different
concern and do not live here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd

from regrex.data.table_source import RowLabel, plain_row
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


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
