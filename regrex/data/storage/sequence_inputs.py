"""Stored sequence inputs and padding geometry shared by Data and training loading."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn, cast

import numpy as np

from regrex.data.storage.annotations import PADDING_VARIABLES, STORED_PADDING_VARIABLES, InvalidAnnotationError
from regrex.data.storage.dataset_store import read_seq, stored_shift_pad
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_utils import content_mask_for_padding

if TYPE_CHECKING:
    import numpy.typing as npt
    import pandas as pd
    import zarr

logger = setup_logger(__name__)


def _fail(message: str) -> NoReturn:
    logger.error(message)
    raise InvalidAnnotationError(message)


def validated_counts(sequences: pd.DataFrame, name: str, upper_bound: int, *, label: str) -> np.ndarray:
    """Return one runtime count column after strict integer and range validation."""
    values = sequences[name].to_numpy()
    if values.dtype.kind not in "iu":
        _fail(f"{label} {name!r} must contain integers, got dtype {values.dtype}.")
    negative = np.flatnonzero(values < 0)
    if negative.size:
        i = int(negative[0])
        _fail(f"{label} {name!r} must be nonnegative; row {i} holds {values[i]}.")
    too_large = np.flatnonzero(values > upper_bound)
    if too_large.size:
        i = int(too_large[0])
        _fail(f"{label} {name!r} exceeds its bound {upper_bound}; row {i} holds {values[i]}.")
    return values.astype(np.int32)


def sequence_padding(
    sequences: pd.DataFrame, input_length: int, shift_pad: int, *, label: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Validate central and stored-window edge counts, without inspecting nucleotide values.

    Returns central left/right and stored left/right counts in annotation row order.
    Absent metadata means all content only for an unflanked store. Flanked stores must
    describe both windows so training shifts never invent biological content in fill.
    """
    columns = set(sequences.columns)
    for names, description in (
        (PADDING_VARIABLES, "padding"),
        (STORED_PADDING_VARIABLES, "stored-window padding"),
    ):
        present = columns.intersection(names)
        if present and present != set(names):
            missing = sorted(set(names) - present)
            _fail(f"{label} sequence annotation has incomplete {description} metadata; missing {missing}.")
    has_padding = columns.issuperset(PADDING_VARIABLES)
    has_stored_padding = columns.issuperset(STORED_PADDING_VARIABLES)
    if has_stored_padding and not has_padding:
        _fail(
            f"{label} stored-window padding ('wide_left_pad'/'wide_right_pad') requires "
            "'left_pad'/'right_pad' for the central model-input window."
        )
    if not has_padding:
        if shift_pad > 0:
            _fail(
                f"{label} the stored window carries a shift_pad={shift_pad} flank but the sequence "
                "annotation has no padding metadata ('left_pad'/'right_pad' and "
                "'wide_left_pad'/'wide_right_pad'); a shifted crop could not tell flank fill from "
                "sequence. Rebuild the store, or publish the variables with "
                "regrex.data.storage.annotation_access.set_annotation_variables."
            )
        return None

    left, right = (validated_counts(sequences, name, input_length, label=label) for name in PADDING_VARIABLES)
    invalid = np.flatnonzero(left.astype(np.int64) + right.astype(np.int64) > input_length)
    if invalid.size:
        i = int(invalid[0])
        _fail(f"{label} left_pad + right_pad exceeds input_length={input_length} at row {i} ({left[i]} + {right[i]}).")
    if not has_stored_padding:
        if shift_pad > 0:
            _fail(
                f"{label} the stored window carries a shift_pad={shift_pad} flank but the sequence "
                "annotation lacks 'wide_left_pad'/'wide_right_pad'; a shifted crop could not tell flank fill "
                "from sequence. Rebuild the store, or publish the variables with "
                "regrex.data.storage.annotation_access.set_annotation_variables."
            )
        return left, right, left.copy(), right.copy()

    stored_length = input_length + 2 * shift_pad
    wide_left, wide_right = (
        validated_counts(sequences, name, stored_length, label=label) for name in STORED_PADDING_VARIABLES
    )
    invalid = np.flatnonzero(wide_left.astype(np.int64) + wide_right.astype(np.int64) > stored_length)
    if invalid.size:
        i = int(invalid[0])
        _fail(
            f"{label} wide_left_pad + wide_right_pad exceeds the stored width {stored_length} "
            f"at row {i} ({wide_left[i]} + {wide_right[i]})."
        )
    expected_left = np.maximum(wide_left.astype(np.int64) - shift_pad, 0)
    expected_right = np.maximum(wide_right.astype(np.int64) - shift_pad, 0)
    mismatch = np.flatnonzero((expected_left != left) | (expected_right != right))
    if mismatch.size:
        i = int(mismatch[0])
        _fail(
            f"{label} stored-window padding disagrees with the central padding at row {i}: "
            f"wide ({wide_left[i]}, {wide_right[i]}) with shift_pad={shift_pad} implies central "
            f"({expected_left[i]}, {expected_right[i]}), annotation has ({left[i]}, {right[i]})."
        )
    return left, right, wide_left, wide_right


def read_sequence_inputs(
    group: zarr.Group,
    sequences: pd.DataFrame,
    rows: npt.NDArray[np.intp] | slice,
    *,
    label: str,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_], tuple[str, ...]]:
    """Read unaugmented central inputs for rows and their aligned, selected annotation.

    Values use the same center crop as ``read_seq``. Central padding metadata describes
    that crop already; stored-window counts are validated but must not be applied to it.
    """
    sequence = cast("zarr.Array", group["seq"])
    shift_pad = stored_shift_pad(sequence, label=label)
    input_length = int(sequence.shape[1]) - 2 * shift_pad
    padding = sequence_padding(sequences, input_length, shift_pad, label=label)
    values = read_seq(group, rows, label=label)
    assert values.shape == (len(sequences), input_length), values.shape
    content_mask = (
        np.ones(values.shape, dtype=bool)
        if padding is None
        else content_mask_for_padding(padding[0], padding[1], input_length)
    )
    return values, content_mask, tuple(sequences["id"])
