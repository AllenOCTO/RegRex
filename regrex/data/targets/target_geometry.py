"""Resolve experimental target intervals using the shared crop geometry.

Coordinates describe the nominal input, not stored shift flanks or a scalar
model's interface bin size. They travel with batches as four integers:
``[input_length, start, end, aggregation_width]``.
"""

from collections.abc import Mapping
from typing import Literal

import numpy as np

from regrex.utils.crop_geometry import center_crop_bins_to_bp, center_crop_bounds
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

TargetAlignment = Literal["bin_grid", "bp_centered"]

TARGET_GEOMETRY_ATTRS = ("target_mode", "target_length", "bin_size", "target_alignment", "sequence_length")
"""Target attributes describing bin geometry, independent of track selection."""


def _fail(message: str) -> ValueError:
    logger.error(message)
    return ValueError(message)


def target_bounds(
    seq_length: int, target_length: int, bin_size: int, target_alignment: TargetAlignment
) -> tuple[int, int]:
    """Validate aggregation geometry and select an explicit target coordinate system."""
    if target_alignment not in ("bin_grid", "bp_centered"):
        raise _fail(f"Invalid target_alignment={target_alignment!r}; choose 'bin_grid' or 'bp_centered'.")
    if bin_size < 1:
        raise _fail(f"bin_size must be at least 1, got {bin_size}.")
    bounds = center_crop_bounds(seq_length, target_length)
    if target_length % bin_size:
        raise _fail(f"target_length={target_length} is not divisible by bin_size={bin_size}")
    if target_alignment == "bp_centered":
        return bounds
    return center_crop_bins_to_bp(seq_length, bin_size, target_length // bin_size)


def compute_target_windows(
    starts: np.ndarray,
    ends: np.ndarray,
    left_pads: np.ndarray,
    right_pads: np.ndarray,
    seq_length: int,
    target_length: int,
    bin_size: int,
    target_alignment: TargetAlignment = "bin_grid",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crop padded nominal input windows to their target intervals in one batch.

    Inputs and outputs are matching ``(N,)`` integer arrays. Return genomic starts,
    ends, left pads and right pads, excluding stored shift flanks. ``bin_grid``
    crops whole bins; ``bp_centered`` centres in bp, including scalar targets.
    Odd surplus belongs on the end side, as in :func:`target_bounds`.

    Clipping preserves the conceptual target width even for targets entirely in
    padding (their real-base bounds may cross). Full-length targets are identity.
    Use signed arithmetic for unsigned inputs and Python integers for extreme
    coordinates, so subtraction of left padding and boundary sums cannot wrap.
    """
    offset, _ = target_bounds(seq_length, target_length, bin_size, target_alignment)
    arrays = (starts, ends, left_pads, right_pads)
    assert starts.ndim == 1 and all(array.shape == starts.shape for array in arrays), (
        "Target window coordinates and pads must have matching (N,) shapes"
    )
    limit = np.iinfo(np.int64)
    # Reserve one nominal window of headroom on either side before arithmetic.
    # Ordinary construction arrays stay int64; oversized survivors stay exact.
    safe = seq_length <= limit.max and all(
        array.dtype.kind in "iu"
        and (
            not array.size
            or (int(array.min()) >= limit.min + seq_length and int(array.max()) <= limit.max - seq_length)
        )
        for array in arrays
    )
    safe = safe and all(
        not pad.size or (int(pad.min()) >= 0 and int(pad.max()) <= seq_length) for pad in (left_pads, right_pads)
    )
    dtype = np.int64 if safe else object
    starts, ends, left_pads, right_pads = (array.astype(dtype, copy=False) for array in arrays)
    full_starts = starts - left_pads
    assert np.all(full_starts + seq_length == ends + right_pads), "Inconsistent window geometry"
    t0 = full_starts + offset
    t1 = t0 + target_length
    tgt_starts = np.maximum(t0, starts)
    tgt_ends = np.minimum(t1, ends)
    return tgt_starts, tgt_ends, np.maximum(0, tgt_starts - t0), np.maximum(0, t1 - tgt_ends)


def resolve_target_coordinates(
    source: Mapping[str, object],
    selected: Mapping[str, object],
    *,
    input_length: int,
    stored_bins: int,
    label: str,
) -> tuple[int, int, int, int] | None:
    """Resolve a stored target's nominal interval, or warn when placement is unknown.

    Derived values share the source bins; absent attributes inherit from the source,
    while conflicting attributes are rejected. Explicit placement requires complete
    metadata. Legacy stores are left unchanged and use the documented compatibility
    path; no bp interval is invented for BED-region responses.
    """
    for key in TARGET_GEOMETRY_ATTRS:
        if key in source and key in selected and source[key] != selected[key]:
            raise _fail(f"{label}: derived target geometry {key!r} differs from its source; bins cannot move.")
    attrs = {**source, **selected}
    alignment = attrs.get("target_alignment")
    if attrs.get("target_mode") == "bed_region":
        if alignment is not None:
            raise _fail(f"{label}: BED-region targets cannot declare target_alignment.")
        return None
    if alignment is None:
        logger.warning(
            "%s: target placement metadata is incomplete; using the historical model-grid assumption, "
            "not verified coordinates. Verify the producing configuration and publish complete "
            "target_alignment, sequence_length, target_length and bin_size, or rebuild the store.",
            label,
        )
        return None
    values = {}
    for key in ("sequence_length", "target_length", "bin_size"):
        value = attrs.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise _fail(f"{label}: explicit target placement requires positive integer {key}; got {value!r}.")
        values[key] = value
    if values["sequence_length"] != input_length:
        raise _fail(f"{label}: sequence_length does not match nominal input_length={input_length} (excluding flanks).")
    if values["target_length"] != stored_bins * values["bin_size"]:
        raise _fail(f"{label}: target_length must equal stored bins times experimental bin_size.")
    if alignment not in ("bin_grid", "bp_centered"):
        raise _fail(f"{label}: invalid target_alignment={alignment!r}.")
    start, end = target_bounds(input_length, values["target_length"], values["bin_size"], alignment)
    return input_length, start, end, values["bin_size"]
