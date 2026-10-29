"""Resolve experimental target intervals using the shared crop geometry.

Coordinates describe the nominal input, not stored shift flanks or a scalar
model's interface bin size. They travel with batches as four integers:
``[input_length, start, end, aggregation_width]``.
"""

from collections.abc import Mapping
from typing import Literal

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
