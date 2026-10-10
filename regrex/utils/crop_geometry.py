"""Centre-crop and centre-pad geometry shared by models, data and visualisation.

One convention is used everywhere a window is centred on another: a window of ``w``
positions centred on ``s`` positions starts at ``(s - w) // 2`` when cropping
(``w <= s``), and the content starts at ``(w - s) // 2`` when padding (``w > s``).
For an odd difference the extra position is always on the END side: a crop drops one
more position at the end, a pad adds one more fill position at the end. Crop and pad
are exact inverses: the content span of a centre-pad of ``n`` into ``L`` is
``center_crop_bounds(L, n)``.

All bounds are half-open ``[start, end)`` in the caller's units (bins or bp). The
helpers are strict: a crop never pads and a pad never truncates; an impossible request
raises :class:`ValueError`.
"""

from __future__ import annotations

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

__all__ = [
    "center_crop_bins_to_bp",
    "center_crop_bounds",
    "center_pad_offsets",
    "centered_window_start",
    "clip_window_to_chromosome",
    "output_bins_covering_span",
]


def _fail(message: str) -> ValueError:
    logger.error(message)
    return ValueError(message)


def center_crop_bounds(source_length: int, requested_length: int) -> tuple[int, int]:
    """Half-open bounds of the ``requested_length`` central positions of ``source_length``.

    ``start = (source_length - requested_length) // 2``; for an odd difference one more
    position is dropped at the end than at the start. For example ``16 -> 7`` keeps
    ``[4, 11)`` and ``16 -> 1`` keeps ``[7, 8)``.

    Args:
        source_length: Number of positions available.
        requested_length: Number of positions to keep; ``1 <= requested_length <= source_length``.

    Returns:
        ``(start, end)`` with ``end - start == requested_length``.

    Raises:
        ValueError: ``requested_length`` is below 1 or exceeds ``source_length`` (a crop never pads).
    """
    if requested_length < 1:
        raise _fail(f"Cannot crop to {requested_length} positions: the requested length must be at least 1.")
    if requested_length > source_length:
        raise _fail(
            f"Cannot crop {source_length} positions to {requested_length}: the requested length exceeds the "
            "source. A centre crop never pads; reduce the requested length or pad explicitly."
        )
    start = (source_length - requested_length) // 2
    return start, start + requested_length


def center_pad_offsets(content_length: int, target_length: int) -> tuple[int, int]:
    """Left and right fill counts that centre ``content_length`` positions inside ``target_length``.

    ``left = (target_length - content_length) // 2``; for an odd difference the extra fill
    position is on the right. The content therefore occupies
    ``center_crop_bounds(target_length, content_length)``.

    Raises:
        ValueError: ``content_length`` is negative or exceeds ``target_length`` (a pad never truncates).
    """
    if content_length < 0:
        raise _fail(f"content_length must be non-negative, got {content_length}.")
    if content_length > target_length:
        raise _fail(
            f"Cannot centre {content_length} positions inside {target_length}: the content exceeds the target. "
            "A centre pad never truncates; crop explicitly first."
        )
    left = (target_length - content_length) // 2
    return left, target_length - content_length - left


def centered_window_start(anchor_start: int, anchor_length: int, window_length: int) -> int:
    """Start of a ``window_length`` window centred on ``[anchor_start, anchor_start + anchor_length)``.

    The result is in the anchor's coordinates and may be negative. When the window is
    shorter than the anchor it is the crop start (:func:`center_crop_bounds`); when it is
    longer, the anchor sits at the pad offset (:func:`center_pad_offsets`) inside it, so
    both directions share one tie-break.

    Raises:
        ValueError: ``window_length`` is below 1 or ``anchor_length`` is negative.
    """
    if anchor_length < 0:
        raise _fail(f"anchor_length must be non-negative, got {anchor_length}.")
    if window_length < 1:
        raise _fail(f"window_length must be at least 1, got {window_length}.")
    if window_length <= anchor_length:
        return anchor_start + center_crop_bounds(anchor_length, window_length)[0]
    return anchor_start - center_pad_offsets(anchor_length, window_length)[0]


def center_crop_bins_to_bp(input_length: int, bin_size: int, output_bins: int) -> tuple[int, int]:
    """Base-pair bounds of the ``output_bins`` central bins of an ``input_length`` window.

    The crop is computed on the bin grid (``input_length // bin_size`` bins) and then scaled,
    so it matches a model that crops its binned output. For ``input_length=2048``,
    ``bin_size=128``, ``output_bins=7`` the bins are ``[4, 11)`` and the bp span is
    ``[512, 1408)``; cropping in bp would give ``576``, half a bin off the model grid.

    ``input_length`` must cover whole bins. Models handle a partial trailing bin in
    model-specific ways (Enformer's pooling pads an odd length to one more bin), so no single
    grid can be assumed for it; profile models reject such inputs through
    :class:`~regrex.models.base.ModelConstraints`.

    Raises:
        ValueError: ``bin_size`` is below 1, ``input_length`` is not a multiple of ``bin_size``,
            or ``output_bins`` is outside ``1..input_bins``.
    """
    if bin_size < 1:
        raise _fail(f"bin_size must be at least 1, got {bin_size}.")
    if input_length % bin_size:
        raise _fail(
            f"input_length={input_length} is not a multiple of bin_size={bin_size}; the output crop is defined "
            "on whole bins, so the input must be a multiple of bin_size."
        )
    bin_start, bin_end = center_crop_bounds(input_length // bin_size, output_bins)
    return bin_start * bin_size, bin_end * bin_size


def output_bins_covering_span(
    bp_start: int, bp_end: int, bin_size: int, input_length: int, output_bins: int
) -> tuple[int, int]:
    """Output-bin interval covering the input span ``[bp_start, bp_end)`` after the centre crop.

    Input positions map to input bins ``floor(bp_start / bin_size) .. ceil(bp_end / bin_size)``;
    the model keeps the central ``output_bins`` of those bins
    (:func:`center_crop_bins_to_bp`), so the output-bin interval is the input-bin interval
    shifted by the crop start. The result is NOT clipped: a start below ``0`` or an end above
    ``output_bins`` means the span is partly outside the model output, and callers raise with
    their own context.

    Raises:
        ValueError: ``bp_start > bp_end``, the span leaves ``[0, input_length]``, or the bin
            geometry is invalid (see :func:`center_crop_bins_to_bp`).
    """
    if bp_start < 0 or bp_end > input_length or bp_start > bp_end:
        raise _fail(
            f"Span [{bp_start}, {bp_end}) must lie inside the input window [0, {input_length}) with start <= end."
        )
    crop_bp_start, _ = center_crop_bins_to_bp(input_length, bin_size, output_bins)
    crop_bin_start = crop_bp_start // bin_size
    first_bin = bp_start // bin_size
    last_bin_exclusive = -(-bp_end // bin_size)
    return first_bin - crop_bin_start, last_bin_exclusive - crop_bin_start


def clip_window_to_chromosome(start: int, end: int, chrom_length: int) -> tuple[int, int, int, int]:
    """Clip a genomic window to ``[0, chrom_length)`` and report the overhang as padding.

    Chromosome-boundary policy: the window is never shifted; positions beyond either end are
    counted as synthetic padding so the padded window keeps its original origin.

    Returns:
        ``(clipped_start, clipped_end, left_pad, right_pad)`` with
        ``clipped_end - clipped_start + left_pad + right_pad == end - start``.

    Raises:
        ValueError: ``start >= end`` or ``chrom_length < 1``.
    """
    if end <= start:
        raise _fail(f"Window [{start}, {end}) must be non-empty.")
    if chrom_length < 1:
        raise _fail(f"chrom_length must be at least 1, got {chrom_length}.")
    left_pad = max(-start, 0)
    right_pad = max(end - chrom_length, 0)
    clipped_start = start + left_pad
    clipped_end = end - right_pad
    if clipped_end <= clipped_start:
        raise _fail(f"Window [{start}, {end}) lies entirely outside the chromosome of length {chrom_length}.")
    return clipped_start, clipped_end, left_pad, right_pad
