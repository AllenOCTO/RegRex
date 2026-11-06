"""
Sequence padding and manipulation utilities.

This module provides functions for padding sequences to match model input requirements,
with support for different padding modes (random, N-padding, genomic), as well as
fetching sequences from genome FASTA files.
"""

import numpy as np
import torch
from pyfaidx import Fasta

from regrex.utils.crop_geometry import (
    center_crop_bounds,
    center_pad_offsets,
    centered_window_start,
    clip_window_to_chromosome,
    output_bins_covering_span,
)
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import seq_to_indices

logger = setup_logger(__name__)


def parse_region(region: str) -> tuple[str, int, int]:
    """Parse a UCSC-style region string into (chrom, start, end).

    Parameters
    ----------
    region
        Genomic region in ``chrX:start-end`` format (0-based, half-open).
        Commas in coordinates are stripped automatically.

    Returns
    -------
    tuple of (chrom, start, end)
    """
    region = region.replace(",", "")
    if ":" not in region or "-" not in region:
        msg = f"Invalid region format: '{region}'. Expected 'chr:start-end'."
        logger.error(msg)
        raise ValueError(msg)
    chrom, coords = region.split(":", 1)
    start_str, end_str = coords.split("-", 1)
    return chrom, int(start_str), int(end_str)


def fetch_sequence(
    genome: Fasta,
    chrom: str,
    start: int,
    end: int,
) -> np.ndarray:
    """Fetch a genomic sequence and return it as an integer-encoded array.

    Parameters
    ----------
    genome
        Open ``pyfaidx.Fasta`` handle.
    chrom
        Chromosome name (must exist in the FASTA).
    start
        0-based start coordinate.
    end
        0-based, half-open end coordinate.

    Returns
    -------
    numpy.ndarray
        Integer-encoded sequence of shape ``(end - start,)`` with dtype ``int8``.
        Encoding: A=0, C=1, G=2, T=3, N=4.
    """
    seq_str = str(genome[chrom][start:end].seq).upper()
    return seq_to_indices(seq_str)


def calculate_padding(
    sequence_length: int,
    target_length: int,
    bin_size: int,
    align_to_bins: bool = True,
) -> tuple[int, int, int]:
    """
    Calculate padding needed to extend a sequence to target length.

    The function ensures that:
    1. The sequence_length is adjusted UP to be divisible by bin_size (so it maps to whole bins)
    2. If align_to_bins=True, padding is adjusted so the sequence region aligns with bin boundaries
       in the model output. This ensures clean extraction of signal corresponding to the sequence.

    Args:
        sequence_length: Length of the sequence to be analyzed
        target_length: Required input length for the model
        bin_size: Size of output bins (for divisibility check and alignment)
        align_to_bins: If True, ensure left_pad is divisible by bin_size so sequence
                      region starts at a bin boundary

    Returns:
        Tuple of (adjusted_sequence_length, left_pad, right_pad)
            - adjusted_sequence_length: sequence_length rounded UP to nearest multiple of bin_size
            - left_pad: number of bases to pad on the left (divisible by bin_size if align_to_bins=True)
            - right_pad: number of bases to pad on the right

    Raises:
        ValueError: If sequence_length exceeds target_length
    """
    # Adjust sequence length UP to nearest multiple of bin_size (ceiling division)
    adjusted_sequence_length = ((sequence_length + bin_size - 1) // bin_size) * bin_size

    if adjusted_sequence_length != sequence_length:
        logger.warning(
            f"Adjusted sequence length from {sequence_length} to {adjusted_sequence_length} bp "
            f"to be divisible by bin_size={bin_size}. The region will be padded by "
            f"{adjusted_sequence_length - sequence_length} bp total."
        )

    # Check max sequence length
    if adjusted_sequence_length > target_length:
        msg = f"Sequence length {adjusted_sequence_length} exceeds target length {target_length}"
        logger.error(msg)
        raise ValueError(msg)

    # Centre the adjusted sequence (shared convention: extra fill position on the right).
    total_pad = target_length - adjusted_sequence_length
    left_pad, right_pad = center_pad_offsets(adjusted_sequence_length, target_length)

    # Adjust padding to align with bin boundaries if requested
    if align_to_bins and bin_size > 1:
        # Make left_pad divisible by bin_size
        left_pad_aligned = (left_pad // bin_size) * bin_size
        # Adjust right_pad to maintain total_pad
        right_pad = total_pad - left_pad_aligned

        if left_pad != left_pad_aligned:
            logger.info(
                f"Adjusted left padding from {left_pad} to {left_pad_aligned} bp "
                f"to align sequence region with bin boundaries"
            )

        left_pad = left_pad_aligned

    return adjusted_sequence_length, left_pad, right_pad


def calculate_output_bins(sequence_length: int, bin_size: int) -> tuple[int, int, int]:
    """
    Calculate which output bins correspond to the sequence region.

    Args:
        sequence_length: Length of the sequence region in bp
        bin_size: Size of each output bin in bp

    Returns:
        Tuple of (sequence_length_bins, bin_start, bin_end)
            - sequence_length_bins: number of bins covering the sequence region
            - bin_start: index of first bin covering sequence region
            - bin_end: index after last bin covering sequence region
    """
    sequence_length_bins = sequence_length // bin_size

    # Assuming the sequence region is centered in the output
    # For standard Enformer: 896 total bins, sequence region centered
    # This needs to be computed based on model's output_bins
    # For now, we'll return the sequence_length_bins and let the caller
    # compute the centering based on their model's output_bins
    return sequence_length_bins, 0, sequence_length_bins


def genomic_flank_onehot(
    genome: Fasta,
    chrom: str,
    coord: int,
    pad_len: int,
    side: str,
    chrom_length: int | None = None,
    pad_char: str = ".",
) -> np.ndarray:
    """Fetch ``pad_len`` genomic bases flanking ``coord`` and return them one-hot.

    Shared by :func:`pad_sequence` (genomic mode) and the ``genomic`` fill strategy
    so the flank-fetching logic lives in one place. (``quiet_locus`` fetches a single
    contiguous block from a background region instead of per-side flanks.)

    Args:
        genome: Open ``pyfaidx.Fasta`` handle.
        chrom: Chromosome name.
        coord: Anchor coordinate (0-based). For ``side='left'`` the flank is the
            ``pad_len`` bases immediately upstream, ``[coord - pad_len, coord)``; for
            ``side='right'`` it is the ``pad_len`` bases downstream, ``[coord, coord + pad_len)``.
        pad_len: Number of flank bases to fetch. ``<= 0`` returns an empty ``(0, 4)`` array.
        side: ``'left'`` (upstream) or ``'right'`` (downstream).
        chrom_length: Chromosome length, used to clamp the right flank at the end.
        pad_char: Character used to fill positions beyond a chromosome boundary.

    Returns:
        One-hot array of shape ``(pad_len, 4)`` (``ONEHOT_*`` conventions via
        :func:`~regrex.utils.sequence_encoding.to_one_hot`).
    """
    from regrex.utils.sequence_encoding import NUM_BASES, seq_to_indices, to_one_hot

    if pad_len <= 0:
        return np.zeros((0, NUM_BASES), dtype=np.float32)

    if side == "left":
        flank_start = max(0, coord - pad_len)
        flank_seq = str(genome[chrom][flank_start:coord].seq)
        if len(flank_seq) < pad_len:
            flank_seq = pad_char * (pad_len - len(flank_seq)) + flank_seq
    elif side == "right":
        flank_end = coord + pad_len
        if chrom_length is not None:
            flank_end = min(flank_end, chrom_length)
        flank_seq = str(genome[chrom][coord:flank_end].seq)
        if len(flank_seq) < pad_len:
            flank_seq = flank_seq + pad_char * (pad_len - len(flank_seq))
    else:
        msg = f"side must be 'left' or 'right', got {side!r}."
        logger.error(msg)
        raise ValueError(msg)

    return to_one_hot(seq_to_indices(flank_seq))


def pad_sequence(
    seq: torch.Tensor,
    left_pad: int,
    right_pad: int,
    mode: str = "random",
    genome: Fasta | None = None,
    chrom: str | None = None,
    start: int | None = None,
    end: int | None = None,
    chrom_length: int | None = None,
) -> torch.Tensor:
    """
    Pad a sequence tensor to a target length.

    N and padding encoding use the canonical constants from
    :mod:`regrex.utils.sequence_encoding` (``ONEHOT_N``,
    ``ONEHOT_PAD``, ``NUM_BASES``) so that a single change there
    propagates here automatically.

    Args:
        seq: Input sequence tensor (B, L, 4) (channels-last one-hot)
        left_pad: Number of bases to pad on the left
        right_pad: Number of bases to pad on the right
        mode: Padding mode - 'random', 'N', or 'genomic'
        genome: Fasta object for genomic padding mode (required if mode='genomic')
        chrom: Chromosome name for genomic padding (required if mode='genomic')
        start: Start position of sequence in genome (required if mode='genomic')
        end: End position of sequence in genome (required if mode='genomic')
        chrom_length: Length of chromosome (required if mode='genomic')

    Returns:
        Padded sequence tensor (B, target_length, 4) (channels-last)

    Raises:
        ValueError: If genomic mode is requested but required parameters are missing
    """
    from regrex.utils.sequence_encoding import NUM_BASES, ONEHOT_N

    batch_size = seq.shape[0]
    device = seq.device

    if mode == "random":
        # Random DNA one-hot padding
        left_padding = torch.nn.functional.one_hot(
            torch.randint(0, NUM_BASES, (batch_size, left_pad), device=device),
            num_classes=NUM_BASES,
        ).float()
        right_padding = torch.nn.functional.one_hot(
            torch.randint(0, NUM_BASES, (batch_size, right_pad), device=device),
            num_classes=NUM_BASES,
        ).float()

    elif mode == "N":
        # N padding — uses the canonical ONEHOT_N vector
        n_vec = torch.tensor(ONEHOT_N, dtype=torch.float32, device=device)
        left_padding = n_vec.expand(batch_size, left_pad, NUM_BASES).clone()
        right_padding = n_vec.expand(batch_size, right_pad, NUM_BASES).clone()

    elif mode == "genomic":
        # Extract flanking sequence from genome
        if genome is None or chrom is None or start is None or end is None:
            msg = "Genomic padding mode requires genome, chrom, start, and end parameters"
            logger.error(msg)
            raise ValueError(msg)

        # Determine padding characters based on chromosome boundaries
        # Following zarr_build.py logic:
        # - Use '.' padding at chromosome ends (when there's enough chromosome)
        # - Use 'N' padding when chromosome is too short
        use_n_padding = (
            chrom_length is not None and start == 0 and end == chrom_length and (left_pad > 0 or right_pad > 0)
        )
        pad_char = "N" if use_n_padding else "."

        # Left flank is upstream of `start`; right flank is downstream of `end`.
        left_np = genomic_flank_onehot(genome, chrom, start, left_pad, "left", chrom_length, pad_char)
        right_np = genomic_flank_onehot(genome, chrom, end, right_pad, "right", chrom_length, pad_char)
        left_padding = torch.from_numpy(left_np).unsqueeze(0).expand(batch_size, -1, -1).float().to(device)
        right_padding = torch.from_numpy(right_np).unsqueeze(0).expand(batch_size, -1, -1).float().to(device)

    else:
        msg = f"Unknown padding mode: {mode}. Use 'random', 'N', or 'genomic'."
        logger.error(msg)
        raise ValueError(msg)

    # Concatenate: [padding | design_seq | padding]  — all (B, *, 4)
    padded_seq = torch.cat([left_padding, seq, right_padding], dim=1)

    return padded_seq


def adjust_sequence_to_length(
    chrom: str,
    start: int,
    end: int,
    target_length: int,
    chrom_length: int,
) -> tuple[int, int, int, int, bool]:
    """
    Adjust genomic coordinates to exactly match target length.

    Extends or crops a genomic window to match the required length, handling
    chromosome boundaries appropriately.

    Args:
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        target_length: Required length
        chrom_length: Total chromosome length

    The window is centred with the shared convention of :mod:`regrex.utils.crop_geometry`
    (:func:`~regrex.utils.crop_geometry.centered_window_start`): it starts at
    ``start + (current_length - target_length) // 2`` when cropping and at
    ``start - (target_length - current_length) // 2`` when extending, so the extra position of an
    odd difference is always on the right. ``chr1:0-16`` cropped to 7 bp is ``[4, 11)``, the same
    positions :func:`center_pad_or_crop` keeps from the fetched sequence. Chromosome ends never
    shift the window; the overhang is reported as padding
    (:func:`~regrex.utils.crop_geometry.clip_window_to_chromosome`).

    Returns:
        Tuple of (new_start, new_end, left_pad, right_pad, success)
            - new_start: Adjusted start position
            - new_end: Adjusted end position
            - left_pad: Number of bases to pad on left (if needed)
            - right_pad: Number of bases to pad on right (if needed)
            - success: False if the window lies entirely outside the chromosome
    """
    current_length = end - start

    # If already correct length, return as-is
    if current_length == target_length:
        return start, end, 0, 0, True

    window_start = centered_window_start(start, current_length, target_length)
    try:
        new_start, new_end, left_pad, right_pad = clip_window_to_chromosome(
            window_start, window_start + target_length, chrom_length
        )
    except ValueError as exc:
        logger.warning(f"Window {chrom}:{start}-{end} cannot be adjusted to {target_length} bp: {exc}")
        return start, end, 0, 0, False
    return new_start, new_end, left_pad, right_pad, True


def center_pad_or_crop(indices: np.ndarray, target_length: int, pad_value: int | None = None) -> np.ndarray:
    """Centre-pad or centre-crop an integer-encoded sequence to *target_length*.

    Parameters
    ----------
    indices
        1-D integer-encoded sequence (any NumPy integer dtype).
    target_length
        Desired output length.  Must be a positive integer.
    pad_value
        Integer used to fill padded positions when the sequence is shorter than
        *target_length*.  Defaults to
        :data:`~regrex.utils.sequence_encoding.PADDING_INDEX` (``-1``), which
        :func:`~regrex.utils.sequence_encoding.indices_to_onehot` renders as
        ``ONEHOT_PAD`` and downstream masking treats as padding.  Pass
        :data:`~regrex.utils.sequence_encoding.N_INDEX` to fill with ``N`` instead
        (e.g. so a single-bin GAP output is not masked away for short sequences).

    Returns
    -------
    1-D ``int64`` array of length *target_length*.

    Raises
    ------
    ValueError
        If *indices* is not 1-D or *target_length* is not positive.
    """
    if indices.ndim != 1:
        msg = f"indices must be 1-D, got {indices.ndim}-D array."
        logger.error(msg)
        raise ValueError(msg)
    if target_length <= 0:
        msg = f"target_length must be positive, got {target_length}."
        logger.error(msg)
        raise ValueError(msg)

    from regrex.utils.sequence_encoding import PADDING_INDEX

    if pad_value is None:
        pad_value = PADDING_INDEX

    seq_len = len(indices)
    indices = indices.astype(np.int64)
    if seq_len == target_length:
        return indices
    if seq_len > target_length:
        start, end = center_crop_bounds(seq_len, target_length)
        return indices[start:end]
    pad_left, pad_right = center_pad_offsets(seq_len, target_length)
    return np.concatenate(
        [
            np.full(pad_left, pad_value, dtype=np.int64),
            indices,
            np.full(pad_right, pad_value, dtype=np.int64),
        ]
    )


def content_mask_for_length(original_length: int, target_length: int) -> np.ndarray:
    """Build a bp-resolution content mask aligned with :func:`center_pad_or_crop`.

    Polarity (see :mod:`regrex.utils.sequence_encoding`): ``True`` marks a real
    biological base, ``False`` marks a fill/padding position.

    The content span is :func:`~regrex.utils.crop_geometry.center_crop_bounds` of the
    target (centre pad and centre crop are inverses), the same arithmetic
    :func:`center_pad_or_crop` uses to place the sequence, so the mask stays aligned with
    the padded sequence for any ``pad_value``.  In particular it
    is correct for ``N`` fill, where ``seq != pad_value`` would wrongly flag real ``N``
    bases as padding.  There is deliberately no ``pad_value`` parameter: the mask fill is
    *always* ``False`` regardless of the sequence's pad value, which is exactly the
    decoupling this helper provides.

    Args:
        original_length: Length (bp) of the sequence before padding/cropping.
        target_length: Target length the sequence is padded/cropped to.

    Returns:
        1-D boolean array of length ``target_length``; ``True`` at content positions.
    """
    start, end = center_crop_bounds(target_length, min(original_length, target_length))
    mask = np.zeros(target_length, dtype=bool)
    mask[start:end] = True
    return mask


def content_mask_for_padding(left_pad: np.ndarray, right_pad: np.ndarray, length: int) -> np.ndarray:
    """Build per-row content masks from stored fill lengths at either end of a window.

    This is the geometry of the ``left_pad``/``right_pad`` sequence variables
    (:data:`~regrex.data.storage.annotations.PADDING_VARIABLES`): row *i* is fill on
    ``[0, left_pad[i])`` and ``[length - right_pad[i], length)`` and content in between,
    whatever nucleotide values the fill holds.

    Args:
        left_pad: Fill length at the start of each row, shape ``(N,)``.
        right_pad: Fill length at the end of each row, shape ``(N,)``.
        length: Window length ``L``.

    Returns:
        Boolean array ``(N, L)``; ``True`` at content positions.

    Raises:
        ValueError: A fill length is negative, or a row's fill exceeds ``length``.
    """
    left = np.asarray(left_pad, dtype=np.int64)
    right = np.asarray(right_pad, dtype=np.int64)
    if (
        left.shape != right.shape
        or left.ndim != 1
        or (left < 0).any()
        or (right < 0).any()
        or (left + right > length).any()
    ):
        msg = f"left_pad and right_pad must be non-negative (N,) arrays whose sum is at most {length}."
        logger.error(msg)
        raise ValueError(msg)
    position = np.arange(length)
    return (position >= left[:, None]) & (position < length - right[:, None])


def validate_bin_divisibility(length: int, bin_size: int, name: str = "sequence") -> None:
    """
    Validate that a length is divisible by bin_size.

    Args:
        length: Length to validate
        bin_size: Required divisor
        name: Name of the quantity being validated (for error messages)

    Raises:
        ValueError: If length is not divisible by bin_size
    """
    if length % bin_size != 0:
        msg = (
            f"{name} length {length} is not divisible by bin_size {bin_size}. "
            f"Use calculate_padding() to adjust the design length."
        )
        logger.error(msg)
        raise ValueError(msg)


def extract_sequence_signal(
    model_output: torch.Tensor,
    metadata: dict,
    bin_size: int,
    input_length: int,
) -> torch.Tensor:
    """
    Extract model predictions corresponding to the sequence (original) region.

    This function uses metadata from get_sequence() to crop the model output
    to only include predictions for the original region of interest, excluding
    padding regions.

    Args:
        model_output: Model predictions (B, output_bins, C) or (B, output_bins)
        metadata: Metadata dict from GenomicRegionProvider.get_sequence() containing:
                 - 'left_pad': number of bases padded on left
                 - 'original_length': length of original region in bp
        bin_size: Size of each output bin in base pairs
        input_length: Full model input length in base pairs, used to locate the
            symmetrically center-cropped output

    Returns:
        Cropped output tensor (B, sequence_bins, C) or (B, sequence_bins)
        containing only predictions for the sequence region

    Raises:
        ValueError: If the sequence region falls outside the model output coverage

    Examples:
        >>> seq, metadata = seq_provider.get_sequence(region, sequence_length=model.input_length)
        >>> outputs = model(seq)["human"]  # (1, 896, 5313)
        >>> sequence_signal = extract_sequence_signal(outputs, metadata, model.bin_size, model.input_length)
        >>> # sequence_signal shape: (1, sequence_bins, 5313) where sequence_bins = original_length // bin_size
    """
    mapping = compute_output_bin_mapping(metadata, bin_size, model_output.shape[1], input_length)
    bin_start = mapping["design_bin_start"]
    bin_end = mapping["design_bin_end"]
    original_length = metadata["original_length"]
    left_pad = metadata.get("left_pad", 0)

    if bin_start < 0 or bin_end > model_output.shape[1]:
        msg = (
            f"Sequence region maps to output bins [{bin_start}:{bin_end}], outside the "
            f"available range [0:{model_output.shape[1]}] after center cropping"
        )
        logger.error(msg)
        raise ValueError(msg)

    # Extract sequence bins
    sequence_output = model_output[:, bin_start:bin_end]

    logger.debug(
        f"Extracted sequence signal: bins [{bin_start}:{bin_end}] "
        f"from total {model_output.shape[1]} bins "
        f"(original region: {original_length} bp, left_pad: {left_pad} bp)"
    )

    return sequence_output


# Legacy name alias
extract_design_signal = extract_sequence_signal


def compute_output_bin_mapping(
    metadata: dict,
    bin_size: int,
    model_output_bins: int,
    input_length: int,
) -> dict:
    """
    Compute detailed mapping between input sequence positions and output bins.

    This is useful for understanding exactly how your sequence maps to the model output,
    especially when debugging or visualizing results.

    Args:
        metadata: Metadata dict from GenomicRegionProvider.get_sequence()
        bin_size: Size of each output bin in base pairs
        model_output_bins: Total number of bins in model output
        input_length: Full model input length in base pairs, used to locate the
            symmetrically center-cropped output

    Returns:
        Dict containing:
            - 'design_bin_start': First bin index covering design region
            - 'design_bin_end': Last bin index covering design region (exclusive)
            - 'design_bins_count': Number of bins covering design region
            - 'design_bp_start': Start of design region in input (bp)
            - 'design_bp_end': End of design region in input (bp)
            - 'total_bins': Total number of output bins
            - 'bin_size': Bin size in bp
    """
    left_pad = metadata.get("left_pad", 0)
    original_length = metadata["original_length"]

    bin_start, bin_end = output_bins_covering_span(
        left_pad, left_pad + original_length, bin_size, input_length, model_output_bins
    )

    return {
        "design_bin_start": bin_start,
        "design_bin_end": bin_end,
        "design_bins_count": bin_end - bin_start,
        "design_bp_start": left_pad,
        "design_bp_end": left_pad + original_length,
        "total_bins": model_output_bins,
        "bin_size": bin_size,
    }


def compute_sequence_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute GC content and nucleotide composition from a one-hot tensor.

    Args:
        x (torch.Tensor): One-hot encoded sequence tensor of shape ``(4, L)`` or ``(B, 4, L)``.
            Channels are ordered A, C, G, T.
            If batched, stats are computed for the first sequence only.

    Returns:
        Dict with keys ``gc_content``, ``frac_A``, ``frac_C``, ``frac_G``, ``frac_T``.
        All values are fractions in [0, 1].
    """
    if x.dim() == 3:
        x = x[0]
    # x: (4, L) — channels are A=0, C=1, G=2, T=3
    indices = x.argmax(dim=0)  # (L,)
    length = indices.shape[0]
    counts_A = (indices == 0).sum().item()
    counts_C = (indices == 1).sum().item()
    counts_G = (indices == 2).sum().item()
    counts_T = (indices == 3).sum().item()
    gc = (counts_G + counts_C) / length if length > 0 else 0.0
    return {
        "gc_content": gc,
        "frac_A": counts_A / length if length > 0 else 0.0,
        "frac_C": counts_C / length if length > 0 else 0.0,
        "frac_G": counts_G / length if length > 0 else 0.0,
        "frac_T": counts_T / length if length > 0 else 0.0,
    }
