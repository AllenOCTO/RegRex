"""
Sequence padding and manipulation utilities.

This module provides functions for padding sequences to match model input requirements,
with support for different padding modes (random, N-padding, genomic).
"""

import torch
from pyfaidx import Fasta

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def calculate_padding(
    design_length: int,
    target_length: int,
    bin_size: int,
) -> tuple[int, int, int]:
    """
    Calculate padding needed to extend a design sequence to target length.

    Args:
        design_length: Length of the sequence to be optimized/analyzed
        target_length: Required input length for the model
        bin_size: Size of output bins (for divisibility check)

    Returns:
        Tuple of (adjusted_design_length, left_pad, right_pad)
            - adjusted_design_length: design_length adjusted to be divisible by bin_size
            - left_pad: number of bases to pad on the left
            - right_pad: number of bases to pad on the right

    Raises:
        ValueError: If design_length exceeds target_length
    """
    # Adjust design length to be divisible by bin_size
    adjusted_design_length = (design_length // bin_size) * bin_size

    if adjusted_design_length != design_length:
        logger.warning(
            f"Adjusted design length from {design_length} to {adjusted_design_length} "
            f"to be divisible by bin_size={bin_size}"
        )

    # Check max design length
    if adjusted_design_length > target_length:
        raise ValueError(
            f"Design length {adjusted_design_length} exceeds target length {target_length}"
        )

    # Calculate symmetric padding
    total_pad = target_length - adjusted_design_length
    left_pad = total_pad // 2
    right_pad = total_pad - left_pad

    return adjusted_design_length, left_pad, right_pad


def calculate_output_bins(design_length: int, bin_size: int) -> tuple[int, int, int]:
    """
    Calculate which output bins correspond to the design region.

    Args:
        design_length: Length of the design region in bp
        bin_size: Size of each output bin in bp

    Returns:
        Tuple of (design_length_bins, bin_start, bin_end)
            - design_length_bins: number of bins covering the design region
            - bin_start: index of first bin covering design region
            - bin_end: index after last bin covering design region
    """
    design_length_bins = design_length // bin_size

    # Assuming the design region is centered in the output
    # For standard Enformer: 896 total bins, design region centered
    # This needs to be computed based on model's output_bins
    # For now, we'll return the design_length_bins and let the caller
    # compute the centering based on their model's output_bins
    return design_length_bins, 0, design_length_bins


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

    Args:
        seq: Input sequence tensor [B, 4, L] (channels-first one-hot)
        left_pad: Number of bases to pad on the left
        right_pad: Number of bases to pad on the right
        mode: Padding mode - 'random', 'N', or 'genomic'
        genome: Fasta object for genomic padding mode (required if mode='genomic')
        chrom: Chromosome name for genomic padding (required if mode='genomic')
        start: Start position of sequence in genome (required if mode='genomic')
        end: End position of sequence in genome (required if mode='genomic')
        chrom_length: Length of chromosome (required if mode='genomic')

    Returns:
        Padded sequence tensor [B, target_length, 4] (channels-last)

    Raises:
        ValueError: If genomic mode is requested but required parameters are missing
    """
    batch_size = seq.shape[0]
    device = seq.device

    if mode == "random":
        # Random DNA one-hot padding
        left_padding = torch.nn.functional.one_hot(
            torch.randint(0, 4, (batch_size, left_pad), device=device),
            num_classes=4,
        ).float()
        right_padding = torch.nn.functional.one_hot(
            torch.randint(0, 4, (batch_size, right_pad), device=device),
            num_classes=4,
        ).float()

    elif mode == "N":
        # N padding (ambiguous base = all zeros in one-hot)
        left_padding = torch.zeros(batch_size, left_pad, 4, device=device)
        right_padding = torch.zeros(batch_size, right_pad, 4, device=device)

    elif mode == "genomic":
        # Extract flanking sequence from genome
        if genome is None or chrom is None or start is None or end is None:
            raise ValueError(
                "Genomic padding mode requires genome, chrom, start, and end parameters"
            )

        from enhancerdesigner.utils.sequence_encoding import seq_to_indices, to_one_hot

        # Determine padding characters based on chromosome boundaries
        # Following zarr_build.py logic:
        # - Use '.' padding at chromosome ends (when there's enough chromosome)
        # - Use 'N' padding when chromosome is too short
        use_n_padding = (
            chrom_length is not None
            and start == 0
            and end == chrom_length
            and (left_pad > 0 or right_pad > 0)
        )
        pad_char = "N" if use_n_padding else "."

        # Extract left flanking sequence
        if left_pad > 0:
            left_start = max(0, start - left_pad)
            left_seq = str(genome[chrom][left_start:start].seq)
            # Pad if we hit chromosome start
            if len(left_seq) < left_pad:
                left_seq = pad_char * (left_pad - len(left_seq)) + left_seq
            left_indices = seq_to_indices(left_seq)
            left_padding = to_one_hot(left_indices).unsqueeze(0).expand(batch_size, -1, -1)
            left_padding = left_padding.to(device)
        else:
            left_padding = torch.zeros(batch_size, 0, 4, device=device)

        # Extract right flanking sequence
        if right_pad > 0:
            right_end = end + right_pad
            if chrom_length is not None:
                right_end = min(right_end, chrom_length)
            right_seq = str(genome[chrom][end:right_end].seq)
            # Pad if we hit chromosome end
            if len(right_seq) < right_pad:
                right_seq = right_seq + pad_char * (right_pad - len(right_seq))
            right_indices = seq_to_indices(right_seq)
            right_padding = to_one_hot(right_indices).unsqueeze(0).expand(batch_size, -1, -1)
            right_padding = right_padding.to(device)
        else:
            right_padding = torch.zeros(batch_size, 0, 4, device=device)

    else:
        raise ValueError(f"Unknown padding mode: {mode}. Use 'random', 'N', or 'genomic'.")

    # Convert input from [B, 4, L] to [B, L, 4]
    seq_transposed = seq.permute(0, 2, 1)

    # Concatenate: [padding | design_seq | padding]
    padded_seq = torch.cat([left_padding, seq_transposed, right_padding], dim=1)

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

    This function mirrors the logic from zarr_build.py's adjust_window_to_length.
    It extends or crops a genomic window to match the required length, handling
    chromosome boundaries appropriately.

    Args:
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based, exclusive)
        target_length: Required length
        chrom_length: Total chromosome length

    Returns:
        Tuple of (new_start, new_end, left_pad, right_pad, success)
            - new_start: Adjusted start position
            - new_end: Adjusted end position
            - left_pad: Number of bases to pad on left (if needed)
            - right_pad: Number of bases to pad on right (if needed)
            - success: False if window cannot be properly created
    """
    current_length = end - start

    # If already correct length, return as-is
    if current_length == target_length:
        return start, end, 0, 0, True

    # Calculate center of current window
    center = (start + end) // 2

    # Calculate desired start and end centered on current window
    half_L = target_length // 2
    new_start = center - half_L
    new_end = new_start + target_length

    left_pad = 0
    right_pad = 0

    # Check if we go beyond chromosome boundaries
    if new_start < 0:
        # Need left padding
        left_pad = -new_start
        new_start = 0

        # Adjust end to ensure we have exactly target_length positions
        available_bases = chrom_length - new_start
        if available_bases < target_length - left_pad:
            right_pad = target_length - left_pad - available_bases
            new_end = chrom_length
        else:
            new_end = new_start + (target_length - left_pad)

    elif new_end > chrom_length:
        # Need right padding
        right_pad = new_end - chrom_length
        new_end = chrom_length

        # Adjust start to ensure we have exactly target_length positions
        available_bases = new_end - 0
        if available_bases < target_length - right_pad:
            left_pad = target_length - right_pad - available_bases
            new_start = 0
        else:
            new_start = new_end - (target_length - right_pad)

    # Final validation
    actual_length = (new_end - new_start) + left_pad + right_pad
    if actual_length != target_length:
        logger.warning(
            f"Window {chrom}:{start}-{end} adjustment failed: "
            f"got length {actual_length}, expected {target_length}"
        )
        return start, end, 0, 0, False

    return new_start, new_end, left_pad, right_pad, True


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
        raise ValueError(
            f"{name} length {length} is not divisible by bin_size {bin_size}. "
            f"Use calculate_padding() to adjust the design length."
        )
