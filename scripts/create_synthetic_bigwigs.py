#!/usr/bin/env python3
"""
Create synthetic bigWig files with signal in specified genomic regions.
"""

import argparse

import numpy as np
import pyBigWig

from enhancerdesigner.utils import setup_logger

logger = setup_logger(__name__)


def create_synthetic_bigwig(output_file, chrom_sizes, mean_peak_width=500, num_peaks_per_mb=20):
    """
    Create a synthetic bigWig file with realistic peak signals.

    Args:
        output_file: Path to output bigWig file
        chrom_sizes: Dictionary of chromosome names to sizes
        mean_peak_width: Mean width of peaks in bp (default: 500)
        num_peaks_per_mb: Number of peaks per megabase (default: 20)
    """
    bw = pyBigWig.open(output_file, "w")

    # Add header with chromosome sizes
    bw.addHeader(list(chrom_sizes.items()))

    for chrom, size in chrom_sizes.items():
        # Start with low background signal
        signal = np.random.exponential(scale=0.3, size=size) + 0.1
        signal = np.maximum(signal, 0)

        # Calculate number of peaks for this chromosome
        num_peaks = int((size / 1_000_000) * num_peaks_per_mb)

        # Generate random peak positions (avoiding edges)
        peak_centers = np.random.randint(1000, size - 1000, size=num_peaks)

        # Generate peak widths from a distribution centered at mean_peak_width
        # Using gamma distribution for realistic variation
        peak_widths = np.random.gamma(shape=4, scale=mean_peak_width / 4, size=num_peaks)
        peak_widths = peak_widths.astype(int)
        peak_widths = np.clip(peak_widths, 100, 2000)  # Keep peaks between 100-2000 bp

        # Generate peak heights (varied)
        peak_heights = np.random.gamma(shape=2, scale=5, size=num_peaks)
        peak_heights = np.clip(peak_heights, 2, 20)  # Peak heights between 2-20

        # Add each peak
        for center, width, height in zip(peak_centers, peak_widths, peak_heights, strict=False):
            half_width = width // 2
            peak_start = max(0, center - half_width)
            peak_end = min(size, center + half_width)
            peak_size = peak_end - peak_start

            # Create Gaussian-shaped peak
            x = np.linspace(-3, 3, peak_size)
            peak_signal = height * np.exp(-(x**2))

            # Add peak to signal
            signal[peak_start:peak_end] += peak_signal

        # Add some noise to make it more realistic
        signal += np.random.normal(0, 0.1, size)
        signal = np.maximum(signal, 0)  # Ensure non-negative

        # Write signal to bigWig
        values = signal.tolist()
        bw.addEntries(chrom, 0, values=values, span=1, step=1)

    bw.close()
    logger.info(f"Created {output_file} with ~{num_peaks_per_mb} peaks/Mb (mean width: {mean_peak_width} bp)")


def parse_list_arg(value, length, default_single):
    """
    Parse an argument that can be either a single value or a comma-separated list.

    Args:
        value: The input value (can be int, float, or string with commas)
        length: Expected length of the list
        default_single: Default value if not provided

    Returns:
        List of values of the specified length
    """
    if value is None:
        return [default_single] * length

    # If it's already a list, return it
    if isinstance(value, list):
        if len(value) != length:
            raise ValueError(f"List length {len(value)} doesn't match n_bigwigs {length}")
        return value

    # If it's a string with commas, split it
    if isinstance(value, str) and "," in value:
        parts = [int(x.strip()) for x in value.split(",")]
        if len(parts) != length:
            raise ValueError(f"List length {len(parts)} doesn't match n_bigwigs {length}")
        return parts

    # Otherwise it's a single value - replicate it
    return [value] * length


def main():
    parser = argparse.ArgumentParser(
        description="Create synthetic bigWig files with realistic peak signals",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create 2 bigWig files with different peak densities
  %(prog)s --fasta-index genome.fa.fai --output-dir ./output --n-bigwigs 2 --peaks-per-mb 20,15
  
  # Create 3 bigWig files with same parameters
  %(prog)s --fasta-index genome.fa.fai --output-dir ./output --n-bigwigs 3
  
  # Create 2 bigWig files with different peak widths and densities
  %(prog)s --fasta-index genome.fa.fai --output-dir ./output --n-bigwigs 2 \\
           --mean-peak-width 500,300 --peaks-per-mb 20,30
        """,
    )

    parser.add_argument("--fasta-index", required=True, help="Path to .fa.fai file")
    parser.add_argument("--output-dir", required=True, help="Output directory for bigWig files")
    parser.add_argument("--n-bigwigs", type=int, default=1, help="Number of bigWig files to create (default: 1)")
    parser.add_argument(
        "--mean-peak-width",
        type=str,
        default=None,
        help="Mean peak width in bp. Single value or comma-separated list (default: 500 for all)",
    )
    parser.add_argument(
        "--peaks-per-mb",
        type=str,
        default=None,
        help="Number of peaks per Mb. Single value or comma-separated list (default: 20 for all)",
    )
    parser.add_argument("--prefix", type=str, default="signal", help="Prefix for output filenames (default: signal)")

    args = parser.parse_args()

    # Parse list arguments
    if args.mean_peak_width:
        if "," in args.mean_peak_width:
            mean_peak_widths = [int(x.strip()) for x in args.mean_peak_width.split(",")]
        else:
            mean_peak_widths = [int(args.mean_peak_width)] * args.n_bigwigs
    else:
        mean_peak_widths = [500] * args.n_bigwigs

    if args.peaks_per_mb:
        if "," in args.peaks_per_mb:
            peaks_per_mb_list = [int(x.strip()) for x in args.peaks_per_mb.split(",")]
        else:
            peaks_per_mb_list = [int(args.peaks_per_mb)] * args.n_bigwigs
    else:
        peaks_per_mb_list = [20] * args.n_bigwigs

    # Validate list lengths
    if len(mean_peak_widths) != args.n_bigwigs:
        raise ValueError(
            f"Length of mean-peak-width list ({len(mean_peak_widths)}) doesn't match n-bigwigs ({args.n_bigwigs})"
        )
    if len(peaks_per_mb_list) != args.n_bigwigs:
        raise ValueError(
            f"Length of peaks-per-mb list ({len(peaks_per_mb_list)}) doesn't match n-bigwigs ({args.n_bigwigs})"
        )

    # Create output directory
    import os

    os.makedirs(args.output_dir, exist_ok=True)

    # Read chromosome sizes from .fai file
    chrom_sizes = {}
    with open(args.fasta_index) as f:
        for line in f:
            parts = line.strip().split("\t")
            chrom = parts[0]
            size = int(parts[1])
            chrom_sizes[chrom] = size

    logger.info(f"Found {len(chrom_sizes)} chromosomes:")
    for chrom, size in chrom_sizes.items():
        logger.info(f"  {chrom}: {size:,} bp")

    # Create synthetic bigWig files
    logger.info(f"Creating {args.n_bigwigs} synthetic bigWig file(s)...")
    for i in range(args.n_bigwigs):
        output_file = os.path.join(args.output_dir, f"{args.prefix}{i + 1}.bw")
        mean_width = mean_peak_widths[i]
        peaks_per_mb = peaks_per_mb_list[i]

        logger.info(f"[{i + 1}/{args.n_bigwigs}] Creating {output_file}")
        logger.info(f"  Peak width: mean={mean_width} bp, range ~100-2000 bp")
        logger.info(f"  Peak density: ~{peaks_per_mb} peaks/Mb")

        create_synthetic_bigwig(output_file, chrom_sizes, mean_width, peaks_per_mb)

    logger.info("Done!")
    logger.info(f"Output files in: {args.output_dir}")
    for i in range(args.n_bigwigs):
        logger.info(f"  {args.prefix}{i + 1}.bw")


if __name__ == "__main__":
    main()
