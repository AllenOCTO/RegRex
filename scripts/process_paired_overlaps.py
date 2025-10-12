#!/usr/bin/env python3
"""
Process paired liftover BED files to calculate aligned base pairs between genomic windows.

This script reads paired alignment files, merges overlapping intervals within each
source-target window pair, and calculates the total aligned base pairs.

Usage:
    python process_paired_overlaps.py --input-file /path/to/file.bed --output-dir /path/to/output --window-width 196608 --report-percent 5.0
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import pyranges as pr

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__file__, show_stats=False, level="INFO")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Process a single paired liftover file and calculate aligned base pairs"
    )
    parser.add_argument("-i", "--input-file", type=Path, required=True, help="Input paired BED file to process")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory for results")
    parser.add_argument(
        "-w",
        "--window-width",
        type=int,
        default=196608,
        help="Width of genomic windows for percentage calculations (default: 196608)",
    )
    parser.add_argument(
        "-p",
        "--report-percent",
        type=float,
        default=5.0,
        help="Minimum percentage of aligned bp to report (default: 5.0)",
    )
    parser.add_argument(
        "--keep-best-only",
        action="store_true",
        help="Keep only the best target match for each source window (default: keep all matches)",
    )
    parser.add_argument(
        "--min-interval-size",
        type=int,
        default=10,
        help="Minimum size of intervals to consider (default: 10 bp)",
    )
    parser.add_argument(
        "-l",
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument("--no-log-file", action="store_true", help="Disable logging to file (only log to console)")
    return parser.parse_args()


def setup_file_logger(output_dir: Path, input_name: str, level: str) -> Path:
    """
    Add a file handler to the logger.

    Args:
        output_dir: Directory for log file
        input_name: Name of input file (for log filename)
        level: Logging level

    Returns:
        Path to log file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"{input_name}.log"

    # Create file handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(getattr(logging, level.upper()))

    # Create formatter (simpler format for file, without colors)
    formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(file_handler)

    return log_file


def validate_input(input_file: Path) -> None:
    """
    Validate that input file exists.

    Args:
        input_file: Path to input file

    Raises:
        FileNotFoundError: If input file doesn't exist
    """
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    logger.info(f"Input file: {input_file}")


def read_paired_bed(bed_path: Path, min_interval_size: int = 10) -> pd.DataFrame:
    """
    Read a paired BED file into a DataFrame.

    Args:
        bed_path: Path to the paired BED file

    Returns:
        DataFrame with standardized column names
    """
    logger.info(f"Reading {bed_path.name}")

    df = pd.read_csv(
        bed_path,
        sep="\t",
        header=None,
        names=[
            "lift_chr",
            "lift_start",
            "lift_end",
            "source_window",
            "target_chr",
            "target_start",
            "target_end",
            "target_window",
        ],
    )

    # Filter out tiny intervals
    df["interval_size"] = df["lift_end"] - df["lift_start"]
    before_filter = len(df)
    df = df[df["interval_size"] >= min_interval_size].copy()
    df = df.drop(columns=["interval_size"])

    logger.info(f"  Filtered out {before_filter - len(df):,} intervals < {min_interval_size}bp")
    logger.info(f"  Kept {len(df):,} intervals for processing")

    return df


def calculate_aligned_bp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate aligned base pairs for each source-target window pair.

    Args:
        df: DataFrame with overlap regions

    Returns:
        DataFrame with aligned_bp calculated for each window pair
    """
    logger.info("Calculating aligned base pairs per window pair")

    results = []
    total_groups = df.groupby(["source_window", "target_window"]).ngroups
    logger.info(f"  Processing {total_groups:,} unique window pairs")

    for i, ((src, tgt), group) in enumerate(df.groupby(["source_window", "target_window"]), 1):
        if i % 1000 == 0:
            logger.debug(f"  Processed {i:,}/{total_groups:,} window pairs")

        # Prepare for pyranges
        pr_df = group[["lift_chr", "lift_start", "lift_end"]].rename(
            columns={"lift_chr": "Chromosome", "lift_start": "Start", "lift_end": "End"}
        )

        # Merge overlapping intervals
        pr_group = pr.PyRanges(pr_df)
        merged = pr_group.merge()

        # Calculate total aligned bp
        aligned_bp = (merged.df["End"] - merged.df["Start"]).sum()

        results.append({"source_window": src, "target_window": tgt, "aligned_bp": aligned_bp})

    results_df = pd.DataFrame(results)
    logger.info(f"Calculated aligned bp for {len(results_df):,} window pairs")

    return results_df


def filter_best_matches(results_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Keep only the best target match for each source window.

    Args:
        results_df: DataFrame with aligned bp results

    Returns:
        Tuple of (filtered DataFrame, statistics dict)
    """
    logger.info("Filtering to best match per source window")

    # Collect statistics before filtering
    unique_sources_before = results_df["source_window"].nunique()
    total_pairs_before = len(results_df)

    # Count source windows with multiple targets
    sources_with_multiple = (results_df.groupby("source_window").size() > 1).sum()

    # Get max matches per source for reporting
    max_targets_per_source = results_df.groupby("source_window").size().max()
    avg_targets_per_source = results_df.groupby("source_window").size().mean()

    # Sort by aligned_bp descending and keep best match per source
    results_df = results_df.sort_values("aligned_bp", ascending=False)
    filtered = results_df.drop_duplicates(subset=["source_window"], keep="first").reset_index(drop=True)

    stats = {
        "pairs_before": total_pairs_before,
        "pairs_after": len(filtered),
        "pairs_removed": total_pairs_before - len(filtered),
        "unique_sources": unique_sources_before,
        "sources_with_multiple": sources_with_multiple,
        "max_targets_per_source": max_targets_per_source,
        "avg_targets_per_source": avg_targets_per_source,
    }

    logger.info(f"  Unique source windows: {unique_sources_before:,}")
    logger.info(f"  Source windows with multiple targets: {sources_with_multiple:,}")
    logger.info(f"  Max targets per source: {max_targets_per_source}")
    logger.info(f"  Avg targets per source: {avg_targets_per_source:.2f}")
    logger.info(
        f"  Reduced from {total_pairs_before:,} to {len(filtered):,} pairs ({stats['pairs_removed']:,} removed)"
    )

    return filtered, stats


def summarize_results(
    results_df: pd.DataFrame,
    original_count: int,
    window_width: int,
    report_percent: float,
    filtering_stats: dict = None,
) -> None:
    """
    Print summary statistics of the results.

    Args:
        results_df: DataFrame with aligned bp results
        original_count: Number of original overlap regions
        window_width: Width of genomic windows
        report_percent: Minimum percentage threshold
        filtering_stats: Optional statistics from best-match filtering
    """
    min_threshold = window_width * (report_percent / 100.0)
    high_quality = results_df.query("aligned_bp > @min_threshold")

    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Original overlap regions: {original_count:,}")
    logger.info(f"Unique window pairs: {len(results_df):,}")

    if filtering_stats:
        logger.info("")
        logger.info("Best-match filtering applied:")
        logger.info(f"  Source windows: {filtering_stats['unique_sources']:,}")
        logger.info(f"  Sources with multiple targets: {filtering_stats['sources_with_multiple']:,}")
        logger.info(f"  Pairs removed by filtering: {filtering_stats['pairs_removed']:,}")
        logger.info(f"  Avg targets per source (before): {filtering_stats['avg_targets_per_source']:.2f}")

    logger.info("")
    logger.info(f"Window width: {window_width:,} bp")
    logger.info(f"Minimum threshold ({report_percent}%): {min_threshold:,} bp")
    logger.info(f"Pairs exceeding threshold: {len(high_quality):,} ({len(high_quality) / len(results_df) * 100:.1f}%)")

    if len(results_df) > 0:
        logger.info("")
        logger.info("Alignment quality distribution:")
        logger.info(f"  Mean aligned bp: {results_df['aligned_bp'].mean():,.0f}")
        logger.info(f"  Median aligned bp: {results_df['aligned_bp'].median():,.0f}")
        logger.info(f"  Mean aligned %: {results_df['aligned_percent'].mean():.2f}%")
        logger.info(f"  Median aligned %: {results_df['aligned_percent'].median():.2f}%")

    logger.info("")
    logger.info("Top 10 window pairs by aligned bp:")
    logger.info("-" * 80)

    top_10 = results_df.nlargest(10, "aligned_bp")
    for idx, row in top_10.iterrows():
        logger.info(
            f"  {row['source_window']} -> {row['target_window']}: {row['aligned_bp']:,} bp ({row['aligned_percent']:.2f}%)"
        )


def save_results(results_df: pd.DataFrame, output_dir: Path, input_name: str, suffix: str = "") -> Path:
    """
    Save results to CSV file.

    Args:
        results_df: DataFrame with results
        output_dir: Output directory
        input_name: Name of the input file (stem)
        suffix: Optional suffix for output filename

    Returns:
        Path to the output file
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{input_name}_aligned_bp{suffix}.csv"
    output_file = output_dir / filename

    results_df.to_csv(output_file, index=False)
    logger.info(f"Results saved to: {output_file}")

    return output_file


def main():
    """Main entry point."""
    args = parse_args()

    # Update logger level
    global logger
    logger = setup_logger(__name__, show_stats=False, level=args.log_level)

    # Setup file logging (unless disabled)
    if not args.no_log_file:
        log_file = setup_file_logger(args.output_dir, args.input_file.stem, args.log_level)
    else:
        log_file = None

    logger.info("=" * 80)
    logger.info("Starting paired overlap processing")
    logger.info("=" * 80)
    logger.info(f"Input file: {args.input_file}")
    logger.info(f"Output directory: {args.output_dir}")
    if log_file:
        logger.info(f"Log file: {log_file}")
    logger.info(f"Window width: {args.window_width:,} bp")
    logger.info(f"Minimum interval size: {args.min_interval_size} bp")
    logger.info(f"Minimum percent for reporting (not used for filtering): {args.report_percent}%")
    logger.info(f"Best-match filtering: {'enabled' if args.keep_best_only else 'disabled'}")
    logger.info("")

    try:
        # Validate input
        validate_input(args.input_file)

        # Read the file
        df = read_paired_bed(args.input_file, min_interval_size=args.min_interval_size)
        original_count = len(df)

        # Calculate aligned bp
        results_df = calculate_aligned_bp(df)

        # Add percentage column
        results_df["aligned_percent"] = (results_df["aligned_bp"] / args.window_width) * 100

        # Sort by aligned bp (descending)
        results_df = results_df.sort_values("aligned_bp", ascending=False).reset_index(drop=True)

        # Optional filtering for best matches
        filtering_stats = None
        output_suffix = ""
        if args.keep_best_only:
            results_df, filtering_stats = filter_best_matches(results_df)
            output_suffix = "_best_only"

        # Summarize
        summarize_results(results_df, original_count, args.window_width, args.report_percent, filtering_stats)

        # Save results
        output_file = save_results(results_df, args.output_dir, args.input_file.stem, output_suffix)

        logger.info("")
        logger.info("=" * 80)
        logger.info("COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Output: {output_file}")
        if log_file:
            logger.info(f"Log: {log_file}")

    except Exception as e:
        logger.error(f"Error during processing: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
