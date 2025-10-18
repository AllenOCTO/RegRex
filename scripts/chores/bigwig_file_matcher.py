#!/usr/bin/env python3
"""
Match bigwig files to cell types using a file-first approach.
Each file gets matched to its BEST matching cell type.
If multiple cell types match equally well, it's flagged as ambiguous.
"""

import csv
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


def normalize_name(name):
    """Normalize names for matching: lowercase, convert spaces and hyphens to underscores."""
    name = name.lower()
    name = re.sub(r"[\s\-]+", "_", name)  # Convert spaces and hyphens to underscores
    name = re.sub(r"[^\w_]", "", name)  # Remove any other special characters
    return name


def get_file_info(filepath):
    """Get file size and modification time."""
    stats = os.stat(filepath)
    size_mb = stats.st_size / (1024 * 1024)
    mod_time = datetime.fromtimestamp(stats.st_mtime)
    return size_mb, mod_time


def match_score(cell_type, filename):
    """
    Calculate match score based on character overlap between cell_type and filename.
    Both are normalized to use underscores, so "STR D1 MSN" matches "STR_D1_MSN.bw".
    Returns (score, match_type) tuple where score is the overlap ratio.
    """
    # Normalize both to use underscores consistently
    bname = str(Path(filename).stem)  # Base name without extension
    norm_cell = normalize_name(cell_type)
    norm_file = normalize_name(bname)

    # Exact match
    if cell_type == bname:
        return (100, "exact")

    elif norm_cell == norm_file:
        return (99, "normalized_exact")

    # Calculate character overlap
    elif norm_cell in norm_file:
        # Cell type is substring of filename
        overlap_ratio = len(norm_cell) / len(norm_file) * 100
        return (overlap_ratio, "cell_in_file")

    elif norm_file in norm_cell:
        # Filename is substring of cell type
        overlap_ratio = len(norm_file) / len(norm_cell) * 100
        return (overlap_ratio, "file_in_cell")

    return (0, "no_match")


def find_best_matches(filename, cell_types):
    """
    Find best matching cell type(s) for a file.
    Returns list of (cell_type, score, match_type) tuples sorted by score.
    """
    matches = []
    for cell_type in cell_types:
        score, match_type = match_score(cell_type, filename)
        if score > 0:
            matches.append((cell_type, score, match_type))

    return sorted(matches, key=lambda x: x[1], reverse=True)


def process_species(species, base_dir, csv_path, output_dir):
    """Process one species directory."""
    logger.info("=" * 60)
    logger.info(f"Processing {species}...")
    logger.info("=" * 60)

    bigwigs_dir = Path(base_dir) / species / "bigwigs"

    if not bigwigs_dir.exists():
        logger.warning(f"Directory not found: {bigwigs_dir}")
        return

    # Read cell types from CSV
    cell_types = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cell_type = row["Group"].strip()
            if cell_type:
                cell_types.append(cell_type)

    logger.info(f"Loaded {len(cell_types)} cell types from CSV")

    # Get all .bw files with their info
    bw_files = list(bigwigs_dir.glob("*.bw"))
    logger.info(f"Found {len(bw_files)} bigwig files")

    # For each file, find best match
    file_assignments = {}  # filepath -> (cell_type, score, match_type, all_matches)
    ambiguous_files = []
    unmatched_files = []

    for bw_file in bw_files:
        matches = find_best_matches(bw_file.name, cell_types)

        if not matches:
            unmatched_files.append(bw_file)
        elif len(matches) == 1:
            # Single match - perfect!
            file_assignments[bw_file] = (matches[0][0], matches[0][1], matches[0][2], matches)
        else:
            # Multiple matches - check if there's a clear winner
            best_score = matches[0][1]
            tied_matches = [m for m in matches if m[1] == best_score]

            if len(tied_matches) == 1:
                # Clear winner
                file_assignments[bw_file] = (matches[0][0], matches[0][1], matches[0][2], matches)
            else:
                # Ambiguous - multiple matches with same score
                file_assignments[bw_file] = (matches[0][0], matches[0][1], matches[0][2], matches)
                ambiguous_files.append((bw_file, tied_matches))

    # Group files by cell type and pick newest
    cell_to_files = defaultdict(list)
    for filepath, (cell_type, score, match_type, _) in file_assignments.items():
        size_mb, mod_time = get_file_info(filepath)
        cell_to_files[cell_type].append((filepath, size_mb, mod_time, score, match_type))

    # Write matched files (newest per cell type)
    matched_output = Path(output_dir) / f"{species}_matched_files.csv"
    with open(matched_output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Cell_Type", "Filename", "Size_MB", "Date", "Match_Score", "Match_Type", "Full_Path"])

        for cell_type in sorted(cell_to_files.keys()):
            files = cell_to_files[cell_type]
            # Sort by date (newest first)
            files_sorted = sorted(files, key=lambda x: x[2], reverse=True)
            newest = files_sorted[0]
            filepath, size_mb, mod_time, score, match_type = newest

            writer.writerow(
                [
                    cell_type,
                    filepath.name,
                    f"{size_mb:.2f}",
                    mod_time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{score:.1f}",
                    match_type,
                    str(filepath),
                ]
            )

    logger.info(f"Matched {len(cell_to_files)} cell types to files")
    logger.info(f"Saved to: {matched_output}")

    # Write unmatched/problematic files
    issues_output = Path(output_dir) / f"{species}_unmatched_and_issues.csv"
    with open(issues_output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Issue_Type", "Filename", "Size_MB", "Date", "Reason", "Full_Path"])

        # Unmatched files
        for filepath in sorted(unmatched_files):
            size_mb, mod_time = get_file_info(filepath)
            writer.writerow(
                [
                    "UNMATCHED",
                    filepath.name,
                    f"{size_mb:.2f}",
                    mod_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "No cell type match found",
                    str(filepath),
                ]
            )

        # Ambiguous files (multiple equally good matches)
        for filepath, tied_matches in ambiguous_files:
            size_mb, mod_time = get_file_info(filepath)
            cell_types_str = " | ".join([f"{ct} ({score:.1f})" for ct, score, _ in tied_matches])
            writer.writerow(
                [
                    "AMBIGUOUS",
                    filepath.name,
                    f"{size_mb:.2f}",
                    mod_time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"Multiple matches: {cell_types_str}",
                    str(filepath),
                ]
            )

        # Multiple files per cell type (older files not selected)
        for cell_type, files in cell_to_files.items():
            if len(files) > 1:
                files_sorted = sorted(files, key=lambda x: x[2], reverse=True)
                for filepath, size_mb, mod_time, score, match_type in files_sorted[1:]:
                    writer.writerow(
                        [
                            "OLDER_VERSION",
                            filepath.name,
                            f"{size_mb:.2f}",
                            mod_time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"Older file for {cell_type} (newer one selected)",
                            str(filepath),
                        ]
                    )

    logger.info(f"Issues file: {issues_output}")

    # Summary stats
    logger.info("")
    logger.info("Summary:")
    logger.info(f"  Total files: {len(bw_files)}")
    logger.info(f"  Matched to cell types: {len(file_assignments)}")
    logger.info(f"  Unmatched: {len(unmatched_files)}")
    logger.info(f"  Ambiguous matches: {len(ambiguous_files)}")

    if ambiguous_files:
        logger.warning("")
        logger.warning("AMBIGUOUS MATCHES (need manual review):")
        for filepath, tied_matches in ambiguous_files[:5]:
            logger.warning(f"  {filepath.name}:")
            for ct, score, match_type in tied_matches:
                logger.warning(f"    -> {ct} (score: {score:.1f}, type: {match_type})")
        if len(ambiguous_files) > 5:
            logger.warning(f"  ... and {len(ambiguous_files) - 5} more (see CSV)")

    # Check for cell types with no files
    matched_cell_types = set(cell_to_files.keys())
    missing_cell_types = [ct for ct in cell_types if ct not in matched_cell_types]
    if missing_cell_types:
        logger.warning("")
        logger.warning(f"Cell types with no matching files ({len(missing_cell_types)}):")
        for ct in missing_cell_types[:10]:
            logger.warning(f"  - {ct}")
        if len(missing_cell_types) > 10:
            logger.warning(f"  ... and {len(missing_cell_types) - 10} more")

    # Check for multiple files per cell type
    multi_file_cells = [(ct, len(files)) for ct, files in cell_to_files.items() if len(files) > 1]
    if multi_file_cells:
        logger.info("")
        logger.info(f"Cell types with multiple file versions ({len(multi_file_cells)}):")
        for ct, count in sorted(multi_file_cells, key=lambda x: x[1], reverse=True)[:5]:
            logger.info(f"  - {ct}: {count} files (newest selected)")
        if len(multi_file_cells) > 5:
            logger.info(f"  ... and {len(multi_file_cells) - 5} more")


def main():
    # Configuration
    BASE_DIR = "/data/datasets/aibs-octo-dnaseq-modeling/basal-ganglia/data"
    CSV_PATH = (
        "/data/datasets/sequence_models/atac/basal_ganglia/HMBA_BG_consensus_annotation__consensus_anno_pre-print.csv"
    )
    OUTPUT_DIR = "/data/datasets/sequence_models/atac/basal_ganglia/bigwig_cleanup_reports"
    SPECIES = ["human", "macaque", "marmoset"]

    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    logger.info("BigWig File Matcher (File-First Approach)")
    logger.info("=" * 60)
    logger.info("Strategy: Each file -> Best matching cell type")
    logger.info(f"Base directory: {BASE_DIR}")
    logger.info(f"Cell types CSV: {CSV_PATH}")
    logger.info(f"Output directory: {OUTPUT_DIR}")

    # Process each species
    for species in SPECIES:
        try:
            process_species(species, BASE_DIR, CSV_PATH, OUTPUT_DIR)
        except Exception as e:
            logger.error(f"Error processing {species}: {e}", exc_info=True)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"Done! Check the output files in: {OUTPUT_DIR}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()



