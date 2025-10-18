#!/usr/bin/env python3
"""Clean up bigwig files: rename matched files and remove unmatched files."""

import os

import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="DEBUG")


def process_species(species, base_path):
    """Process bigwig cleanup for a species."""
    logger.info(f"Processing {species}...")

    reports_dir = f"{base_path}/bigwig_cleanup_reports"
    unmatched_df = pd.read_csv(f"{reports_dir}/{species}_unmatched_and_issues.csv")
    matched_df = pd.read_csv(f"{reports_dir}/{species}_matched_files.csv")
    base_dir = f"{base_path}/{species}"

    # Rename matched files
    for _, row in matched_df.iterrows():
        file_path = os.path.join(base_dir, row["Filename"])
        safe_name = row["Cell_Type"].replace("/", "_").replace(" ", "_")
        new_path = os.path.join(base_dir, f"{safe_name}.bw")

        if file_path != new_path:
            logger.debug(f"Renaming {file_path} -> {new_path}")
            os.rename(file_path, new_path)

    # Remove unmatched files
    for _, row in unmatched_df.iterrows():
        file_path = os.path.join(base_dir, row["Filename"])
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.debug(f"Removed {file_path}")


def main():
    """Process all species."""
    base_path = "/data/datasets/sequence_models/atac/basal_ganglia"

    for species in ["human", "marmoset", "macaque"]:
        process_species(species, base_path)

    logger.info("Done!")


if __name__ == "__main__":
    main()
