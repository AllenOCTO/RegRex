#!/usr/bin/env python3
"""
CLI script to find conserved genomic windows across three species.

This is a thin wrapper around the enhancerdesigner.data.synteny module.

Usage:
    python find_conserved_windows.py --data-dir /path/to/alignments \\
        --species human mouse rat --threshold 30 --output-dir results/
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from enhancerdesigner.data.synteny import analyze_conserved_windows
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Find conserved genomic windows across three species")
    parser.add_argument("-d", "--data-dir", type=Path, required=True, help="Directory containing alignment CSV files")
    parser.add_argument(
        "-s",
        "--species",
        nargs=3,
        required=True,
        help="Three species names (e.g., human mouse rat); names must match filenames (e.g., human_to_mouse_*.csv)",
    )
    parser.add_argument(
        "-t", "--threshold", type=float, default=30.0, help="Minimum aligned_percent threshold (default: 30)"
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Output directory for results (default: current directory)",
        default=Path("."),
    )
    parser.add_argument(
        "--save-log",
        action="store_true",
        help="Save summary statistics to YAML log file",
    )
    # add save-orthology-graph argument, make true by default
    parser.add_argument(
        "--save-orthology-graph",
        action="store_true",
        help="Save orthology graph to pickle file",
        default=True,
    )
    parser.add_argument(
        "--suffix", type=str, default="_paired_aligned_bp_best_only.csv", help="File suffix for alignment files"
    )
    parser.add_argument(
        "-l",
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    return parser.parse_args()


def save_triplets(triplets: list, species_list: list, output_path: Path) -> None:
    """Save triplets to CSV file."""
    if not triplets:
        logger.warning("No triplets found to save")
        return

    df = pd.DataFrame(triplets, columns=[f"{sp}_window" for sp in sorted(species_list)])
    df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df):,} conserved triplets to: {output_path}")


def save_pairs(pairs_dict: dict, output_dir: Path) -> dict:
    """Save pair-only relationships to separate CSV files."""
    saved_files = {}

    for key, pairs in pairs_dict.items():
        if not pairs:
            logger.info(f"No pair-only relationships for {key}")
            continue

        # Extract species names from key
        sp_a, sp_b = key.split("__")

        # Create dataframe
        df = pd.DataFrame(pairs, columns=[f"{sp_a}_window", f"{sp_b}_window"])
        df = df.sort_values(by=list(df.columns)).reset_index(drop=True)

        # Save file
        output_path = output_dir / f"pair_only_{key.replace('__', '_to_')}.csv"
        df.to_csv(output_path, index=False)
        saved_files[key] = str(output_path)

        logger.info(f"Saved {len(df):,} pair-only relationships for {key} to: {output_path}")

    return saved_files


def save_summary_log(
    output_dir: Path,
    species_list: list,
    threshold: float,
    triplets_count: int,
    pairs_counts: dict,
    files_saved: dict,
) -> None:
    """Save summary statistics to YAML log file."""
    log_path = output_dir / "conservation_summary.yaml"

    summary = {
        "analysis_parameters": {
            "species": sorted(species_list),
            "alignment_threshold_percent": threshold,
        },
        "results": {
            "conserved_triplets": {
                "count": triplets_count,
                "file": str(files_saved.get("triplets", "")),
            },
            "pair_only_relationships": {
                pair_key: {
                    "count": count,
                    "file": str(files_saved.get(pair_key, "")),
                }
                for pair_key, count in pairs_counts.items()
            },
        },
        "summary_statistics": {
            "total_conserved_triplets": triplets_count,
            "total_pair_only_relationships": sum(pairs_counts.values()),
        },
    }

    with open(log_path, "w") as f:
        yaml.dump(summary, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Saved summary log to: {log_path}")


def print_summary(triplets_count: int, pairs_counts: dict, species_list: list) -> None:
    """Print a nice summary of results."""
    logger.info("=" * 80)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Species analyzed: {', '.join(sorted(species_list))}")
    logger.info("")
    logger.info(f"Conserved triplets found: {triplets_count:,}")
    logger.info("")
    logger.info("Pair-only relationships (not in triplets):")
    for key, count in sorted(pairs_counts.items()):
        logger.info(f"  {key}: {count:,} pairs")
    logger.info("")
    logger.info(f"Total pair-only relationships: {sum(pairs_counts.values()):,}")
    logger.info("=" * 80)


def save_orthology_graph(maps: dict, triplets: list, pairs: dict, species_list: list, output_path: Path):
    """Save orthology relationships as NetworkX graph."""
    import networkx as nx

    G = nx.Graph()
    s0, s1, s2 = sorted(species_list)

    # Add triplets
    for w0, w1, w2 in triplets:
        G.add_edge((s0, w0), (s1, w1))
        G.add_edge((s1, w1), (s2, w2))
        G.add_edge((s0, w0), (s2, w2))

    # Add pairs
    for pair_key, pair_list in pairs.items():
        spa, spb = pair_key.split("__")
        for wa, wb in pair_list:
            G.add_edge((spa, wa), (spb, wb))

    # Save with metadata
    import pickle

    data = {
        "graph": G,
        "species": sorted(species_list),
        "n_triplets": len(triplets),
        "n_pairs": {k: len(v) for k, v in pairs.items()},
    }
    with open(output_path, "wb") as f:
        pickle.dump(data, f)

    logger.info(f"Saved orthology graph to {output_path}")
    return G


def main():
    """Main entry point."""
    args = parse_args()

    # Update logger level
    global logger
    logger = setup_logger(__name__, show_stats=False, level=args.log_level)

    # Validate inputs
    if not args.data_dir.exists():
        logger.error(f"Data directory not found: {args.data_dir}")
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")

    logger.info("=" * 80)
    logger.info("CONSERVATION ANALYSIS")
    logger.info("=" * 80)
    logger.info(f"Species: {', '.join(args.species)}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Alignment threshold: {args.threshold}%")
    logger.info("")

    # Run analysis
    results = analyze_conserved_windows(
        base_path=args.data_dir,
        species_list=args.species,
        threshold=args.threshold,
        suffix=args.suffix,
        verbose=True,
    )

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("")
    logger.info("Saving results...")
    logger.info("")

    # Save triplets
    triplets_path = args.output_dir / "conserved_triplets.csv"
    save_triplets(results["triplets"], args.species, triplets_path)

    # Save pairs
    files_saved = {"triplets": str(triplets_path)}
    pair_files = save_pairs(results["pairs"], args.output_dir)
    files_saved.update(pair_files)

    # Save orthology graph
    if args.save_orthology_graph:
        graph_path = args.output_dir / "orthology_graph.pkl"
        save_orthology_graph(results["maps"], results["triplets"], results["pairs"], args.species, graph_path)
        files_saved["orthology_graph"] = str(graph_path)

    # Optionally save YAML log
    if args.save_log:
        logger.info("")
        pairs_counts = {key: len(pairs) for key, pairs in results["pairs"].items()}
        save_summary_log(
            args.output_dir,
            args.species,
            args.threshold,
            len(results["triplets"]),
            pairs_counts,
            files_saved,
        )

    # Print summary
    logger.info("")
    pairs_counts = {key: len(pairs) for key, pairs in results["pairs"].items()}
    print_summary(len(results["triplets"]), pairs_counts, args.species)


if __name__ == "__main__":
    main()
