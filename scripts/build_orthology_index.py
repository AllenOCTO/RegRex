#!/usr/bin/env python3
"""
Build orthology index and splits for multi-species training.

This script creates the mapping between orthology relationships (from synteny
analysis) and zarr array indices, then creates train/val/test splits that
respect orthology groups.

Usage:
    python scripts/build_orthology_index.py \\
        --zarr-root /scratch/toy_dataset.zarr \\
        --orthology-graph processed/orthology/orthology_graph.pkl \\
        --species human mouse rat \\
        --output-dir /scratch/toy_dataset_index/ \\
        --split-ratios 0.8 0.1 0.1 \\
        --seed 42
"""

import argparse
import pickle
from pathlib import Path

import yaml

from enhancerdesigner.data.orthology import (
    build_orthology_index,
    create_component_splits,
    save_orthology_index,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Build orthology index and create train/val/test splits")
    parser.add_argument(
        "--zarr-root",
        type=Path,
        required=True,
        help="Path to zarr root directory (e.g., toy_dataset.zarr)",
    )
    parser.add_argument(
        "--orthology-graph",
        type=Path,
        required=True,
        help="Path to orthology graph pickle file (from find_conserved_windows.py)",
    )
    parser.add_argument(
        "--species",
        nargs="+",
        required=True,
        help="Species names (must match zarr group names)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for index and splits",
    )
    parser.add_argument(
        "--split-ratios",
        nargs=3,
        type=float,
        default=[0.8, 0.1, 0.1],
        help="Train/val/test split ratios (default: 0.8 0.1 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splits (default: 42)",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        help="Directory containing species coord parquet files (default: zarr_root.parent/tables)",
    )
    parser.add_argument(
        "--min-component-size",
        type=int,
        default=1,
        help="Minimum component size to include in splits (default: 1)",
    )
    parser.add_argument(
        "--skip-within-species-edges",
        action="store_true",
        help="Skip adding edges within species in the orthology graph (default: False)",
    )
    parser.add_argument(
        "--overlap-threshold-percent",
        type=float,
        default=30.0,
        help="Overlap threshold percentage for within-species edges (default: 30.0)",
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Validate inputs
    if not args.zarr_root.exists():
        raise FileNotFoundError(f"Zarr root not found: {args.zarr_root}")

    if not args.orthology_graph.exists():
        raise FileNotFoundError(f"Orthology graph not found: {args.orthology_graph}")

    if not (0 < sum(args.split_ratios) <= 1.0):
        raise ValueError(f"Split ratios must sum to <= 1.0, got {sum(args.split_ratios)}")

    # Load orthology graph
    logger.info("=" * 80)
    logger.info("BUILDING ORTHOLOGY INDEX")
    logger.info("=" * 80)
    logger.info(f"Zarr root: {args.zarr_root}")
    logger.info(f"Orthology graph: {args.orthology_graph}")
    logger.info(f"Species: {', '.join(args.species)}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("")

    with open(args.orthology_graph, "rb") as f:
        graph_data = pickle.load(f)

    # Handle both formats: {'graph': G, ...} or just G
    if isinstance(graph_data, dict) and "graph" in graph_data:
        orthology_graph = graph_data["graph"]
        logger.info(
            f"Loaded orthology graph with {len(orthology_graph.nodes)} nodes, {len(orthology_graph.edges)} edges"
        )
    else:
        orthology_graph = graph_data
        logger.info(
            f"Loaded orthology graph with {len(orthology_graph.nodes)} nodes, {len(orthology_graph.edges)} edges"
        )

    # Build orthology index
    logger.info("")
    orthology_index = build_orthology_index(
        zarr_root=args.zarr_root,
        orthology_graph=orthology_graph,
        species_list=args.species,
        tables_dir=args.tables_dir,
        add_within_species_edges=not args.skip_within_species_edges
        if hasattr(args, "skip_within_species_edges")
        else True,
        overlap_threshold_percent=args.overlap_threshold_percent,
    )

    # Create splits
    logger.info("")
    logger.info("=" * 80)
    logger.info("CREATING SPLITS")
    logger.info("=" * 80)
    splits = create_component_splits(
        orthology_index=orthology_index,
        split_ratios=tuple(args.split_ratios),
        seed=args.seed,
        min_component_size=args.min_component_size,
    )

    # Save outputs
    logger.info("")
    logger.info("=" * 80)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 80)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Save orthology index (without graph to save space)
    index_path = args.output_dir / "orthology_index.pkl"
    save_orthology_index(orthology_index, index_path, save_graph=False)

    # Save splits
    splits_path = args.output_dir / "splits.pkl"
    with open(splits_path, "wb") as f:
        pickle.dump(splits, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved splits to {splits_path}")

    # Save metadata as YAML for easy inspection
    metadata = {
        "zarr_root": str(args.zarr_root),
        "orthology_graph": str(args.orthology_graph),
        "species": args.species,
        "split_ratios": " ".join(map(str, args.split_ratios)),
        "seed": args.seed,
        "min_component_size": args.min_component_size,
        "orthology_stats": orthology_index["metadata"],
        "split_stats": splits["metadata"],
    }

    metadata_path = args.output_dir / "metadata.yaml"
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Saved metadata to {metadata_path}")

    # Print summary
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("Files created:")
    logger.info(f"  - {index_path}")
    logger.info(f"  - {splits_path}")
    logger.info(f"  - {metadata_path}")
    logger.info("")
    logger.info("Split summary:")
    for split_name in ["train", "val", "test"]:
        total = sum(len(indices) for indices in splits[split_name].values())
        logger.info(f"  {split_name}: {total:,} sequences")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
