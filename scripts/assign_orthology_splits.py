#!/usr/bin/env python3
"""
Compute and save orthology-aware splits for multi-species datasets.

This script:
1. Loads orthology graph from EDD outputs
2. Loads zarr coordinate tables
3. Computes component-based train/val/test splits using orthology
4. Saves coords WITH 'split' column to new parquet files
5. Saves metadata for reproducibility

The output files can then be used directly by the datamodule for training.

Usage:
    python scripts/assign_orthology_splits.py \\
        --zarr-root /path/to/dataset.zarr \\
        --orthology-graph /path/to/orthology_graph.pkl \\
        --species Homo_sapiens Macaca_mulatta \\
        --ratios 0.8 0.1 0.1 \\
        --seed 42 \\
        --output-dir /path/to/dataset_splits/

Output:
    dataset_splits/
    ├── metadata.yaml                          # Split parameters for reproducibility
    ├── Homo_sapiens_coords_split.parquet      # Coords with 'split' column
    └── Macaca_mulatta_coords_split.parquet    # Coords with 'split' column
"""

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from enhancerdesigner.data.orthology import build_orthology_index, create_component_splits
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Assign orthology-aware train/val/test splits",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--zarr-root",
        type=Path,
        required=True,
        help="Path to zarr dataset root (e.g., dataset.zarr)",
    )
    parser.add_argument(
        "--orthology-graph",
        type=Path,
        required=True,
        help="Path to orthology graph pickle (from EDD)",
    )
    parser.add_argument(
        "--species",
        nargs="+",
        required=True,
        help="Species names (must match zarr group names)",
    )
    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        default=[0.8, 0.1, 0.1],
        help="Train/val/test split ratios (default: 0.8 0.1 0.1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for split files",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        help="Directory with coord parquet files (default: zarr_root.parent/tables)",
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


def load_orthology_graph(path: Path):
    """Load orthology graph from pickle file.

    Handles both formats:
    - Dict with 'graph' key: {'graph': G, ...}
    - Direct NetworkX graph: G
    """
    with open(path, "rb") as f:
        graph_data = pickle.load(f)

    if isinstance(graph_data, dict) and "graph" in graph_data:
        return graph_data["graph"]
    return graph_data


def assign_splits_to_parquets(
    species_list: list[str],
    splits: dict,
    tables_dir: Path,
    output_dir: Path,
) -> dict:
    """Add 'split' column to each species' coords and save to output_dir.

    Args:
        species_list: List of species names
        splits: Output from create_component_splits
        tables_dir: Directory containing original *_coords.parquet files
        output_dir: Directory to save *_coords_split.parquet files

    Returns:
        Dict with split counts per species
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    for species in species_list:
        # Load original coords
        coords_path = tables_dir / f"{species}_coords.parquet"
        if not coords_path.exists():
            msg = f"Coords file not found: {coords_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        coords = pd.read_parquet(coords_path)
        logger.info(f"[{species}] Loaded {len(coords)} windows from {coords_path}")

        # Add split column
        coords["split"] = None

        for split_name in ["train", "val", "test"]:
            indices = splits[split_name][species]
            coords.loc[indices, "split"] = split_name

        # Check for unassigned windows
        n_unassigned = coords["split"].isna().sum()
        if n_unassigned > 0:
            logger.warning(
                f"[{species}] {n_unassigned}/{len(coords)} windows not in orthology graph (excluded from splits)"
            )
            # Filter out unassigned
            coords = coords.dropna(subset=["split"])

        # Save
        output_path = output_dir / f"{species}_coords_split.parquet"
        coords.to_parquet(output_path, index=False)

        # Log statistics
        split_counts = coords["split"].value_counts().to_dict()
        stats[species] = split_counts

        logger.info(f"[{species}] Saved to {output_path}")
        logger.info(f"  train: {split_counts.get('train', 0):,}")
        logger.info(f"  val:   {split_counts.get('val', 0):,}")
        logger.info(f"  test:  {split_counts.get('test', 0):,}")

    return stats


def save_metadata(
    output_dir: Path,
    args: argparse.Namespace,
    stats: dict,
):
    """Save metadata about the split for reproducibility."""
    metadata = {
        "orthology_graph": str(args.orthology_graph),
        "zarr_root": str(args.zarr_root),
        "species": args.species,
        "split_ratios": args.ratios,
        "seed": args.seed,
        "created_at": datetime.now().isoformat(),
        "n_sequences": {
            "train": {sp: stats[sp].get("train", 0) for sp in args.species},
            "val": {sp: stats[sp].get("val", 0) for sp in args.species},
            "test": {sp: stats[sp].get("test", 0) for sp in args.species},
        },
    }

    metadata_path = output_dir / "metadata.yaml"
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Saved metadata to {metadata_path}")


def main():
    """Main entry point."""
    args = parse_args()

    logger.info("=" * 80)
    logger.info("ASSIGNING ORTHOLOGY-AWARE SPLITS")
    logger.info("=" * 80)
    logger.info(f"Zarr root: {args.zarr_root}")
    logger.info(f"Orthology graph: {args.orthology_graph}")
    logger.info(f"Species: {', '.join(args.species)}")
    logger.info(f"Split ratios: {args.ratios}")
    logger.info(f"Seed: {args.seed}")
    logger.info(f"Output dir: {args.output_dir}")

    # Validate inputs
    if not args.zarr_root.exists():
        msg = f"Zarr root not found: {args.zarr_root}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    if not args.orthology_graph.exists():
        msg = f"Orthology graph not found: {args.orthology_graph}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    # Load orthology graph
    logger.info("Loading orthology graph...")
    graph = load_orthology_graph(args.orthology_graph)
    logger.info(f"Loaded graph: {len(graph.nodes):,} nodes, {len(graph.edges):,} edges")

    # Build orthology index
    logger.info("Building orthology index...")
    tables_dir = args.tables_dir or (args.zarr_root.parent / "tables")

    ortho_idx = build_orthology_index(
        zarr_root=args.zarr_root,
        orthology_graph=graph,
        species_list=args.species,
        tables_dir=tables_dir,
        add_within_species_edges=not args.skip_within_species_edges,
        overlap_threshold_percent=args.overlap_threshold_percent,
    )

    # Create splits
    logger.info("Creating component-based splits...")
    splits = create_component_splits(
        orthology_index=ortho_idx,
        split_ratios=tuple(args.ratios),
        seed=args.seed,
        min_component_size=args.min_component_size,
    )

    # Save splits to parquet files
    logger.info("Saving splits to parquet files...")
    stats = assign_splits_to_parquets(
        species_list=args.species,
        splits=splits,
        tables_dir=tables_dir,
        output_dir=args.output_dir,
    )

    # Save metadata
    save_metadata(args.output_dir, args, stats)

    # Print summary
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("Files created:")
    logger.info(f"  {args.output_dir}/metadata.yaml")
    for species in args.species:
        logger.info(f"  {args.output_dir}/{species}_coords_split.parquet")
    logger.info("Total sequences:")
    for split_name in ["train", "val", "test"]:
        total = sum(stats[sp].get(split_name, 0) for sp in args.species)
        logger.info(f"  {split_name}: {total:,}")
    logger.info("Next step: Configure datamodule to use these splits:")
    logger.info("  split_config:")
    logger.info("    method: orthology")
    logger.info(f"    splits_dir: {args.output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
