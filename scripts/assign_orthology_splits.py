#!/usr/bin/env python3
"""
Compute and save orthology-aware splits for multi-species datasets.

This script:
1. Loads orthology graph from enhancer-designer-data outputs
2. Loads each species' registered native coords table
3. Computes component-based train/val/test splits using orthology
4. Adds the 'split' column to each species' native coords table, rewritten in place and
   re-registered (so integrity checks and cache identities follow the change), with the split
   parameters recorded in the table's own provenance attr

The dataset's coords tables must already be native (see scripts/migrate_dataset_tables.py for a
dataset built before native tables existed). The updated coords can then be used directly by the
datamodule for training.

Usage:
    python scripts/assign_orthology_splits.py \\
        --zarr-root /path/to/dataset.zarr \\
        --orthology-graph /path/to/orthology_graph.pkl \\
        --species Homo_sapiens Macaca_mulatta \\
        --ratios 0.8 0.1 0.1 \\
        --seed 42
"""

import argparse
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd

from regrex.data.orthology import build_orthology_index, create_component_splits
from regrex.data.table_access import update_table
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import path_exists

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
        # Not type=Path: pathlib mangles fsspec URLs ("gs://b/x" -> "gs:/b/x"), and the store
        # this points at is read through the remote-aware table layer, which accepts a str.
        required=True,
        help="Path (or gs:// URL) to zarr dataset root (e.g., dataset.zarr)",
    )
    parser.add_argument(
        "--orthology-graph",
        type=Path,
        required=True,
        help="Path to orthology graph pickle (from enhancer-designer-data)",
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


def _with_split_columns(coords: pd.DataFrame, splits: dict, species: str) -> pd.DataFrame:
    """Return ``coords`` with 'split' and 'in_orthology_graph' columns from ``splits``."""
    coords = coords.copy()
    coords["split"] = None
    # Mark which windows are in the orthology graph
    coords["in_orthology_graph"] = False
    for split_name in ["train", "val", "test"]:
        indices = splits[split_name][species]
        coords.loc[indices, "split"] = split_name
        coords.loc[indices, "in_orthology_graph"] = True
    return coords


def assign_splits_to_coords_tables(
    species_list: list[str],
    splits: dict,
    store_path: Path | str,
    provenance: dict | None = None,
) -> dict:
    """Add 'split' column to each species' registered native coords table, in place.

    Args:
        species_list: List of species names
        splits: Output from create_component_splits
        store_path: Dataset store whose coords tables to update.
        provenance: Small JSON descriptor kept beside the native table.

    Returns:
        Dict with split counts per species
    """
    stats = {}

    for species in species_list:
        coords = update_table(
            store_path,
            species,
            "coords",
            lambda frame, sp=species: _with_split_columns(frame, splits, sp),
            produced_by="scripts/assign_orthology_splits.py",
            provenance=provenance,
        )
        logger.info(f"[{species}] Updated the dataset's coords table with split assignments")

        # Check for unassigned windows
        n_unassigned = coords["split"].isna().sum()
        if n_unassigned > 0:
            logger.warning(
                f"[{species}] {n_unassigned}/{len(coords)} windows not in orthology graph (excluded from splits)"
            )

        # Log statistics
        split_counts = coords["split"].value_counts().to_dict()
        stats[species] = split_counts

        logger.info(f"  train: {split_counts.get('train', 0):,}")
        logger.info(f"  val:   {split_counts.get('val', 0):,}")
        logger.info(f"  test:  {split_counts.get('test', 0):,}")

    return stats


def split_params(args: argparse.Namespace) -> dict:
    """Parameters that determine the split, for reproducibility."""
    return {
        "orthology_graph": str(args.orthology_graph),
        "zarr_root": str(args.zarr_root),
        "species": args.species,
        "split_ratios": args.ratios,
        "seed": args.seed,
        "created_at": datetime.now().isoformat(),
    }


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

    # Validate inputs
    if not path_exists(args.zarr_root):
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
    ortho_idx = build_orthology_index(
        zarr_root=args.zarr_root,
        orthology_graph=graph,
        species_list=args.species,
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

    # Update each species' registered native coords table in place. The split parameters are
    # recorded in the table's own provenance attr -- no separate metadata file.
    logger.info("Adding split assignments to the coords tables...")
    stats = assign_splits_to_coords_tables(
        species_list=args.species,
        splits=splits,
        store_path=args.zarr_root,
        provenance={"orthology_split": split_params(args)},
    )

    # Print summary
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("Updated coords tables:")
    for species in args.species:
        logger.info(f"  {species}: dataset table")
    logger.info("Total sequences:")
    for split_name in ["train", "val", "test"]:
        total = sum(stats[sp].get(split_name, 0) for sp in args.species)
        logger.info(f"  {split_name}: {total:,}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
