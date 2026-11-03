#!/usr/bin/env python3
"""
Compute and save orthology-aware splits for multi-species datasets.

This script:
1. Loads orthology graph from enhancer-designer-data outputs
2. Loads each species' registered ``sequences`` annotation
3. Computes component-based train/val/test splits using orthology
4. Writes the split assignment into each species' ``sequences`` annotation as a new variable
   (``--column``, default ``split``), with the split parameters recorded as that variable's
   attrs. Windows outside the orthology graph are ``"unassigned"``.

The dataset's ``sequences`` annotation must already be published (run
scripts/convert_parquet_annotations.py first for a dataset with Parquet annotations). The
updated split column can then be used directly by the datamodule for training.

Usage:
    python scripts/assign_orthology_splits.py \\
        --zarr-root /path/to/dataset.zarr \\
        --orthology-graph /path/to/orthology_graph.pkl \\
        --species Homo_sapiens Macaca_mulatta \\
        --ratios 0.8 0.1 0.1 \\
        --seed 42
"""

import argparse
import collections
import hashlib
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

from regrex.data.preparation.orthology import build_orthology_index, create_component_splits
from regrex.data.storage.annotation_access import set_annotation_variables_many
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import (
    ROLE_SPLIT,
    SPLIT_NAMES,
    UNASSIGNED_SPLIT,
    AnnotationVariable,
    InvalidAnnotationError,
)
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
    parser.add_argument(
        "--column",
        default="split",
        help="Sequence annotation variable to write the split assignment into (default: split). "
        "Use a different name to add a second split scheme alongside an existing one.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing --column variable (default: refuse if it already exists)",
    )
    parser.add_argument(
        "--description",
        default=None,
        help="Description recorded on the split variable (default: auto-generated from "
        "--orthology-graph, --ratios and --seed).",
    )
    return parser.parse_args()


def _decode_orthology_graph(payload: bytes):
    """Decode an orthology graph from exact pickle bytes.

    Handles both formats:
    - Dict with 'graph' key: {'graph': G, ...}
    - Direct NetworkX graph: G
    """
    graph_data = pickle.loads(payload)

    if isinstance(graph_data, dict) and "graph" in graph_data:
        return graph_data["graph"]
    return graph_data


def load_orthology_graph(path: Path):
    """Load an orthology graph from a pickle file."""
    return _decode_orthology_graph(path.read_bytes())


def load_orthology_graph_with_sha256(path: Path):
    """Load and hash the same immutable byte snapshot of an orthology graph file."""
    payload = path.read_bytes()
    return _decode_orthology_graph(payload), hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of the exact graph input bytes used for this split."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_values(n_rows: int, splits: dict, species: str) -> np.ndarray:
    """Per-row split names from ``splits``; windows outside the orthology graph are unassigned."""
    split = np.full(n_rows, UNASSIGNED_SPLIT, dtype=object)
    for split_name in SPLIT_NAMES:
        split[splits[split_name][species]] = split_name
    return split


DEFAULT_SPLIT_DESCRIPTION = "Orthology-aware train/val/test split via connected components in the orthology graph."


def default_description(args: argparse.Namespace) -> str:
    """Auto-generated ``--description`` from the method and its key parameters."""
    return (
        f"Orthology-aware split via connected components in {args.orthology_graph} "
        f"(ratios={tuple(args.ratios)}, min_component_size={args.min_component_size}, seed={args.seed})."
    )


def assign_splits_to_sequences(
    species_list: list[str],
    splits: dict,
    store_path: Path | str,
    *,
    column: str = "split",
    overwrite: bool = False,
    provenance: dict | None = None,
    description: str | None = None,
) -> dict:
    """Write the split assignment into each species' registered ``sequences`` annotation.

    Args:
        species_list: List of species names.
        splits: Output from create_component_splits.
        store_path: Dataset store whose ``sequences`` annotation to update.
        column: AnnotationVariable name to write the split assignment into.
        overwrite: Replace an existing ``column`` variable.
        provenance: Small JSON descriptor recorded as ``column``'s variable attrs.
        description: One line describing the split method; default :data:`DEFAULT_SPLIT_DESCRIPTION`.

    Returns:
        Dict with split counts per species.
    """
    description = description or DEFAULT_SPLIT_DESCRIPTION
    # Check every species before writing any, so a failure cannot leave species on different schemes.
    planned = {}
    sources = {}
    for species in species_list:
        source = resolve(store_path, species, "sequences")
        sequences = source.dataset()
        if column in sequences.data_vars and not overwrite:
            msg = (
                f"[{species}] sequence annotation already has {column!r}; pass --overwrite or choose another --column."
            )
            logger.error(msg)
            raise InvalidAnnotationError(msg)
        planned[species] = _split_values(int(sequences.sizes["sequence"]), splits, species)
        # Path-free content identity: the source generation is deleted once the new one is registered.
        sources[species] = {"species": species, **source.identity()}

    # One publication for all species: a failure leaves every species on its previous scheme.
    set_annotation_variables_many(
        store_path,
        {
            (species, "sequences"): {
                column: AnnotationVariable(
                    split,
                    description=description,
                    role=ROLE_SPLIT,
                    attrs={
                        **dict(provenance or {}),
                        "source_annotation": sources[species],
                        # A split is derived from the coordinates of every participating
                        # species, so each output must retain the complete input identity set.
                        "source_annotations": sources,
                    },
                )
            }
            for species, split in planned.items()
        },
        produced_by="scripts/assign_orthology_splits.py",
        overwrite=overwrite,
    )

    stats = {}
    for species, split in planned.items():
        n_rows = len(split)
        logger.info(f"[{species}] Updated the sequence annotation with split assignments ({column!r})")

        # Check for unassigned windows
        n_unassigned = int((split == UNASSIGNED_SPLIT).sum())
        if n_unassigned > 0:
            logger.warning(f"[{species}] {n_unassigned}/{n_rows} windows not in orthology graph (excluded from splits)")

        # Log statistics
        split_counts = dict(collections.Counter(split.tolist()))
        stats[species] = split_counts

        logger.info(f"  train: {split_counts.get('train', 0):,}")
        logger.info(f"  val:   {split_counts.get('val', 0):,}")
        logger.info(f"  test:  {split_counts.get('test', 0):,}")

    return stats


def split_params(args: argparse.Namespace, *, graph_sha256: str | None = None) -> dict:
    """Parameters that determine the split, for reproducibility."""
    return {
        "method": "orthology_component_split",
        "orthology_graph": str(args.orthology_graph),
        "zarr_root": str(args.zarr_root),
        "species": args.species,
        "split_ratios": args.ratios,
        "seed": args.seed,
        "min_component_size": args.min_component_size,
        "skip_within_species_edges": args.skip_within_species_edges,
        "overlap_threshold_percent": args.overlap_threshold_percent,
        "orthology_graph_sha256": graph_sha256 or file_sha256(args.orthology_graph),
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
    graph, graph_sha256 = load_orthology_graph_with_sha256(args.orthology_graph)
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

    # Update each species' sequence annotation in place. The split parameters are recorded as the
    # written variable's own attrs -- no separate metadata file.
    logger.info(f"Adding split assignments to the sequence annotation (column={args.column!r})...")
    stats = assign_splits_to_sequences(
        species_list=args.species,
        splits=splits,
        store_path=args.zarr_root,
        column=args.column,
        overwrite=args.overwrite,
        provenance=split_params(args, graph_sha256=graph_sha256),
        description=args.description or default_description(args),
    )

    # Print summary
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("Updated sequence annotations:")
    for species in args.species:
        logger.info(f"  {species}: sequence annotation")
    logger.info("Total sequences:")
    for split_name in ["train", "val", "test"]:
        total = sum(stats[sp].get(split_name, 0) for sp in args.species)
        logger.info(f"  {split_name}: {total:,}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
