"""
Orthology index management for multi-species datasets.

This module handles the mapping between orthology relationships (from synteny analysis)
and zarr array indices, enabling train/val/test splits that respect orthology.
"""

import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from regrex.data.table_access import resolve_table
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")

__all__ = [
    "build_orthology_index",
    "create_component_splits",
    "save_orthology_index",
    "load_orthology_index",
    "get_split_indices",
]


def compute_within_species_overlaps(
    coords_df: pd.DataFrame,
    threshold_percent: float = 30.0,
) -> list[tuple[str, str, float]]:
    """
    Compute overlapping windows within a species from coordinate table.

    Only checks consecutive windows on each chromosome (assumes sorted order
    from bedtools makewindows). In this case overlaps can only occur between
    consecutive windows.

    Args:
        coords_df: DataFrame with columns ['chrom', 'start', 'end', 'id']
        threshold_percent: Minimum overlap percentage to include (default: 30.0)

    Returns:
        List of (window_id_1, window_id_2, overlap_percent) tuples
        Only includes pairs where overlap_percent >= threshold_percent

    Examples:
        For windows with 196608 bp size and 98304 bp step (50% overlap):
        Window 1: chr1:0-196608
        Window 2: chr1:98304-294912
        Overlap: 98304 bp (50%)
    """
    overlaps = []

    # Group by chromosome to avoid cross-chromosome comparisons
    for _, group in coords_df.groupby("chrom"):
        # Sort by start position (should already be sorted, but ensure it)
        group = group.sort_values("start").reset_index(drop=True)

        # Check each consecutive pair
        for i in range(len(group) - 1):
            w1 = group.iloc[i]
            w2 = group.iloc[i + 1]

            # Calculate overlap
            overlap_start = max(w1["start"], w2["start"])
            overlap_end = min(w1["end"], w2["end"])
            overlap_bp = max(0, overlap_end - overlap_start)

            if overlap_bp > 0:
                # Calculate overlap as percentage of window size
                window_size = w1["end"] - w1["start"]
                overlap_percent = 100.0 * overlap_bp / window_size

                # Only include if meets threshold
                if overlap_percent >= threshold_percent:
                    overlaps.append((w1["id"], w2["id"], overlap_percent))

    return overlaps


def build_orthology_index(
    zarr_root: str | Path,
    orthology_graph: nx.Graph,
    species_list: list[str],
    tables_dir: str | Path | None = None,
    add_within_species_edges: bool = True,
    overlap_threshold_percent: float = 30.0,
) -> dict:
    """
    Build mapping between orthology graph nodes and zarr array indices.

    Args:
        zarr_root: Path or fsspec URL to zarr root (e.g., toy_dataset.zarr, gs://bucket/x.zarr)
        orthology_graph: NetworkX graph with (species, window_id) nodes
        species_list: List of species names
        tables_dir: Directory of legacy ``<species>_coords.parquet`` files. Default: each
            species' coords table as resolved by :mod:`regrex.data.table_access` (native table
            in the store, or the registered/canonical parquet sidecar).
        add_within_species_edges: If True, add edges for overlapping windows
                                 within each species (default: True)
        overlap_threshold_percent: Minimum overlap % to add edge (default: 30.0)


    Returns:
        Dict with keys:
            - 'graph': Original orthology graph
            - 'node_to_zarr': Maps (species, window_id) → zarr_index
            - 'zarr_to_node': Maps species → {zarr_index → (species, window_id)}
            - 'species': List of species
            - 'metadata': Various statistics
    """
    logger.info(f"Building orthology index for {len(species_list)} species")

    # Load coordinate tables for each species
    species_coords = {}
    for species in species_list:
        coords_ref = resolve_table(zarr_root, species, "coords", tables_dir_override=tables_dir)
        if not coords_ref.exists:
            msg = f"Coords file not found: {coords_ref.location}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        species_coords[species] = coords_ref.read()
        logger.info(f"  {species}: {len(species_coords[species])} windows")

    # Add within-species overlap edges
    if add_within_species_edges:
        logger.info("")
        logger.info(f"Adding within-species overlap edges (threshold ≥{overlap_threshold_percent}%)...")

        for species in species_list:
            coords_df = species_coords[species]

            overlaps = compute_within_species_overlaps(
                coords_df=coords_df,
                threshold_percent=overlap_threshold_percent,
            )

            # Add edges to graph
            for window_id_1, window_id_2, _ in overlaps:
                node1 = (species, window_id_1)
                node2 = (species, window_id_2)
                orthology_graph.add_edge(node1, node2)

            logger.info(f"  {species}: added {len(overlaps):,} overlap edges")

    # Build bidirectional mapping
    node_to_zarr = {}
    zarr_to_node: dict[str, dict[int, tuple[str, int]]] = {sp: {} for sp in species_list}

    mapped_counts = dict.fromkeys(species_list, 0)
    unmapped_counts = dict.fromkeys(species_list, 0)

    for species, coords_df in species_coords.items():
        for idx, row in coords_df.iterrows():
            window_id = row["id"]
            node = (species, window_id)

            # Only map nodes that exist in the orthology graph
            if node in orthology_graph:
                # iterrows() returns Hashable index, but for sequential int indices it's int
                assert isinstance(idx, int), f"Expected int index, got {type(idx)}"
                node_to_zarr[node] = idx
                zarr_to_node[species][idx] = node
                mapped_counts[species] += 1
            else:
                unmapped_counts[species] += 1

    # Log mapping statistics
    logger.info("Orthology mapping statistics:")
    for species in species_list:
        total = len(species_coords[species])
        mapped = mapped_counts[species]
        unmapped = unmapped_counts[species]
        pct = 100 * mapped / total if total > 0 else 0
        logger.info(f"  {species}: {mapped}/{total} ({pct:.1f}%) mapped, {unmapped} unmapped")

    # Compute component statistics
    components = list(nx.connected_components(orthology_graph))
    comp_sizes = [len(c) for c in components]

    # Count by species composition
    composition_counts: dict[tuple[str, ...], int] = {}
    for comp in components:
        species_in_comp = tuple(sorted({s for s, _ in comp}))
        composition_counts[species_in_comp] = composition_counts.get(species_in_comp, 0) + 1

    metadata: dict[str, Any] = {
        "n_components": len(components),
        "component_size_stats": {
            "min": float(min(comp_sizes) if comp_sizes else 0),
            "max": float(max(comp_sizes) if comp_sizes else 0),
            "mean": float(np.mean(comp_sizes) if comp_sizes else 0),
            "median": float(np.median(comp_sizes) if comp_sizes else 0),
        },
        "composition_counts": {"__".join(k): int(v) for k, v in composition_counts.items()},
        "mapped_counts": mapped_counts,
        "unmapped_counts": unmapped_counts,
    }

    logger.info(f"Found {len(components)} orthology groups")
    logger.info(f"  Size range: {metadata['component_size_stats']['min']}-{metadata['component_size_stats']['max']}")
    logger.info(f"  Median size: {metadata['component_size_stats']['median']:.1f}")
    logger.info("Component composition:")
    for comp_species, count in sorted(composition_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {', '.join(comp_species)}: {count} groups")

    return {
        "graph": orthology_graph,
        "node_to_zarr": node_to_zarr,
        "zarr_to_node": zarr_to_node,
        "species": species_list,
        "metadata": metadata,
    }


def create_component_splits(
    orthology_index: dict,
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    min_component_size: int = 1,
) -> dict:
    """
    Create train/val/test splits by splitting connected components.

    Uses a greedy bin-packing approach to assign components to splits
    based on their SIZE, trying to match split_ratios by sequence count.

    Args:
        orthology_index: Output from build_orthology_index
        split_ratios: (train, val, test) ratios
        seed: Random seed for reproducibility
        min_component_size: Minimum component size to include (default: 1)

    Returns:
        dict: Dictionary with keys 'train', 'val', 'test', each mapping to a dict of
            species names to lists of indices (sequence IDs) assigned to that split.
            Example:
                {
                    "train": { "species1": [idx1, idx2, ...], "species2": [...] },
                    "val":   { "species1": [...], "species2": [...] },
                    "test":  { "species1": [...], "species2": [...] }
                }
    """
    rng = np.random.RandomState(seed)
    G = orthology_index["graph"]
    species_list = orthology_index["species"]

    logger.info(f"Creating splits with ratios {split_ratios}, seed={seed}")

    # Get connected components and filter by size
    components = [c for c in nx.connected_components(G) if len(c) >= min_component_size]
    logger.info(f"Found {len(components)} components (min_size={min_component_size})")

    if not components:
        msg = f"No components found with min_size={min_component_size}"
        logger.error(msg)
        raise ValueError(msg)

    # Convert to list of (component, size) tuples
    component_sizes = [(comp, len(comp)) for comp in components]
    total_sequences = sum(size for _, size in component_sizes)

    logger.info(f"Total sequences: {total_sequences}")
    logger.info(
        f"Component size distribution: min={min(s for _, s in component_sizes)}, "
        f"max={max(s for _, s in component_sizes)}, "
        f"median={np.median([s for _, s in component_sizes])}"
    )

    # Shuffle components for randomness
    indices = rng.permutation(len(component_sizes))
    component_sizes = [component_sizes[i] for i in indices]

    # Sort by size (descending) for better bin-packing
    # This helps avoid having one giant component dominate a split
    component_sizes.sort(key=lambda x: x[1], reverse=True)

    # Target sizes for each split
    target_train = total_sequences * split_ratios[0]
    target_val = total_sequences * split_ratios[1]
    target_test = total_sequences * split_ratios[2]

    # Greedy bin-packing: assign each component to the split that's furthest from its target
    train_comps = []
    val_comps = []
    test_comps = []

    train_size = 0
    val_size = 0
    test_size = 0

    for comp, size in component_sizes:
        # Calculate how far each split is from its target (as a ratio)
        train_deficit = (target_train - train_size) / target_train
        val_deficit = (target_val - val_size) / target_val if target_val > 0 else -float("inf")
        test_deficit = (target_test - test_size) / target_test if target_test > 0 else -float("inf")

        # Assign to the split with the largest deficit
        if train_deficit >= val_deficit and train_deficit >= test_deficit:
            train_comps.append(comp)
            train_size += size
        elif val_deficit >= test_deficit:
            val_comps.append(comp)
            val_size += size
        else:
            test_comps.append(comp)
            test_size += size

    logger.info(f"Split into {len(train_comps)} train, {len(val_comps)} val, {len(test_comps)} test components")
    logger.info(
        f"Sequence counts: train={train_size} ({train_size / total_sequences:.1%}), "
        f"val={val_size} ({val_size / total_sequences:.1%}), "
        f"test={test_size} ({test_size / total_sequences:.1%})"
    )

    # Convert components to zarr indices
    def comps_to_indices(comps_list, split_name):
        indices_by_species: dict[str, list[int]] = {sp: [] for sp in species_list}

        for comp in comps_list:
            for node in comp:
                if node in orthology_index["node_to_zarr"]:
                    species, window_id = node
                    zarr_idx = orthology_index["node_to_zarr"][node]
                    indices_by_species[species].append(zarr_idx)

        # Sort and deduplicate (should already be unique, but just in case)
        for sp in indices_by_species:
            indices_by_species[sp] = sorted(set(indices_by_species[sp]))

        # Log statistics
        logger.info(f"{split_name}:")
        for sp in species_list:
            logger.info(f"  {sp}: {len(indices_by_species[sp])} sequences")

        return indices_by_species

    # Build splits
    train_indices = comps_to_indices(train_comps, "train")
    val_indices = comps_to_indices(val_comps, "val")
    test_indices = comps_to_indices(test_comps, "test")

    # Build metadata (NOW we have all the data)
    splits = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
        "metadata": {
            "split_ratios": split_ratios,
            "seed": seed,
            "min_component_size": min_component_size,
            "n_components": {
                "train": len(train_comps),
                "val": len(val_comps),
                "test": len(test_comps),
            },
            "n_sequences": {
                "train": {sp: len(train_indices[sp]) for sp in species_list},
                "val": {sp: len(val_indices[sp]) for sp in species_list},
                "test": {sp: len(test_indices[sp]) for sp in species_list},
            },
        },
    }

    return splits


def save_orthology_index(
    orthology_index: dict,
    output_path: Path,
    save_graph: bool = True,
) -> None:
    """
    Save orthology index to pickle file.

    Args:
        orthology_index: Output from build_orthology_index
        output_path: Path to save pickle file
        save_graph: If False, exclude the graph to reduce file size
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = orthology_index.copy()
    if not save_graph:
        data = {k: v for k, v in data.items() if k != "graph"}

    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"Saved orthology index to {output_path}")


def load_orthology_index(path: Path) -> dict:
    """Load orthology index from pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)


def get_split_indices(
    splits: dict,
    split_name: str,
    species: str | None = None,
) -> dict | list:
    """
    Get indices for a specific split.

    Args:
        splits: Output from create_component_splits
        split_name: One of 'train', 'val', 'test'
        species: If provided, return only indices for this species

    Returns:
        If species is None: dict mapping species → indices
        If species is provided: list of indices for that species
    """
    if split_name not in splits:
        msg = f"Split '{split_name}' not found. Available: {list(splits.keys())}"
        logger.error(msg)
        raise ValueError(msg)

    split_data = splits[split_name]

    if species is None:
        return split_data

    if species not in split_data:
        msg = f"Species '{species}' not found. Available: {list(split_data.keys())}"
        logger.error(msg)
        raise ValueError(msg)

    return split_data[species]
