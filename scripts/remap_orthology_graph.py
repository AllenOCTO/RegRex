#!/usr/bin/env python3
"""
Remap chromosome names in orthology graph to match zarr coordinates.

This is needed when HAL chromosome names differ from FASTA chromosome names
(e.g., marmoset HAL uses "NTIC01000001.1" but FASTA uses "chr1").

Usage:
    python scripts/remap_orthology_graph.py \\
        --input-graph /path/to/orthology_graph.pkl \\
        --mapping-file /path/to/calJac4_hal_to_fasta_mapping.tsv \\
        --species Callithrix_jacchus \\
        --output-graph /path/to/orthology_graph_remapped.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, level="INFO")


def load_chromosome_mapping(mapping_file: Path) -> dict:
    """Load chromosome name mapping from TSV file."""
    logger.info(f"Loading chromosome mapping from: {mapping_file}")

    df = pd.read_csv(mapping_file, sep="\t", header=None, names=["old_name", "new_name"])

    mapping = {}
    for _, row in df.iterrows():
        old_name = str(row["old_name"]).strip()
        new_name = str(row["new_name"]).strip()
        mapping[old_name] = new_name

    logger.info(f"Loaded {len(mapping)} chromosome mappings")
    return mapping


def parse_window_id(window_id: str) -> tuple[str, int, int]:
    """Parse window ID into (chrom, start, end)."""
    parts = window_id.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid window ID format: {window_id}")

    chrom = parts[0]
    start = int(parts[1])
    end = int(parts[2])

    return chrom, start, end


def create_window_id(chrom: str, start: int, end: int) -> str:
    """Create window ID from components."""
    return f"{chrom}_{start}_{end}"


def remap_node(node: tuple, species: str, mapping: dict) -> tuple | None:
    """
    Remap a single node if it belongs to the target species.

    Args:
        node: (species_name, window_id) tuple
        species: Species to remap
        mapping: Chromosome name mapping

    Returns:
        Remapped node or None if chromosome not in mapping
    """
    node_species, window_id = node

    # Only remap target species
    if node_species != species:
        return node

    # Parse window ID
    try:
        chrom, start, end = parse_window_id(window_id)
    except ValueError as e:
        logger.warning(f"Failed to parse window ID: {window_id} - {e}")
        return None

    # Remap chromosome name
    if chrom not in mapping:
        # Try chr/nochr variants
        if chrom.startswith("chr"):
            alt = chrom[3:]
            if alt in mapping:
                new_chrom = mapping[alt]
            else:
                logger.debug(f"Chromosome not in mapping: {chrom}")
                return None
        else:
            alt = f"chr{chrom}"
            if alt in mapping:
                new_chrom = mapping[alt]
            else:
                logger.debug(f"Chromosome not in mapping: {chrom}")
                return None
    else:
        new_chrom = mapping[chrom]

    # Create new window ID
    new_window_id = create_window_id(new_chrom, start, end)

    return (node_species, new_window_id)


def remap_orthology_graph(
    graph: nx.Graph,
    species: str,
    mapping: dict,
) -> tuple[nx.Graph, dict]:
    """
    Remap chromosome names in orthology graph for a specific species.

    Args:
        graph: Input orthology graph
        species: Species to remap (e.g., 'Callithrix_jacchus')
        mapping: Chromosome name mapping dict

    Returns:
        Tuple of (remapped_graph, statistics_dict)
    """
    logger.info("=" * 80)
    logger.info("REMAPPING ORTHOLOGY GRAPH")
    logger.info("=" * 80)
    logger.info(f"Target species: {species}")
    logger.info(f"Input nodes: {len(graph.nodes):,}")
    logger.info(f"Input edges: {len(graph.edges):,}")
    logger.info("")

    # Create new graph
    new_graph = nx.Graph()

    # Track statistics
    stats = {
        "nodes_remapped": 0,
        "nodes_removed": 0,
        "nodes_unchanged": 0,
        "edges_kept": 0,
        "edges_removed": 0,
    }

    # Remap nodes and build node mapping
    node_mapping = {}

    for node in graph.nodes():
        remapped_node = remap_node(node, species, mapping)

        if remapped_node is None:
            stats["nodes_removed"] += 1
            continue

        if remapped_node != node:
            stats["nodes_remapped"] += 1
        else:
            stats["nodes_unchanged"] += 1

        node_mapping[node] = remapped_node

        # Copy node attributes
        new_graph.add_node(remapped_node, **graph.nodes[node])

    # Remap edges
    for u, v in graph.edges():
        # Skip if either node was removed
        if u not in node_mapping or v not in node_mapping:
            stats["edges_removed"] += 1
            continue

        new_u = node_mapping[u]
        new_v = node_mapping[v]

        # Skip self-loops (shouldn't happen but be safe)
        if new_u == new_v:
            stats["edges_removed"] += 1
            logger.warning(f"Self-loop detected: {new_u}")
            continue

        # Copy edge
        new_graph.add_edge(new_u, new_v, **graph[u][v])
        stats["edges_kept"] += 1

    # Log statistics
    logger.info("")
    logger.info("Remapping statistics:")
    logger.info(f"  Nodes remapped:  {stats['nodes_remapped']:,}")
    logger.info(f"  Nodes removed:   {stats['nodes_removed']:,}")
    logger.info(f"  Nodes unchanged: {stats['nodes_unchanged']:,}")
    logger.info(f"  Edges kept:      {stats['edges_kept']:,}")
    logger.info(f"  Edges removed:   {stats['edges_removed']:,}")
    logger.info("")
    logger.info("Output graph:")
    logger.info(f"  Nodes: {len(new_graph.nodes):,}")
    logger.info(f"  Edges: {len(new_graph.edges):,}")

    return new_graph, stats


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Remap chromosome names in orthology graph")
    parser.add_argument(
        "--input-graph",
        type=Path,
        required=True,
        help="Input orthology graph pickle file",
    )
    parser.add_argument(
        "--mapping-file",
        type=Path,
        required=True,
        help="Chromosome mapping TSV file (old_name -> new_name)",
    )
    parser.add_argument(
        "--species",
        type=str,
        required=True,
        help="Species to remap (e.g., Callithrix_jacchus)",
    )
    parser.add_argument(
        "--output-graph",
        type=Path,
        required=True,
        help="Output path for remapped graph",
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Validate inputs
    if not args.input_graph.exists():
        logger.error(f"Input graph not found: {args.input_graph}")
        sys.exit(1)

    if not args.mapping_file.exists():
        logger.error(f"Mapping file not found: {args.mapping_file}")
        sys.exit(1)

    # Load inputs
    logger.info(f"Loading orthology graph from: {args.input_graph}")
    with open(args.input_graph, "rb") as f:
        data = pickle.load(f)

    # Handle both formats: {'graph': G, ...} or just G
    if isinstance(data, dict) and "graph" in data:
        input_graph = data["graph"]
        metadata = {k: v for k, v in data.items() if k != "graph"}
    else:
        input_graph = data
        metadata = {}

    logger.info(f"  Loaded graph with {len(input_graph.nodes):,} nodes")

    # Load mapping
    mapping = load_chromosome_mapping(args.mapping_file)

    # Remap graph
    logger.info("")
    remapped_graph, stats = remap_orthology_graph(
        input_graph,
        args.species,
        mapping,
    )

    # Save output
    logger.info("")
    logger.info("=" * 80)
    logger.info("SAVING REMAPPED GRAPH")
    logger.info("=" * 80)

    args.output_graph.parent.mkdir(parents=True, exist_ok=True)

    # Save with metadata
    output_data = {
        "graph": remapped_graph,
        **metadata,  # Preserve original metadata
        "remapping": {
            "species": args.species,
            "mapping_file": str(args.mapping_file),
            "statistics": stats,
        },
    }

    with open(args.output_graph, "wb") as f:
        pickle.dump(output_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"Saved remapped graph to: {args.output_graph}")
    logger.info("")
    logger.info("✓ Remapping complete!")


if __name__ == "__main__":
    main()
