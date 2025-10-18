"""
Conservation analysis for syntenic genomic windows across species.

This module provides functions to identify conserved genomic windows across
three species using pairwise alignment data.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")

__all__ = [
    "analyze_conserved_windows",
    "find_all_triplets",
    "find_pair_only_relationships",
    "load_bidirectional_map",
]


def load_bidirectional_map(
    base_path: Path, sp_a: str, sp_b: str, threshold: float = 30, suffix: str = "_paired_aligned_bp_best_only.csv"
) -> dict[str, list[str]]:
    """
    Load alignment between two species bidirectionally.

    Reads both A→B and B→A alignment files and merges them into a single
    mapping from species A windows to species B windows.

    Args:
        base_path: Directory containing alignment CSV files
        sp_a: First species name
        sp_b: Second species name
        threshold: Minimum aligned_percent to consider (default: 30)
        suffix: File suffix for alignment files

    Returns:
        Dict mapping source windows (sp_a) to list of target windows (sp_b)
    """
    acc = defaultdict(set)

    # A → B
    f_ab = base_path / f"{sp_a}_to_{sp_b}{suffix}"
    if f_ab.exists():
        df = pd.read_csv(f_ab).query(f"aligned_percent > {threshold}")
        for sa, sb in zip(df["source_window"], df["target_window"], strict=False):
            acc[sa].add(sb)

    # B → A (flipped to A → B orientation)
    f_ba = base_path / f"{sp_b}_to_{sp_a}{suffix}"
    if f_ba.exists():
        df = pd.read_csv(f_ba).query(f"aligned_percent > {threshold}")
        for sb, sa in zip(df["source_window"], df["target_window"], strict=False):
            acc[sa].add(sb)

    return {sa: sorted(sbs) for sa, sbs in acc.items()}


def find_all_triplets(maps: dict[str, dict[str, list[str]]], species_list: list[str]) -> set[tuple[str, str, str]]:
    """
    Find all conserved triplets across three species.

    A triplet (w0, w1, w2) exists when:
    - w0 in species0 aligns to w1 in species1
    - w0 in species0 aligns to w2 in species2
    - w1 in species1 aligns to w2 in species2

    Args:
        maps: Dict of pairwise alignments, keyed by "speciesA__speciesB"
        species_list: List of exactly 3 species names

    Returns:
        Set of tuples (w_s0, w_s1, w_s2) ordered by species alphabetically

    Raises:
        ValueError: If species_list doesn't contain exactly 3 species
    """
    if len(species_list) != 3:
        raise ValueError(f"Expected exactly 3 species, got {len(species_list)}")

    s0, s1, s2 = sorted(species_list)

    # Get the three pairwise maps (already in alphabetical order)
    map_01 = maps.get(f"{s0}__{s1}", {})
    map_02 = maps.get(f"{s0}__{s2}", {})
    map_12 = maps.get(f"{s1}__{s2}", {})

    triplets = set()

    # Strategy: iterate through s0→s1 map and check for triangular relationships
    for w0, ws_1 in map_01.items():
        ws_2_from_w0 = set(map_02.get(w0, []))

        for w1 in ws_1:
            ws_2_from_w1 = set(map_12.get(w1, []))

            # Find common s2 windows (triangular closure)
            common_w2 = ws_2_from_w0 & ws_2_from_w1

            for w2 in common_w2:
                triplets.add((w0, w1, w2))

    return triplets


def find_pair_only_relationships(
    maps: dict[str, dict[str, list[str]]], species_list: list[str], triplets: set[tuple[str, str, str]]
) -> dict[str, list[tuple[str, str]]]:
    """
    Find pairwise relationships that are NOT part of any triplet.

    Args:
        maps: Dict of pairwise alignments
        species_list: List of 3 species names
        triplets: Set of triplets to exclude

    Returns:
        Dict mapping pair keys (e.g., "species0__species1") to list of
        (window_a, window_b) tuples that don't appear in any triplet

    Raises:
        ValueError: If species_list doesn't contain exactly 3 species
    """
    if len(species_list) != 3:
        raise ValueError(f"Expected exactly 3 species, got {len(species_list)}")

    s0, s1, s2 = sorted(species_list)

    # Build a set of all (species_a, window_a, species_b, window_b) pairs in triplets
    # This allows O(1) lookup instead of O(n) iteration through all triplets
    triplet_pairs = set()
    for t in triplets:
        # Add all three pairwise relationships from this triplet
        triplet_pairs.add((s0, t[0], s1, t[1]))
        triplet_pairs.add((s0, t[0], s2, t[2]))
        triplet_pairs.add((s1, t[1], s2, t[2]))

    pairs = defaultdict(set)

    # Check each pairwise map
    pair_keys = [((s0, s1), f"{s0}__{s1}"), ((s0, s2), f"{s0}__{s2}"), ((s1, s2), f"{s1}__{s2}")]

    for (sa, sb), pair_key in pair_keys:
        for wa, wbs in maps.get(pair_key, {}).items():
            for wb in wbs:
                # Only include if this pair is NOT part of a triplet (O(1) lookup)
                if (sa, wa, sb, wb) not in triplet_pairs:
                    pairs[pair_key].add((wa, wb))

    # Convert sets to sorted lists, ensure all keys exist even if empty
    return {pair_key: sorted(pairs[pair_key]) for _, pair_key in pair_keys}


def analyze_conserved_windows(
    base_path: Path,
    species_list: list[str],
    threshold: float = 30,
    suffix: str = "_paired_aligned_bp_best_only.csv",
    verbose: bool = True,
) -> dict:
    """
    Complete analysis: load data, find triplets and pair-only relationships.

    Args:
        base_path: Directory containing alignment CSV files
        species_list: List of exactly 3 species names
        threshold: Minimum aligned_percent to consider (default: 30)
        suffix: File suffix for alignment files
        verbose: Print progress messages (default: True)

    Returns:
        Dict with keys:
            - 'triplets': Sorted list of (w0, w1, w2) tuples
            - 'pairs': Dict mapping pair keys to list of pair tuples
            - 'maps': Raw pairwise alignment maps

    Raises:
        ValueError: If species_list doesn't contain exactly 3 species
    """
    if len(species_list) != 3:
        raise ValueError(f"Expected exactly 3 species, got {len(species_list)}")

    # Load all pairwise maps
    if verbose:
        logger.info("Loading pairwise alignments...")

    maps = {}
    for i, sp_a in enumerate(sorted(species_list)):
        for sp_b in sorted(species_list)[i + 1 :]:
            key = f"{sp_a}__{sp_b}"
            maps[key] = load_bidirectional_map(base_path, sp_a, sp_b, threshold, suffix)
            if verbose:
                logger.info(f"  {key}: {len(maps[key]):,} source windows with alignments")

    # Find triplets
    if verbose:
        logger.info("")
        logger.info("Finding conserved triplets...")

    triplets = find_all_triplets(maps, species_list)
    if verbose:
        logger.info(f"  Found {len(triplets):,} conserved triplets")

    # Find pair-only relationships
    if verbose:
        logger.info("")
        logger.info("Finding pair-only relationships...")

    pairs = find_pair_only_relationships(maps, species_list, triplets)
    if verbose:
        for key, pair_list in sorted(pairs.items()):
            logger.info(f"  {key}: {len(pair_list):,} pairs")

    return {"triplets": sorted(triplets), "pairs": pairs, "maps": maps}
