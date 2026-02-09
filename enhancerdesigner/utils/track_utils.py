"""
Utilities for working with track names and target specifications.

This module provides helper functions to:
- Resolve track names to indices
- Create target vectors from track specifications
- Generate descriptive names for sequence designs
"""

from typing import Any

import torch

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def resolve_track_names_to_indices(
    track_spec: dict[str, float],
    all_track_names: list[str],
    fuzzy_match: bool = True,
) -> tuple[list[int], list[float]]:
    """
    Resolve track names to indices using the model's track names.

    Args:
        track_spec: Dict mapping track names to target signal values
        all_track_names: List of all track names from the model
        fuzzy_match: If True, use partial matching (case-insensitive substring search)

    Returns:
        Tuple of (track_indices, signal_values)

    Raises:
        ValueError: If track name cannot be resolved

    Examples:
        >>> track_spec = {"DNASE:muscle": 4.0, "DNASE:prostate": 2.0}
        >>> indices, values = resolve_track_names_to_indices(
        ...     track_spec,
        ...     all_track_names,
        ...     fuzzy_match=True
        ... )
    """
    track_indices = []
    signal_values = []

    for track_name, signal_value in track_spec.items():
        # Try exact match first
        if track_name in all_track_names:
            idx = all_track_names.index(track_name)
            track_indices.append(idx)
            signal_values.append(signal_value)
            logger.debug(f"Exact match: '{track_name}' -> index {idx}")
            continue

        # Try fuzzy match if enabled
        if fuzzy_match:
            track_name_lower = track_name.lower()
            matches = [
                (i, name)
                for i, name in enumerate(all_track_names)
                if track_name_lower in name.lower()
            ]

            if len(matches) == 1:
                idx, matched_name = matches[0]
                track_indices.append(idx)
                signal_values.append(signal_value)
                logger.info(f"Fuzzy match: '{track_name}' -> '{matched_name}' (index {idx})")
                continue
            elif len(matches) > 1:
                matched_names = [name for _, name in matches]
                raise ValueError(
                    f"Ambiguous track name '{track_name}'. Multiple matches found:\n"
                    + "\n".join(f"  - {name}" for name in matched_names)
                    + f"\nPlease use a more specific name."
                )

        # No match found
        raise ValueError(
            f"Could not resolve track name '{track_name}'. "
            f"Not found in model's {len(all_track_names)} track names. "
            f"Try using fuzzy_match=True or check available track names."
        )

    return track_indices, signal_values


def create_target_vector(
    track_spec: dict[str, float],
    all_track_names: list[str],
    sparsity_mode: str = "ignore",
    default_value: float = 0.0,
    fuzzy_match: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Create target vector from track specifications.

    Args:
        track_spec: Dict mapping track names to target signal values
        all_track_names: List of all track names from the model
        sparsity_mode: How to handle non-specified tracks:
            - "ignore": Don't include non-specified tracks in target (default)
            - "zero": Set non-specified tracks to default_value
            - "penalize": Similar to "zero" but returns info for penalty term
        default_value: Value to use for non-specified tracks in "zero" mode
        fuzzy_match: If True, use partial matching for track names

    Returns:
        Tuple of (target_tensor, metadata):
            - target_tensor: [n_tracks] or [n_selected_tracks] depending on mode
            - metadata: Dict with resolution info and track mapping

    Examples:
        >>> track_spec = {"DNASE:muscle": 4.0, "DNASE:prostate": 2.0}
        >>> target, metadata = create_target_vector(
        ...     track_spec,
        ...     all_track_names,
        ...     sparsity_mode="zero",
        ...     default_value=0.0
        ... )
    """
    # Resolve track names to indices
    track_indices, signal_values = resolve_track_names_to_indices(
        track_spec, all_track_names, fuzzy_match=fuzzy_match
    )

    n_total_tracks = len(all_track_names)

    # Create target vector based on sparsity mode
    if sparsity_mode == "ignore":
        # Only optimize specified tracks
        target = torch.tensor(signal_values, dtype=torch.float32)
        selected_tracks = track_indices
        logger.info(f"Created target for {len(track_indices)} selected tracks (ignore mode)")

    elif sparsity_mode == "zero":
        # Create full target vector with zeros for non-specified tracks
        # Loss function will naturally penalize non-zero predictions for those tracks
        target = torch.full((n_total_tracks,), default_value, dtype=torch.float32)
        for idx, value in zip(track_indices, signal_values, strict=False):
            target[idx] = value
        selected_tracks = list(range(n_total_tracks))
        logger.info(
            f"Created target for all {n_total_tracks} tracks "
            f"({len(track_indices)} specified, {n_total_tracks - len(track_indices)} set to {default_value} for sparsity)"
        )

    else:
        raise ValueError(
            f"Invalid sparsity_mode: '{sparsity_mode}'. "
            f"Must be one of: 'ignore', 'zero'"
        )

    # Create metadata
    metadata = {
        "track_spec": track_spec,
        "track_indices": track_indices,
        "signal_values": signal_values,
        "selected_tracks": selected_tracks,
        "sparsity_mode": sparsity_mode,
        "n_specified_tracks": len(track_indices),
        "n_total_tracks": n_total_tracks,
        "track_names_resolved": [all_track_names[i] for i in track_indices],
    }

    return target, metadata


def generate_sequence_description(
    track_spec: dict[str, float],
    sparsity_mode: str = "ignore",
    track_names_resolved: list[str] | None = None,
    max_tracks_in_name: int = 5,
) -> str:
    """
    Generate a descriptive name for designed sequences.

    Args:
        track_spec: Original track specification
        sparsity_mode: Sparsity mode used
        track_names_resolved: Actual resolved track names (for verification)
        max_tracks_in_name: Maximum number of tracks to include in name

    Returns:
        Descriptive string suitable for FASTA headers or filenames

    Examples:
        >>> desc = generate_sequence_description(
        ...     {"DNASE:muscle": 4.0, "DNASE:prostate": 2.0},
        ...     sparsity_mode="zero"
        ... )
        >>> print(desc)
        'DNASEmuscle_4.0_DNASEprostate_2.0_sparsity_zero'
    """
    # Sanitize track names for filenames (remove special chars)
    def sanitize(name: str) -> str:
        """Remove non-alphanumeric characters except underscore."""
        return "".join(c if c.isalnum() else "_" for c in name).strip("_")

    # Build track portion
    track_parts = []
    for i, (track_name, value) in enumerate(track_spec.items()):
        if i >= max_tracks_in_name:
            track_parts.append(f"and_{len(track_spec) - max_tracks_in_name}_more")
            break

        # Use resolved name if available, otherwise original
        if track_names_resolved and i < len(track_names_resolved):
            track_name = track_names_resolved[i]

        sanitized = sanitize(track_name)
        # Shorten if too long
        if len(sanitized) > 30:
            sanitized = sanitized[:27] + "..."

        track_parts.append(f"{sanitized}_{value}")

    desc = "_".join(track_parts)

    # Add sparsity info if relevant
    if sparsity_mode != "ignore":
        desc += f"_sparsity_{sparsity_mode}"

    return desc


def format_fasta_header(
    seq_id: int,
    track_spec: dict[str, float],
    improvements: torch.Tensor | None = None,
    track_names_resolved: list[str] | None = None,
    sparsity_mode: str = "ignore",
) -> str:
    """
    Format FASTA header with track information in readable format.

    Args:
        seq_id: Sequence identifier (e.g., 1, 2, 3...)
        track_spec: Original track specification
        improvements: Optional tensor of improvements [n_tracks]
        track_names_resolved: Actual resolved track names
        sparsity_mode: Sparsity mode used

    Returns:
        Formatted FASTA header (without leading >)

    Examples:
        >>> header = format_fasta_header(
        ...     1,
        ...     {"DNASE:muscle": 4.0, "DNASE:prostate": 2.0},
        ...     improvements=torch.tensor([1.2, 0.8]),
        ...     sparsity_mode="zero"
        ... )
        >>> print(f">{header}")
        >designed seq 1 | targeted tracks: DNASE:muscle: 4.0, DNASE:prostate: 2.0 & sparsity otherwise
    """
    # Build targeted tracks section with signal values
    target_parts = []
    for i, (track_name, value) in enumerate(track_spec.items()):
        # Use resolved name if available
        if track_names_resolved and i < len(track_names_resolved):
            display_name = track_names_resolved[i]
        else:
            display_name = track_name
        
        target_parts.append(f"{display_name}: {value}")
    
    targets_str = ", ".join(target_parts)
    
    # Build sparsity suffix
    sparsity_suffix = " & sparsity otherwise" if sparsity_mode == "zero" else ""
    
    return f"designed seq {seq_id} | targeted tracks: {targets_str}{sparsity_suffix}"


def list_matching_tracks(
    query: str,
    all_track_names: list[str],
    max_results: int = 20,
) -> list[tuple[int, str]]:
    """
    Find tracks matching a query string (case-insensitive).

    Useful for exploring available tracks.

    Args:
        query: Search string
        all_track_names: List of all track names from model
        max_results: Maximum number of results to return

    Returns:
        List of (index, track_name) tuples

    Examples:
        >>> matches = list_matching_tracks("DNASE", all_track_names)
        >>> for idx, name in matches:
        ...     print(f"{idx}: {name}")
    """
    query_lower = query.lower()
    matches = [
        (i, name)
        for i, name in enumerate(all_track_names)
        if query_lower in name.lower()
    ]

    if len(matches) > max_results:
        logger.warning(
            f"Found {len(matches)} matches for '{query}', showing first {max_results}"
        )
        matches = matches[:max_results]

    return matches
