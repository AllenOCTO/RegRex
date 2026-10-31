"""
Utilities for selecting and managing targets/tracks in interpretability analysis.

Provides flexible ways to specify which model outputs to analyze, including:
- Single target selection
- Multiple target lists
- Range-based selection
- Pattern matching on target descriptions
"""

import re
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


#: Packaged ``targets.txt`` directories, keyed by the model whose published tracks they describe.
TARGETS_DIRS = {"enformer": "enformer_targets", "borzoi": "borzoi_targets"}


def load_target_metadata(species: str = "human", source: str = "enformer") -> pd.DataFrame:
    """
    Load track metadata from a packaged targets file.

    Args:
        species: Species name ('human' or 'mouse')
        source: Which published track set to read, one of :data:`TARGETS_DIRS`. Borzoi's
            table additionally carries the ``clip_soft`` and ``strand_pair`` columns needed
            by :class:`regrex.data.targets.target_transforms.SoftClipParams`.

    Returns:
        The packaged table verbatim; columns depend on ``source``. Enformer:
        ``index, genome, identifier, file, clip, scale, sum_stat, description``. Borzoi has an
        unnamed leading index column and no ``genome``, and adds ``clip_soft``/``strand_pair``:
        ``identifier, file, clip, clip_soft, scale, sum_stat, strand_pair, description``.

    Raises:
        FileNotFoundError: If targets file doesn't exist
        ValueError: If species or source is not recognized

    Examples:
        >>> metadata = load_target_metadata("human")
        >>> # Find K562 tracks
        >>> k562_tracks = metadata[metadata['description'].str.contains('K562', case=False)]
        >>> print(k562_tracks[['index', 'description']].head())
    """
    if species not in ["human", "mouse"]:
        msg = f"Species must be 'human' or 'mouse', got '{species}'"
        logger.error(msg)
        raise ValueError(msg)
    if source not in TARGETS_DIRS:
        msg = f"Source must be one of {sorted(TARGETS_DIRS)}, got '{source}'"
        logger.error(msg)
        raise ValueError(msg)

    # Look for targets file in standard locations
    from importlib.resources import files

    targets_file = Path(str(files("regrex.data") / TARGETS_DIRS[source] / f"targets_{species}.txt"))

    if not targets_file.exists():
        msg = f"Target metadata file not found: {targets_file}\nThis file is needed for pattern-based target selection."
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info(f"Loading target metadata from {targets_file}")
    metadata = pd.read_csv(targets_file, sep="\t")

    logger.info(f"Loaded {len(metadata)} {species} targets")
    return metadata


def resolve_targets(
    targets_cfg: DictConfig,
    model: torch.nn.Module | None = None,
    species: str = "human",
    metadata: pd.DataFrame | None = None,
) -> list[int]:
    """
    Convert target configuration to list of track indices.

    Args:
        targets_cfg: Configuration dict with target selection specification
        model: Optional model instance (for getting num_tracks)
        species: Species for metadata loading (default: 'human')
        metadata: Optional pre-loaded metadata DataFrame

    Returns:
        List of target indices to analyze

    Raises:
        ValueError: If mode is not recognized or configuration is invalid

    Examples:
        >>> from omegaconf import OmegaConf
        >>>
        >>> # Single target
        >>> cfg = OmegaConf.create({'mode': 'single', 'index': 42})
        >>> targets = resolve_targets(cfg)
        >>> # [42]
        >>>
        >>> # List of targets
        >>> cfg = OmegaConf.create({'mode': 'list', 'indices': [0, 5, 10]})
        >>> targets = resolve_targets(cfg)
        >>> # [0, 5, 10]
        >>>
        >>> # Pattern matching
        >>> cfg = OmegaConf.create({'mode': 'pattern', 'patterns': ['DNASE:K562']})
        >>> targets = resolve_targets(cfg, species='human')
        >>> # [12, 145, ...]  (all K562 DNase tracks)
    """
    mode = targets_cfg.get("mode", "single")

    logger.info(f"Resolving targets using mode: {mode}")

    if mode == "single":
        target_idx = targets_cfg.get("index", 0)
        logger.info(f"Selected single target: {target_idx}")
        return [target_idx]

    elif mode == "list":
        indices = targets_cfg.get("indices", [])
        if not indices:
            raise ValueError("mode='list' requires 'indices' list")
        logger.info(f"Selected {len(indices)} targets: {indices[:10]}{'...' if len(indices) > 10 else ''}")
        return list(indices)

    elif mode == "range":
        start = targets_cfg.get("start", 0)
        end = targets_cfg.get("end")
        if end is None:
            raise ValueError("mode='range' requires 'end' parameter")

        step = targets_cfg.get("step", 1)
        indices = list(range(start, end, step))
        logger.info(f"Selected range [{start}:{end}:{step}] = {len(indices)} targets")
        return indices

    elif mode == "pattern":
        # Load metadata if not provided
        if metadata is None:
            metadata = load_target_metadata(species)

        patterns = targets_cfg.get("patterns", [])
        if not patterns:
            raise ValueError("mode='pattern' requires 'patterns' list")

        matched_indices = set()

        for pattern in patterns:
            logger.info(f"Matching pattern: '{pattern}'")
            regex = re.compile(pattern, re.IGNORECASE)

            matches = metadata[metadata["description"].str.contains(regex, na=False)]
            pattern_indices = matches["index"].tolist()

            logger.info(f"  Found {len(pattern_indices)} matches")
            matched_indices.update(pattern_indices)

        result = sorted(matched_indices)
        logger.info(f"Total unique targets matched: {len(result)}")

        if not result:
            logger.warning("No targets matched the patterns!")

        return result

    elif mode == "all":
        max_targets = targets_cfg.get("max_targets", 100)

        # Try to get num_targets from model
        num_targets = None
        if model is not None:
            if hasattr(model, "num_tracks"):
                num_targets = int(model.num_tracks)  # type: ignore[arg-type]
            elif hasattr(model, "output_heads"):
                # For EnformerWrapper
                output_heads: dict[str, int] = model.output_heads  # type: ignore[assignment]
                if len(output_heads) == 1:
                    num_targets = next(iter(output_heads.values()))

        # Fall back to metadata
        if num_targets is None:
            if metadata is None:
                metadata = load_target_metadata(species)
            num_targets = len(metadata)

        if num_targets > max_targets:
            logger.warning(
                f"Model has {num_targets} targets but max_targets={max_targets}. "
                f"Only analyzing first {max_targets}. Increase max_targets to analyze more."
            )
            result = list(range(max_targets))
        else:
            result = list(range(num_targets))

        logger.info(f"Selected all targets: {len(result)} tracks")
        return result

    else:
        raise ValueError(
            f"Unknown target selection mode: '{mode}'. Valid modes: 'single', 'list', 'range', 'pattern', 'all'"
        )


def get_target_info(target_idx: int, species: str = "human", metadata: pd.DataFrame | None = None) -> dict:
    """
    Get information about a specific target.

    Args:
        target_idx: Target index
        species: Species name
        metadata: Optional pre-loaded metadata

    Returns:
        Dictionary with target information

    Examples:
        >>> info = get_target_info(12, species='human')
        >>> print(info['description'])
        'DNASE:GM12878'
    """
    if metadata is None:
        try:
            metadata = load_target_metadata(species)
        except FileNotFoundError:
            return {"index": target_idx, "description": f"Target {target_idx}"}

    if target_idx < 0 or target_idx >= len(metadata):
        return {"index": target_idx, "description": f"Target {target_idx} (out of range)"}

    row = metadata.iloc[target_idx]
    return row.to_dict()


def search_targets(
    query: str,
    species: str = "human",
    case_sensitive: bool = False,
    max_results: int = 50,
) -> pd.DataFrame:
    """
    Search for targets matching a query string.

    Args:
        query: Search query (can be regex)
        species: Species to search in
        case_sensitive: Whether search is case-sensitive
        max_results: Maximum number of results to return

    Returns:
        DataFrame with matching targets

    Examples:
        >>> # Find all K562 tracks
        >>> results = search_targets("K562")
        >>> print(results[['index', 'description']])
        >>>
        >>> # Find DNase hypersensitivity tracks
        >>> results = search_targets("^DNASE:")
        >>> print(f"Found {len(results)} DNase tracks")
    """
    metadata = load_target_metadata(species)

    flags = 0 if case_sensitive else re.IGNORECASE
    regex = re.compile(query, flags)

    matches = metadata[metadata["description"].str.contains(regex, na=False)]

    if len(matches) > max_results:
        logger.info(f"Found {len(matches)} matches, showing first {max_results}")
        matches = matches.head(max_results)

    return matches


def print_target_summary(targets: list[int], species: str = "human", max_display: int = 20) -> None:
    """
    Print a summary of selected targets.

    Args:
        targets: List of target indices
        species: Species name
        max_display: Maximum number of targets to display in detail
    """
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Selected {len(targets)} targets for analysis")
    logger.info(f"{'=' * 60}")

    try:
        metadata = load_target_metadata(species)

        for _i, target_idx in enumerate(targets[:max_display]):
            info = get_target_info(target_idx, species, metadata)
            logger.info(f"  [{target_idx:4d}] {info['description']}")

        if len(targets) > max_display:
            logger.info(f"  ... and {len(targets) - max_display} more")

    except FileNotFoundError:
        logger.info(f"Targets: {targets[:max_display]}")
        if len(targets) > max_display:
            logger.info(f"... and {len(targets) - max_display} more")

    logger.info(f"{'=' * 60}\n")
