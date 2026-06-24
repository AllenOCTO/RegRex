"""Shared utilities for inference tasks."""

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def sanitize_track_name(track_name: str, max_length: int = 100) -> str:
    """Sanitize track name for safe use in filenames.

    Replaces non-alphanumeric characters with underscores and truncates
    to max_length to avoid filesystem path length limitations.

    Args:
        track_name: Original track name (may contain special chars like : / etc.)
        max_length: Maximum length for sanitized name (default: 100).

    Returns:
        Sanitized track name safe for filesystem use.
    """
    sanitized = "".join(c if c.isalnum() else "_" for c in track_name)
    sanitized = "_".join(filter(None, sanitized.split("_")))
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
    return sanitized


def resolve_target_track(
    target_track: int | str | None,
    target_names: list[str] | dict[str, list[str]],
    species: str,
) -> int:
    """Resolve a track name or index to an integer index.

    Args:
        target_track: Track name (str), index (int), or None (defaults to 0).
        target_names: Model target names — list for single-species, dict keyed by
            species for multi-species models.
        species: Species key used when target_names is a dict.

    Returns:
        Integer track index.

    Raises:
        ValueError: If a track name string is given but not found in target_names.
    """
    if target_track is None:
        return 0
    if isinstance(target_track, int):
        return target_track
    names: list[str] = target_names.get(species, []) if isinstance(target_names, dict) else list(target_names)
    if target_track not in names:
        preview = names[:10]
        msg = f"Track name {target_track!r} not found in target_names. Available (first 10): {preview}"
        logger.error(msg)
        raise ValueError(msg)
    return names.index(target_track)


def resolve_species_targets(
    model_target_names: list[str] | dict[str, list[str]],
    species: str | None,
) -> list[str]:
    """Get the list of target names for the given species.

    Args:
        model_target_names: Model's target_names attribute.
        species: Species key or None for single-species models.

    Returns:
        List of target name strings.
    """
    if isinstance(model_target_names, dict):
        sp = species or "human"
        if sp not in model_target_names:
            available = list(model_target_names.keys())
            msg = f"Species '{sp}' not in model target_names. Available: {available}"
            logger.error(msg)
            raise ValueError(msg)
        return model_target_names[sp]
    return list(model_target_names)


def resolve_target_name(
    target_idx: int,
    target_names: list[str] | dict[str, list[str]] | None,
    species: str | None = None,
) -> str:
    """Resolve a target index to its display name.

    Args:
        target_idx: Integer track index.
        target_names: Model target names (list or dict-by-species).
        species: Species key for multi-species models.

    Returns:
        Human-readable target name string, or str(target_idx) if unavailable.
    """
    if target_names is None:
        return str(target_idx)
    if isinstance(target_names, dict):
        sp = species or "human"
        names = target_names.get(sp, [])
    else:
        names = list(target_names)
    if target_idx < len(names):
        return names[target_idx]
    return str(target_idx)
