"""Shared utilities for inference tasks."""

from omegaconf import DictConfig

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _get_method_name(cfg: DictConfig, supported_methods: tuple[str, ...]) -> str:
    """Validate the flat method configuration before loading models or data."""
    method_names = {
        "contributions",
        "embeddings",
        "genomic_region",
        "marginalization",
        "saturation_mutagenesis",
        "seqlets",
    }
    invalid_root_keys = sorted({"task", *method_names} & set(cfg))
    if invalid_root_keys:
        msg = (
            f"Unsupported root configuration keys: {', '.join(invalid_root_keys)}. "
            "Select method=<preset> and put parameters in method.<parameter> "
            "with an explicit method.name."
        )
        logger.error(msg)
        raise ValueError(msg)

    method_cfg = cfg.get("method")
    nested_keys = sorted(method_names & set(method_cfg)) if isinstance(method_cfg, DictConfig) else []
    if nested_keys:
        msg = (
            f"Nested method configuration keys: {', '.join(nested_keys)}. "
            "Move parameters directly to method.<parameter>, not method.<preset>.<parameter>."
        )
        logger.error(msg)
        raise ValueError(msg)
    name = method_cfg.get("name") if isinstance(method_cfg, DictConfig) else None
    if not isinstance(name, str) or not name:
        msg = f"Missing method.name. Select method=<preset>; supported methods: {', '.join(supported_methods)}."
        logger.error(msg)
        raise ValueError(msg)
    if name not in supported_methods:
        msg = f"Unsupported method.name: {name!r}. Select method=<preset>; supported methods: {', '.join(supported_methods)}."
        logger.error(msg)
        raise ValueError(msg)
    return name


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
