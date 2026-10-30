"""Shared species selection, track mapping, and index validation for models."""

from collections.abc import Mapping, Sequence

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def track_names_for_species(
    target_names: Sequence[str] | Mapping[str, Sequence[str]],
    species: str | None = None,
) -> list[str]:
    """Return a copy of the selected names; flat names ignore ``species``."""
    if isinstance(target_names, Mapping):
        if species is None:
            msg = f"species must be specified for multi-species models. Available species: {sorted(target_names)}"
            logger.error(msg)
            raise ValueError(msg)
        if not isinstance(species, str) or species not in target_names:
            msg = f"Species {species!r} not found in model. Available species: {sorted(target_names)}"
            logger.error(msg)
            raise ValueError(msg)
        target_names = target_names[species]
    return list(target_names)


def validate_track_indices(indices: Sequence[int], num_tracks: int) -> list[int]:
    """Validate integer indices and bounds, retaining order and repetitions."""
    if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes)):
        msg = "Track indices must be a sequence of integers."
        logger.error(msg)
        raise TypeError(msg)
    result = list(indices)
    for index in result:
        if isinstance(index, bool) or not isinstance(index, int):
            msg = f"Track indices must contain integers, got {type(index).__name__}."
            logger.error(msg)
            raise TypeError(msg)
        if not 0 <= index < num_tracks:
            msg = (
                f"Track index {index} is out of range for model with "
                f"{num_tracks} output tracks (valid: 0..{num_tracks - 1})."
            )
            logger.error(msg)
            raise IndexError(msg)
    return result


def resolve_track_name(track_name: str, names: Sequence[str], *, fuzzy_match: bool = False) -> int:
    """Map one name, preferring exact matches over optional substring matching.

    Exact duplicate names select their first occurrence. A missing name raises
    ``KeyError``; an ambiguous case-insensitive substring raises ``ValueError``.
    """
    if track_name in names:
        index = names.index(track_name)
        logger.debug(f"Exact match: '{track_name}' -> index {index}")
        return index
    if fuzzy_match:
        query = track_name.lower()
        matches = [(i, name) for i, name in enumerate(names) if query in name.lower()]
        if len(matches) == 1:
            index, matched_name = matches[0]
            logger.info(f"Fuzzy match: '{track_name}' -> '{matched_name}' (index {index})")
            return index
        if len(matches) > 1:
            msg = (
                f"Ambiguous track name '{track_name}'. Multiple matches found:\n"
                + "\n".join(f"  - {name}" for _, name in matches)
                + "\nPlease use a more specific name."
            )
            logger.error(msg)
            raise ValueError(msg)
    msg = f"Unknown track name {track_name!r}; the model's tracks start {list(names[:5])}."
    logger.error(msg)
    raise KeyError(msg)


def resolve_tracks(tracks: str | int | Sequence[str | int], names: Sequence[str]) -> tuple[list[int], list[str]]:
    """Resolve exact names and indices without imposing caller selection policy."""
    if isinstance(tracks, (str, int)):
        requested = [tracks]
    elif isinstance(tracks, Sequence):
        requested = list(tracks)
    else:
        msg = "tracks must be names or integers, or a sequence of names or integers."
        logger.error(msg)
        raise TypeError(msg)
    indices = validate_track_indices(
        [resolve_track_name(track, names) if isinstance(track, str) else track for track in requested],
        len(names),
    )
    return indices, [names[index] for index in indices]
