"""Persistence for evaluation prediction caches."""

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from regrex.evaluation.cache_identity import serialize_cache_metadata
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class PredBundle:
    """Container for prediction results of one split and one model head.

    Predictions from different species/heads are never combined: each head owns
    a bundle whose ``target_names`` names its ``C`` tracks in output order.

    Attributes:
        preds: Full predictions (N, output_bins, C) in native model output shape.
        targets: Full targets (N, output_bins, C) center-cropped to match output.
        mask: Validity mask (N, output_bins, C) from sequence padding.
        preds_collapsed: Bin-averaged predictions (N, C) for scalar metrics.
        targets_collapsed: Bin-averaged targets (N, C) for scalar metrics.
        split: Split these predictions were produced on.
        target_names: Ordered track vocabulary, one name per track (length C).
        species: Species/head identity, ``None`` for single-head evaluation.
    """

    preds: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    preds_collapsed: np.ndarray
    targets_collapsed: np.ndarray
    split: str = ""
    target_names: list[str] = field(default_factory=list)
    species: str | None = None


def _cache_path(cache_dir: Path, entry_name: str, split: str, species: str | None = None) -> Path:
    """Construct a cache file path for an evaluation entry, split, and head."""
    if species is None:
        return cache_dir / f"{entry_name}__{split}.npz"
    return cache_dir / f"{entry_name}__{split}__{species}.npz"


def _validate_bundle(bundle: PredBundle) -> None:
    """Validate array shape and target-vocabulary contracts.

    Raises:
        ValueError: If the arrays disagree on shape, or the ordered target
            vocabulary does not name exactly one track per output channel.
    """
    if bundle.preds.ndim != 3:
        msg = f"cached predictions must have shape (N, output_bins, C), got {bundle.preds.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if bundle.targets.shape != bundle.preds.shape or bundle.mask.shape != bundle.preds.shape:
        msg = (
            "cached predictions, targets, and mask must have identical "
            f"(N, output_bins, C) shapes, got {bundle.preds.shape}, "
            f"{bundle.targets.shape}, and {bundle.mask.shape}"
        )
        logger.error(msg)
        raise ValueError(msg)
    collapsed_shape = (bundle.preds.shape[0], bundle.preds.shape[2])
    if bundle.preds_collapsed.shape != collapsed_shape or bundle.targets_collapsed.shape != collapsed_shape:
        msg = (
            "cached collapsed arrays must have shape "
            f"(N, C)={collapsed_shape}, got {bundle.preds_collapsed.shape} "
            f"and {bundle.targets_collapsed.shape}"
        )
        logger.error(msg)
        raise ValueError(msg)
    if len(bundle.target_names) != bundle.preds.shape[2]:
        msg = (
            "target vocabulary must name every predicted track, got "
            f"{len(bundle.target_names)} names for C={bundle.preds.shape[2]} "
            f"(split '{bundle.split}', species {bundle.species!r})"
        )
        logger.error(msg)
        raise ValueError(msg)


def _encode_species(species: str | None) -> str:
    """Encode head identity for NPZ storage; the empty string means single-head."""
    return "" if species is None else species


def _decode_species(stored: str) -> str | None:
    """Invert :func:`_encode_species`."""
    return stored or None


def _load_cache(
    cache_file: Path,
    expected_fingerprint: str,
    split: str,
    species: str | None,
    target_names: list[str],
) -> PredBundle | None:
    """Load a cache only when identity, metadata, and array contracts match.

    Args:
        cache_file: Path to the cached ``.npz``.
        expected_fingerprint: Identity digest the cache must carry.
        split: Split the caller is evaluating.
        species: Head the caller is evaluating (``None`` for single-head).
        target_names: Ordered track vocabulary the caller expects.

    Returns:
        The cached bundle, or ``None`` when the cache is stale, unreadable, or
        carries a different (split, species, vocabulary) identity.
    """
    try:
        with np.load(str(cache_file), allow_pickle=False) as data:
            metadata_raw = data["cache_metadata"].item()
            if not isinstance(metadata_raw, str):
                msg = f"cache_metadata in {cache_file} is not a JSON string"
                logger.error(msg)
                raise ValueError(msg)
            metadata = json.loads(metadata_raw)
            if not isinstance(metadata, dict):
                msg = f"cache_metadata in {cache_file} must contain a JSON object"
                logger.error(msg)
                raise ValueError(msg)
            if metadata.get("fingerprint") != expected_fingerprint:
                logger.info("Cache identity mismatch; recomputing predictions: %s", cache_file)
                return None
            bundle = PredBundle(
                preds=data["preds"],
                targets=data["targets"],
                mask=data["mask"],
                preds_collapsed=data["preds_collapsed"],
                targets_collapsed=data["targets_collapsed"],
                split=str(data["split"].item()),
                target_names=[str(name) for name in data["target_names"]],
                species=_decode_species(str(data["species"].item())),
            )
        _validate_bundle(bundle)
        cached_identity = (bundle.split, bundle.species, bundle.target_names)
        if cached_identity != (split, species, target_names):
            msg = (
                f"cached bundle in {cache_file} carries identity {cached_identity} "
                f"but ({split!r}, {species!r}, {len(target_names)} target names) was requested"
            )
            logger.error(msg)
            raise ValueError(msg)
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring invalid or legacy prediction cache %s: %s", cache_file, exc)
        return None
    logger.info("Loading cached predictions: %s", cache_file)
    return bundle


def _save_cache(
    cache_file: Path,
    bundle: PredBundle,
    cache_identity: Mapping[str, object],
    fingerprint: str,
) -> None:
    """Atomically save a prediction bundle with its cache identity."""
    metadata = serialize_cache_metadata(cache_identity, fingerprint)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_file.parent,
            prefix=f".{cache_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(
                handle,
                preds=bundle.preds,
                targets=bundle.targets,
                mask=bundle.mask,
                preds_collapsed=bundle.preds_collapsed,
                targets_collapsed=bundle.targets_collapsed,
                split=np.array(bundle.split),
                target_names=np.array(bundle.target_names, dtype=np.str_),
                species=np.array(_encode_species(bundle.species)),
                cache_metadata=np.array(metadata),
            )
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(cache_file)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
