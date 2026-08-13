"""Prediction and caching for evaluation.

Runs model inference over dataloader splits using the same batch processing
logic as training (``process_single_batch`` / ``process_multi_batch``) to
ensure identical center-cropping and masking behavior. Predictions from
different species/heads are kept in separate bundles: each carries its own
split, head identity, and ordered target vocabulary.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader

from regrex.evaluation.cache_identity import (
    build_dataset_cache_identity,
    build_prediction_cache_identity,
    finalize_prediction_cache_identity,
)
from regrex.evaluation.prediction_cache import PredBundle, _cache_path, _load_cache, _save_cache, _validate_bundle
from regrex.models.base import BaseModel
from regrex.training.batch_utils import process_multi_batch, process_single_batch
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _collapse_to_scalar(
    tensor: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Average over the bin dimension with masking to produce (N, C).

    Args:
        tensor: ``(N, output_bins, C)`` array.
        mask: ``(N, output_bins, C)`` boolean mask.

    Returns:
        ``(N, C)`` bin-averaged values.
    """
    # Sum valid bins, divide by count
    masked = tensor * mask
    count = mask.sum(axis=1).clip(min=1)  # (N, C)
    return masked.sum(axis=1) / count


def _resolve_head_vocabularies(model: BaseModel, species_list: list[str] | None) -> dict[str | None, list[str]]:
    """Map every evaluated head to its ordered track vocabulary.

    Args:
        model: Loaded model whose ``target_names`` declares the vocabularies.
        species_list: Species requested by the manifest entry, or ``None`` for
            single-head evaluation.

    Returns:
        Ordered mapping from head (``None`` for single-head evaluation) to its
        track names, in ``species_list`` order.

    Raises:
        ValueError: If ``species_list`` is empty, blank, or repeats a species, or
            if the model's vocabulary cannot be attributed to the requested heads
            without guessing.
    """
    target_names = model.target_names

    if species_list is None:
        if isinstance(target_names, dict):
            msg = (
                f"Model declares per-species target vocabularies {sorted(target_names)} but the entry "
                "sets no 'eval_species'; name the head(s) to evaluate so predictions keep their identity."
            )
            logger.error(msg)
            raise ValueError(msg)
        return {None: list(target_names)}

    if not species_list:
        msg = "'eval_species' must name at least one species when it is set."
        logger.error(msg)
        raise ValueError(msg)

    if any(not species.strip() for species in species_list):
        # A blank name would also collide with the empty-string sentinel that marks
        # single-head bundles in the cache.
        msg = f"'eval_species' entries must be non-blank names; got {species_list}."
        logger.error(msg)
        raise ValueError(msg)

    duplicates = sorted({species for species, count in Counter(species_list).items() if count > 1})
    if duplicates:
        msg = f"'eval_species' must list each species once; duplicated: {duplicates}."
        logger.error(msg)
        raise ValueError(msg)

    if isinstance(target_names, dict):
        missing = [species for species in species_list if species not in target_names]
        if missing:
            msg = (
                f"Requested eval_species {missing} have no head in the model; available heads: {sorted(target_names)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        return {species: list(target_names[species]) for species in species_list}

    if len(species_list) > 1:
        msg = (
            f"Model declares a single flat target vocabulary of {len(target_names)} tracks, which cannot be "
            f"attributed to the {len(species_list)} requested eval_species {species_list}."
        )
        logger.error(msg)
        raise ValueError(msg)
    return {species_list[0]: list(target_names)}


def _run_inference(
    model: BaseModel,
    loader: DataLoader,
    device: torch.device,
    heads: list[str | None],
    split: str,
) -> dict[str | None, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run one inference pass, keeping each head's outputs separate.

    Args:
        model: Model to evaluate.
        loader: Deterministic evaluation dataloader.
        device: Device to run inference on.
        heads: Heads to predict for; ``[None]`` selects the single-species path.
        split: Split being evaluated, used for error messages.

    Returns:
        Mapping from head to its ``(preds, targets, mask)`` arrays, each of
        shape ``(N, output_bins, C)`` with ``C`` the width of that head.

    Raises:
        ValueError: If a requested species contributed no batches.
    """
    # Dummy loss for process_*_batch — we discard the loss value.
    # Cannot use nn.Identity() because loss_fn is called as loss_fn(preds, targets).
    dummy_loss = torch.nn.MSELoss()
    collected: dict[str | None, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {head: [] for head in heads}
    single_head = heads == [None]
    species_list = [head for head in heads if head is not None]

    model.eval()
    with torch.no_grad():
        for batch in loader:
            if single_head:
                _, output, target, mask = process_single_batch(batch, model, dummy_loss, device)
                collected[None].append(
                    (output.cpu().float().numpy(), target.cpu().float().numpy(), mask.cpu().float().numpy())
                )
                continue

            _, sp_outputs, sp_targets, sp_masks = process_multi_batch(batch, model, dummy_loss, device, species_list)
            for species in species_list:
                if species not in sp_outputs:
                    continue
                collected[species].append(
                    (
                        sp_outputs[species].cpu().float().numpy(),
                        sp_targets[species].cpu().float().numpy(),
                        sp_masks[species].cpu().float().numpy(),
                    )
                )

    results: dict[str | None, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for head, batches in collected.items():
        if not batches:
            msg = f"Species '{head}' produced no batches in split '{split}'; the dataset provides no data for it."
            logger.error(msg)
            raise ValueError(msg)
        results[head] = (
            np.concatenate([preds for preds, _, _ in batches], axis=0),
            np.concatenate([targets for _, targets, _ in batches], axis=0),
            np.concatenate([mask for _, _, mask in batches], axis=0),
        )
    return results


def _build_bundle(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    split: str,
    species: str | None,
    target_names: Sequence[str],
) -> PredBundle:
    """Assemble and validate a bundle for one head from its concatenated arrays."""
    preds, targets, mask = arrays
    bundle = PredBundle(
        preds=preds,
        targets=targets,
        mask=mask,
        preds_collapsed=_collapse_to_scalar(preds, mask),
        targets_collapsed=_collapse_to_scalar(targets, mask),
        split=split,
        target_names=list(target_names),
        species=species,
    )
    _validate_bundle(bundle)
    return bundle


@dataclass
class _PendingHead:
    """A head that must be predicted because no valid cache was found."""

    cache_file: Path
    identity: dict[str, object]
    fingerprint: str
    target_names: list[str]


def _get_eval_dataloader(datamodule: L.LightningDataModule, split: str) -> DataLoader:
    """Get a dataloader for the given split, forcing eval-safe settings.

    Forces ``shuffle=False, drop_last=False`` to avoid silently dropping samples.

    Args:
        datamodule: Lightning DataModule instance.
        split: One of ``"train"``, ``"val"``, ``"test"``.

    Returns:
        DataLoader configured for deterministic evaluation.

    Raises:
        ValueError: If the split is not recognized.
    """
    if split == "test":
        loader = datamodule.test_dataloader()
    elif split == "val":
        loader = datamodule.val_dataloader()
    elif split == "train":
        loader = datamodule.train_dataloader()
    else:
        logger.error("Unknown split '%s'. Expected one of: train, val, test", split)
        raise ValueError(f"Unknown split '{split}'. Expected one of: train, val, test")

    if loader is None:
        # Distinguish "split disabled by config" (dataset attribute exists and is None
        # after setup, e.g. val_chroms=[]) from "setup() not called" (attribute missing).
        dataset_attr = f"{split}_dataset"
        if hasattr(datamodule, dataset_attr) and getattr(datamodule, dataset_attr) is None:
            logger.error("Split '%s' is disabled by datamodule config (e.g. empty chrom list).", split)
            raise RuntimeError(
                f"Split '{split}' is disabled by datamodule config (e.g. empty chrom list); "
                f"cannot run evaluation on a disabled split."
            )
        logger.error("Datamodule returned None for split '%s' — was setup() called with the right stage?", split)
        raise RuntimeError(
            f"Datamodule returned None for split '{split}'. Ensure setup() is called with the correct stage."
        )

    # Override settings for deterministic evaluation
    # DataLoader doesn't allow direct mutation, so we recreate it
    new_loader = DataLoader(
        dataset=loader.dataset,
        batch_size=loader.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        collate_fn=loader.collate_fn,
        persistent_workers=loader.persistent_workers,
        prefetch_factor=loader.prefetch_factor,
    )
    return new_loader


def predict_and_cache(
    model: BaseModel,
    datamodule: L.LightningDataModule,
    entry_name: str,
    splits: list[str],
    device: torch.device,
    cache_dir: Path,
    species_list: list[str] | None = None,
    use_cache: bool = True,
    *,
    model_reference: str | None = None,
    data_config: Mapping[str, object] | None = None,
) -> list[PredBundle]:
    """Run model predictions on specified splits, caching results per head.

    Uses ``process_single_batch`` / ``process_multi_batch`` from training
    utilities to ensure identical center-cropping and mask construction. Each
    evaluated species/head yields its own bundle and its own cache file, so
    heads of different width — or of equal width but different vocabulary —
    are never combined.

    Args:
        model: Trained model implementing :class:`BaseModel`.
        datamodule: Lightning DataModule with ``setup()`` already called.
        entry_name: Identifier for caching.
        splits: List of splits to predict on.
        device: Device to run inference on.
        cache_dir: Directory for ``.npz`` cache files.
        species_list: Species/heads to evaluate (None for single-head models).
        use_cache: Whether to load from cache if available.
        model_reference: Manifest model reference used to load ``model``.
        data_config: Fully resolved data-module configuration. Cache reuse is
            disabled when omitted because the dataset identity is incomplete.

    Returns:
        One :class:`PredBundle` per (split, head), ordered by ``splits`` and
        then by ``species_list``.

    Raises:
        ValueError: If the requested heads cannot be resolved against the
            model's target vocabulary, or a requested species has no data.
    """
    head_vocabularies = _resolve_head_vocabularies(model, species_list)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: list[PredBundle] = []
    cache_reuse_enabled = use_cache and data_config is not None
    if use_cache and data_config is None:
        logger.warning("Prediction cache reuse disabled because data_config was not provided.")
    base_cache_identity = build_prediction_cache_identity(model, model_reference, data_config or {})

    for split in splits:
        loader = _get_eval_dataloader(datamodule, split)
        dataset_identity = build_dataset_cache_identity(loader.dataset)

        split_bundles: dict[str | None, PredBundle] = {}
        pending: dict[str | None, _PendingHead] = {}
        for species, target_names in head_vocabularies.items():
            cache_file = _cache_path(cache_dir, entry_name, split, species)
            cache_identity, cache_fingerprint = finalize_prediction_cache_identity(
                base_cache_identity,
                split,
                dataset_identity,
                species,
                target_names,
            )
            if cache_reuse_enabled and cache_file.exists():
                cached_bundle = _load_cache(cache_file, cache_fingerprint, split, species, target_names)
                if cached_bundle is not None:
                    split_bundles[species] = cached_bundle
                    continue
            pending[species] = _PendingHead(cache_file, cache_identity, cache_fingerprint, target_names)

        if pending:
            logger.info(
                "Running predictions for entry='%s', split='%s', heads=%s",
                entry_name,
                split,
                list(pending),
            )
            predictions = _run_inference(model, loader, device, list(pending), split)
            for species, head in pending.items():
                bundle = _build_bundle(predictions[species], split, species, head.target_names)
                logger.info(
                    "Predictions complete for head %r: %d samples, shape %s",
                    species,
                    bundle.preds.shape[0],
                    bundle.preds.shape,
                )
                _save_cache(head.cache_file, bundle, head.identity, head.fingerprint)
                logger.info("Cached predictions to: %s", head.cache_file)
                split_bundles[species] = bundle

        results.extend(split_bundles[species] for species in head_vocabularies)

    return results
