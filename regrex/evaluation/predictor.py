"""Prediction and caching for evaluation.

Runs model inference over dataloader splits using the same batch processing
logic as training (``process_single_batch`` / ``process_multi_batch``) to
ensure identical center-cropping and masking behavior.
"""

from collections.abc import Mapping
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
from regrex.evaluation.prediction_cache import PredBundle, _cache_path, _load_cache, _save_cache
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
) -> dict[str, PredBundle]:
    """Run model predictions on specified splits, caching results.

    Uses ``process_single_batch`` / ``process_multi_batch`` from training
    utilities to ensure identical center-cropping and mask construction.

    Args:
        model: Trained model implementing :class:`BaseModel`.
        datamodule: Lightning DataModule with ``setup()`` already called.
        entry_name: Identifier for caching.
        splits: List of splits to predict on.
        device: Device to run inference on.
        cache_dir: Directory for ``.npz`` cache files.
        species_list: Species list for multi-species models (None for single).
        use_cache: Whether to load from cache if available.
        model_reference: Manifest model reference used to load ``model``.
        data_config: Fully resolved data-module configuration. Cache reuse is
            disabled when omitted because the dataset identity is incomplete.

    Returns:
        Dict mapping split name to :class:`PredBundle`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, PredBundle] = {}
    cache_reuse_enabled = use_cache and data_config is not None
    if use_cache and data_config is None:
        logger.warning("Prediction cache reuse disabled because data_config was not provided.")
    base_cache_identity = build_prediction_cache_identity(model, model_reference, data_config or {})

    # Dummy loss for process_*_batch — we discard the loss value.
    # Cannot use nn.Identity() because loss_fn is called as loss_fn(preds, targets).
    dummy_loss = torch.nn.MSELoss()

    for split in splits:
        cache_file = _cache_path(cache_dir, entry_name, split)
        loader = _get_eval_dataloader(datamodule, split)
        cache_identity, cache_fingerprint = finalize_prediction_cache_identity(
            base_cache_identity,
            split,
            build_dataset_cache_identity(loader.dataset),
            species_list,
        )

        # Try loading from cache
        if cache_reuse_enabled and cache_file.exists():
            cached_bundle = _load_cache(cache_file, cache_fingerprint)
            if cached_bundle is not None:
                results[split] = cached_bundle
                continue

        logger.info("Running predictions for entry='%s', split='%s'", entry_name, split)

        all_preds = []
        all_targets = []
        all_masks = []

        model.eval()
        with torch.no_grad():
            for batch in loader:
                if species_list is not None:
                    # Multi-species path
                    _, sp_outputs, sp_targets, sp_masks = process_multi_batch(
                        batch, model, dummy_loss, device, species_list
                    )
                    # Concatenate species outputs for now (stage 1 = same-species eval)
                    for sp in species_list:
                        if sp in sp_outputs:
                            all_preds.append(sp_outputs[sp].cpu().float().numpy())
                            all_targets.append(sp_targets[sp].cpu().float().numpy())
                            all_masks.append(sp_masks[sp].cpu().float().numpy())
                else:
                    # Single-species path
                    _, batch_output, batch_target, batch_mask = process_single_batch(batch, model, dummy_loss, device)
                    all_preds.append(batch_output.cpu().float().numpy())
                    all_targets.append(batch_target.cpu().float().numpy())
                    all_masks.append(batch_mask.cpu().float().numpy())

        preds = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        mask = np.concatenate(all_masks, axis=0)

        preds_collapsed = _collapse_to_scalar(preds, mask)
        targets_collapsed = _collapse_to_scalar(targets, mask)

        logger.info(
            "Predictions complete: %d samples, shape %s",
            preds.shape[0],
            preds.shape,
        )

        # Save to cache
        bundle = PredBundle(
            preds=preds,
            targets=targets,
            mask=mask,
            preds_collapsed=preds_collapsed,
            targets_collapsed=targets_collapsed,
        )
        _save_cache(cache_file, bundle, cache_identity, cache_fingerprint)
        logger.info("Cached predictions to: %s", cache_file)

        results[split] = bundle

    return results
