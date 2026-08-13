"""Prediction and caching for evaluation.

Runs model inference over dataloader splits using the same batch processing
logic as training (``process_single_batch`` / ``process_multi_batch``) to
ensure identical center-cropping and masking behavior. Predictions from
different species/heads are kept in separate bundles: each carries its own
split, head identity, and ordered target vocabulary.
"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import overload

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


class PredictionBundles(Sequence[PredBundle]):
    """Ordered prediction bundles with unambiguous identity-based lookup.

    Integer and slice indexing expose the ordered ``(split, species)`` bundles.
    ``(split, species)`` keys select an exact bundle. A split string retains the
    historical ``dict[split]`` lookup when that split has exactly one bundle;
    multi-head splits must use an exact key or :meth:`for_split`.

    Args:
        bundles: Prediction bundles ordered by requested split and species.

    Raises:
        ValueError: If two bundles carry the same ``(split, species)`` identity.
    """

    def __init__(self, bundles: Sequence[PredBundle]) -> None:
        self._bundles = tuple(bundles)
        identities = [(bundle.split, bundle.species) for bundle in self._bundles]
        duplicates = sorted(
            {identity for identity, count in Counter(identities).items() if count > 1},
            key=lambda identity: (identity[0], identity[1] or ""),
        )
        if duplicates:
            msg = f"Prediction bundles must have unique (split, species) identities; duplicated: {duplicates}."
            logger.error(msg)
            raise ValueError(msg)

    def __len__(self) -> int:
        """Return the number of ``(split, species)`` bundles."""
        return len(self._bundles)

    def __iter__(self) -> Iterator[PredBundle]:
        """Iterate over bundles in requested split and species order."""
        return iter(self._bundles)

    @overload
    def __getitem__(self, key: int) -> PredBundle: ...

    @overload
    def __getitem__(self, key: slice) -> tuple[PredBundle, ...]: ...

    @overload
    def __getitem__(self, key: str | tuple[str, str | None]) -> PredBundle: ...

    def __getitem__(
        self,
        key: int | slice | str | tuple[str, str | None],
    ) -> PredBundle | tuple[PredBundle, ...]:
        """Select by position, legacy split key, or exact identity."""
        if isinstance(key, int | slice):
            return self._bundles[key]
        if isinstance(key, tuple):
            split, species = key
            for bundle in self._bundles:
                if (bundle.split, bundle.species) == (split, species):
                    return bundle
            raise KeyError(key)

        matches = self.for_split(key)
        if not matches:
            raise KeyError(key)
        if len(matches) > 1:
            msg = (
                f"Split {key!r} has {len(matches)} species/head bundles; "
                "select one with bundles[(split, species)] or use bundles.for_split(split)."
            )
            logger.error(msg)
            raise ValueError(msg)
        return matches[0]

    def __contains__(self, item: object) -> bool:
        """Support historical split membership and normal bundle membership."""
        if isinstance(item, str):
            return any(bundle.split == item for bundle in self._bundles)
        return item in self._bundles

    def for_split(self, split: str) -> tuple[PredBundle, ...]:
        """Return every species/head bundle for ``split`` in evaluation order."""
        return tuple(bundle for bundle in self._bundles if bundle.split == split)

    def get(self, split: str, default: PredBundle | None = None) -> PredBundle | None:
        """Return a unique split bundle or ``default`` when the split is absent.

        Raises:
            ValueError: If the split has more than one species/head bundle.
        """
        try:
            return self[split]
        except KeyError:
            return default

    def keys(self) -> tuple[str, ...]:
        """Return legacy split keys when every split identifies one bundle."""
        self._require_unique_splits()
        return tuple(bundle.split for bundle in self._bundles)

    def values(self) -> tuple[PredBundle, ...]:
        """Return bundles in evaluation order, matching historical dict values."""
        self._require_unique_splits()
        return self._bundles

    def items(self) -> tuple[tuple[str, PredBundle], ...]:
        """Return legacy split/bundle pairs when split lookup is unambiguous."""
        self._require_unique_splits()
        return tuple((bundle.split, bundle) for bundle in self._bundles)

    def _require_unique_splits(self) -> None:
        """Reject mapping-style views that would discard species identity."""
        counts = Counter(bundle.split for bundle in self._bundles)
        ambiguous = sorted(split for split, count in counts.items() if count > 1)
        if ambiguous:
            msg = (
                "Mapping-style access requires one bundle per split; "
                f"multi-head splits are ambiguous: {ambiguous}. Iterate over bundles or use for_split()."
            )
            logger.error(msg)
            raise ValueError(msg)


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


@dataclass(frozen=True)
class _PredictionRoute:
    """Connect one dataset species to one model output head.

    ``species`` identifies the nested dataset batch and the result bundle.
    ``model_head`` selects a named output when ``model.forward`` returns a
    mapping. Keeping them separate allows future cross-species routing without
    changing prediction or caching orchestration.
    """

    species: str | None
    model_head: str | None
    target_names: tuple[str, ...]


def _resolve_prediction_routes(model: BaseModel, species_list: list[str] | None) -> list[_PredictionRoute]:
    """Resolve dataset species, model heads, and ordered track vocabularies.

    Args:
        model: Loaded model whose ``target_names`` declares the vocabularies.
        species_list: Species requested by the manifest entry, or ``None`` for
            single-head evaluation.

    Returns:
        Routes in ``species_list`` order, or one identity-free route for a flat
        single-species evaluation.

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
        return [_PredictionRoute(species=None, model_head=None, target_names=tuple(target_names))]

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
        return [
            _PredictionRoute(species=species, model_head=species, target_names=tuple(target_names[species]))
            for species in species_list
        ]

    if len(species_list) > 1:
        msg = (
            f"Model declares a single flat target vocabulary of {len(target_names)} tracks, which cannot be "
            f"attributed to the {len(species_list)} requested eval_species {species_list}."
        )
        logger.error(msg)
        raise ValueError(msg)
    species = species_list[0]
    return [_PredictionRoute(species=species, model_head=species, target_names=tuple(target_names))]


class _HeadSelectingModel(torch.nn.Module):
    """Expose one tensor output from a tensor- or mapping-returning model."""

    def __init__(self, model: BaseModel, model_head: str | None) -> None:
        super().__init__()
        self.model = model
        self.model_head = model_head

    @property
    def consumes_content_mask(self) -> bool:
        """Mirror whether the wrapped model consumes a sequence content mask."""
        return self.model.consumes_content_mask

    @property
    def bin_size(self) -> int:
        """Mirror the wrapped model's output bin size."""
        return self.model.bin_size

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run the wrapped model and select ``model_head`` from mapping outputs."""
        if content_mask is None:
            output = self.model(x)
        else:
            output = self.model(x, content_mask=content_mask)

        if not isinstance(output, Mapping):
            return output
        if self.model_head is None or self.model_head not in output:
            msg = f"Model output has heads {sorted(output)} but head {self.model_head!r} was requested."
            logger.error(msg)
            raise ValueError(msg)
        return output[self.model_head]


def _select_species_batch(
    batch: object,
    species: str | None,
    split: str,
) -> dict[str, torch.Tensor]:
    """Select a flat model batch from flat or species-keyed loader output."""
    if species is None:
        if not isinstance(batch, dict):
            msg = f"Split {split!r} produced {type(batch).__name__}, expected a batch dictionary."
            logger.error(msg)
            raise ValueError(msg)
        return batch

    if not isinstance(batch, Mapping) or species not in batch:
        msg = f"Species {species!r} produced no batch in split {split!r}; the dataset provides no data for it."
        logger.error(msg)
        raise ValueError(msg)
    species_batch = batch[species]
    if not isinstance(species_batch, dict):
        msg = f"Species {species!r} batch must be a dictionary, got {type(species_batch).__name__}."
        logger.error(msg)
        raise ValueError(msg)
    return species_batch


def _run_inference(
    model: BaseModel,
    loader: DataLoader,
    device: torch.device,
    routes: list[_PredictionRoute],
    split: str,
) -> dict[str | None, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run one inference pass, keeping each head's outputs separate.

    Args:
        model: Model to evaluate.
        loader: Deterministic evaluation dataloader.
        device: Device to run inference on.
        routes: Dataset-species and model-head routes to predict.
        split: Split being evaluated, used for error messages.

    Returns:
        Mapping from species to its ``(preds, targets, mask)`` arrays, each
        of shape ``(N, output_bins, C)`` with ``C`` the width of that head.

    Raises:
        ValueError: If a requested species contributed no batches.
    """
    # Dummy loss for process_*_batch — we discard the loss value.
    # Cannot use nn.Identity() because loss_fn is called as loss_fn(preds, targets).
    dummy_loss = torch.nn.MSELoss()
    collected: dict[str | None, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        route.species: [] for route in routes
    }
    can_process_together = len(routes) > 1 and all(
        route.species is not None and route.species == route.model_head for route in routes
    )
    routed_models = (
        {}
        if can_process_together
        else {route.species: _HeadSelectingModel(model, route.model_head) for route in routes}
    )

    model.eval()
    with torch.no_grad():
        for batch in loader:
            if not can_process_together:
                for route in routes:
                    selected_batch = _select_species_batch(batch, route.species, split)
                    routed_model = routed_models[route.species]
                    _, output, target, mask = process_single_batch(selected_batch, routed_model, dummy_loss, device)
                    collected[route.species].append(
                        (output.cpu().float().numpy(), target.cpu().float().numpy(), mask.cpu().float().numpy())
                    )
                continue

            species_list = [route.species for route in routes if route.species is not None]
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
    for species, batches in collected.items():
        if not batches:
            msg = f"Species {species!r} produced no batches in split {split!r}; the dataset provides no data for it."
            logger.error(msg)
            raise ValueError(msg)
        results[species] = (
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
    route: _PredictionRoute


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
) -> PredictionBundles:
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
        A :class:`PredictionBundles` collection ordered by ``splits`` and then
        by ``species_list``. Unique splits retain legacy ``bundles[split]``,
        ``items()``, and related mapping-style access; multi-head splits require
        exact ``(split, species)`` lookup or iteration.

    Raises:
        ValueError: If the requested heads cannot be resolved against the
            model's target vocabulary, or a requested species has no data.
    """
    routes = _resolve_prediction_routes(model, species_list)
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
        for route in routes:
            species = route.species
            target_names = list(route.target_names)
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
            pending[species] = _PendingHead(cache_file, cache_identity, cache_fingerprint, route)

        if pending:
            logger.info(
                "Running predictions for entry='%s', split='%s', heads=%s",
                entry_name,
                split,
                list(pending),
            )
            predictions = _run_inference(model, loader, device, [head.route for head in pending.values()], split)
            for species, head in pending.items():
                bundle = _build_bundle(predictions[species], split, species, head.route.target_names)
                logger.info(
                    "Predictions complete for head %r: %d samples, shape %s",
                    species,
                    bundle.preds.shape[0],
                    bundle.preds.shape,
                )
                _save_cache(head.cache_file, bundle, head.identity, head.fingerprint)
                logger.info("Cached predictions to: %s", head.cache_file)
                split_bundles[species] = bundle

        results.extend(split_bundles[route.species] for route in routes)

    return PredictionBundles(results)
