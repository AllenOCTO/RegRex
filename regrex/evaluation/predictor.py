"""Evaluation prediction caching with explicit split and head identity."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader

from regrex.data.compatibility import Operation, check_compatibility, raise_for_issues, render_issues
from regrex.data.target_processing import TargetPipeline, TargetTransform
from regrex.data.target_transforms import BorzoiSquashedScale, build_target_pipeline
from regrex.data.target_view import resolve_target_views
from regrex.evaluation.cache_identity import (
    build_dataset_cache_identity,
    build_prediction_cache_identity,
    finalize_prediction_cache_identity,
)
from regrex.evaluation.prediction_cache import PredBundle, _cache_path, _load_cache, _save_cache, _validate_bundle
from regrex.models.base import BaseModel
from regrex.training.batch_utils import process_single_batch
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
    masked = tensor * mask
    count = mask.sum(axis=1).clip(min=1)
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
        # Blank names collide with the cache sentinel for an unspecified head.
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
    def __init__(self, model: BaseModel, model_head: str | None) -> None:
        super().__init__()
        self.model = model
        self.model_head = model_head

    @property
    def consumes_content_mask(self) -> bool:
        return self.model.consumes_content_mask

    @property
    def bin_size(self) -> int:
        return self.model.bin_size

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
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


def _resolve_runtime_pipeline(
    datamodule: L.LightningDataModule,
    species: str | None,
    target_names: Sequence[str],
) -> TargetPipeline | None:
    """Return the datamodule's effective runtime target pipeline for one evaluated head.

    The datamodule is the single source of runtime target processing: whatever it applied to
    training targets must also be applied here, or model-space predictions would be scored
    against raw stored targets.

    Args:
        datamodule: Datamodule with ``setup()`` already called.
        species: Head/species being evaluated, or ``None`` for a flat single-head run.
        target_names: Ordered track vocabulary of the evaluated head.

    Returns:
        The pipeline for this head, or ``None`` when the datamodule configures none.

    Raises:
        ValueError: If a flat run cannot attribute a pipeline to exactly one species, or if
            the resolved pipeline's track order disagrees with the evaluated head's.
    """
    pipelines = getattr(datamodule, "target_pipelines", None)
    if not pipelines:
        return None

    if species is not None:
        pipeline = pipelines.get(species)
    else:
        datamodule_species = list(getattr(datamodule, "species", []) or [])
        candidates = sorted(pipelines)
        if len(datamodule_species) == 1:
            pipeline = pipelines.get(datamodule_species[0])
        elif len(candidates) == 1:
            pipeline = pipelines[candidates[0]]
        else:
            msg = (
                f"The datamodule applies target processing for species {candidates}, but the entry "
                "sets no 'eval_species'; name the species so its runtime pipeline can be applied "
                "instead of scoring model-space predictions against raw targets."
            )
            logger.error(msg)
            raise ValueError(msg)

    if pipeline is None:
        return None
    if pipeline.track_names != tuple(target_names):
        msg = (
            f"runtime target pipeline for species {species!r} has tracks {pipeline.track_names[:5]}... "
            f"but the evaluated head expects {tuple(target_names)[:5]}...; the pipeline and the "
            "evaluated target space are misaligned"
        )
        logger.error(msg)
        raise ValueError(msg)
    return pipeline


def _run_inference(
    model: BaseModel,
    loader: DataLoader,
    device: torch.device,
    routes: list[_PredictionRoute],
    split: str,
    target_pipelines: Mapping[str | None, TargetPipeline | None] | None = None,
) -> dict[str | None, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    # The batch helper requires a two-argument loss even though evaluation discards it.
    dummy_loss = torch.nn.MSELoss()
    collected: dict[str | None, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        route.species: [] for route in routes
    }
    routed_models = {route.species: _HeadSelectingModel(model, route.model_head) for route in routes}
    pipelines = target_pipelines or {}

    model.eval()
    with torch.no_grad():
        for batch in loader:
            for route in routes:
                selected_batch = _select_species_batch(batch, route.species, split)
                # Targets go through the same runtime pipeline training used, so cached targets
                # live in the model's output space and model-space metrics stay comparable.
                _, output, target, mask = process_single_batch(
                    selected_batch,
                    routed_models[route.species],
                    dummy_loss,
                    device,
                    pipelines.get(route.species),
                )
                collected[route.species].append(
                    (output.cpu().float().numpy(), target.cpu().float().numpy(), mask.cpu().float().numpy())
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

    # DataLoader settings are immutable; recreate it to prevent shuffled or dropped samples.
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


def _preflight_compatibility(
    model: BaseModel,
    datamodule: L.LightningDataModule,
    routes: Sequence[_PredictionRoute],
    entry_name: str,
) -> None:
    """Reject a model/data mismatch before any prediction or cache write.

    Runs once per entry, at the earliest point the routed heads and the set-up datamodule
    are both known -- before any cached prediction is reused and before any forward pass.
    A datamodule that exposes no target view (non-Zarr, legacy) and a checkpoint that
    records no trained view (legacy, external weights) both yield warnings only, preserving
    the previous behaviour of such entries.
    """
    species = [route.species for route in routes if route.species is not None]
    issues = check_compatibility(
        model=model,
        views=resolve_target_views(datamodule),
        operation=Operation.EVALUATE,
        species=species or None,
        trained_views=model.trained_target_views,
    )
    logger.info("Model/data preflight for entry %r:\n%s", entry_name, render_issues(issues))
    raise_for_issues(issues, context=f"evaluation entry {entry_name!r}")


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
) -> dict[str | tuple[str, str], PredBundle]:
    """Predict and cache each requested split and head without merging identities.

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
        Bundles ordered by split and species. Single-head runs use split keys;
        multi-head runs use ``(split, species)`` keys.

    Raises:
        ValueError: If the requested heads cannot be resolved against the
            model's target vocabulary, or a requested species has no data.
    """
    routes = _resolve_prediction_routes(model, species_list)
    _preflight_compatibility(model, datamodule, routes, entry_name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str | tuple[str, str], PredBundle] = {}
    cache_reuse_enabled = use_cache and data_config is not None
    if use_cache and data_config is None:
        logger.warning("Prediction cache reuse disabled because data_config was not provided.")
    base_cache_identity = build_prediction_cache_identity(model, model_reference, data_config or {})
    # Resolved once: the runtime pipeline is split-independent and belongs to the head, and it
    # must reach both inference (forward on targets) and the cache identity.
    runtime_pipelines: dict[str | None, TargetPipeline | None] = {
        route.species: _resolve_runtime_pipeline(datamodule, route.species, route.target_names) for route in routes
    }
    for species, pipeline in runtime_pipelines.items():
        if pipeline is not None:
            logger.info(
                "Applying runtime target pipeline for head %r: %s -> %s (fingerprint %s)",
                species,
                pipeline.input_space,
                pipeline.output_space,
                pipeline.fingerprint[:12],
            )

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
                runtime_pipeline=runtime_pipelines[species],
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
            predictions = _run_inference(
                model, loader, device, [head.route for head in pending.values()], split, runtime_pipelines
            )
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

        for route in routes:
            if len(routes) == 1:
                key: str | tuple[str, str] = split
            else:
                assert route.species is not None
                key = (split, route.species)
            results[key] = split_bundles[route.species]

    return results


def inverse_transform_bundle(bundle: PredBundle, transform: TargetPipeline | TargetTransform) -> PredBundle:
    """Return a bundle with predictions and targets mapped back to coverage space.

    Applied after prediction and caching, never before: the cache holds the model-space
    predictions and targets, so the same cached arrays can be scored in either space and the
    cache identity does not depend on the reporting space.

    Collapsed arrays are recomputed from the un-transformed bins rather than un-transformed
    directly -- the transform is non-linear, so the mean of un-squashed bins is not the
    un-squashed mean.

    The inverse runs through a :class:`~regrex.data.target_processing.TargetPipeline`, so the
    direction and applicable inverses come from each stage's recorded provenance (reverse order,
    with unavailable inverses rejected) rather than being assumed at this call site.

    Args:
        bundle: Predictions in the model's target space.
        transform: Pipeline whose track axis matches ``bundle.preds``. A bare transform is
            accepted and wrapped in a single-stage pipeline for backwards compatibility.

    Returns:
        A new bundle in coverage space; ``mask`` is unchanged.
    """
    pipeline = transform if isinstance(transform, TargetPipeline) else TargetPipeline([transform])
    # Invalid bins can hold values outside the transform's domain (e.g. negative fill), which the
    # inverse rejects. They cannot affect any metric, so neutralize them to zero before inverting.
    # Valid bins are left untouched, so a genuinely out-of-domain prediction there still fails loudly.
    valid = bundle.mask.astype(bool)
    preds = pipeline.inverse(torch.from_numpy(np.where(valid, bundle.preds, 0.0))).numpy()
    targets = pipeline.inverse(torch.from_numpy(np.where(valid, bundle.targets, 0.0))).numpy()
    return PredBundle(
        preds=preds,
        targets=targets,
        mask=bundle.mask,
        preds_collapsed=_collapse_to_scalar(preds, bundle.mask),
        targets_collapsed=_collapse_to_scalar(targets, bundle.mask),
        split=bundle.split,
        target_names=bundle.target_names,
        species=bundle.species,
    )


def _species_dataset(dataset: object, species: str | None) -> object:
    """Unwrap a multi-species split dataset down to one species' dataset.

    ``MultiSpecieRandomDataset`` holds a ``datasets`` mapping rather than exposing the
    zarr-backed API itself, so the parameters live one level down.

    Raises:
        ValueError: If a multi-species dataset is reached without a species to select, or with
            one it does not hold.
    """
    per_species = getattr(dataset, "datasets", None)
    if not isinstance(per_species, Mapping):
        return dataset
    if species is None:
        msg = (
            f"inverse_transform='auto' on a multi-species dataset needs one species to read parameters "
            f"from; available: {sorted(per_species)}. Set eval_species to a single species."
        )
        logger.error(msg)
        raise ValueError(msg)
    if species not in per_species:
        msg = f"species {species!r} is not in the dataset; available: {sorted(per_species)}"
        logger.error(msg)
        raise ValueError(msg)
    return per_species[species]


def resolve_inverse_transform(
    spec: str | Mapping[str, object] | None,
    datamodule: L.LightningDataModule,
    split: str,
    track_names: Sequence[str],
    species: str | None = None,
) -> TargetPipeline | None:
    """Resolve an entry's ``inverse_transform`` setting into a pipeline, or ``None``.

    ``"auto"`` prefers the datamodule's *runtime* pipeline -- the same object that produced the
    forward-processed targets -- so forward and inverse always come from one specification.
    Only when the datamodule configures no runtime processing does it fall back to the legacy
    stored per-track params recorded on the dataset by ``tfr_to_zarr`` or a transformed
    ``zarr_build``.

    Args:
        spec: ``None`` (report in model space), ``"auto"`` (use the runtime pipeline, else the
            params recorded on the dataset), or an explicit
            :func:`~regrex.data.target_transforms.build_target_transform` spec.
        datamodule: Datamodule whose runtime pipelines and dataset are consulted by ``"auto"``.
        split: Split whose dataset to read.
        track_names: Track order of the predictions being scored.
        species: Species whose pipeline/dataset holds the parameters. Required by ``"auto"`` on a
            multi-species datamodule, whose split dataset wraps one dataset per species.

    Returns:
        The pipeline, or ``None`` when ``spec`` is ``None``.

    Raises:
        ValueError: If ``"auto"`` is requested but neither a runtime pipeline nor stored
            target-space params are available.
    """
    if spec is None:
        return None
    if spec != "auto":
        pipeline = build_target_pipeline([cast("Mapping[str, object]", spec)], track_names)
        if pipeline is None:
            msg = "inverse_transform was given an empty transform spec; use null to report in model space."
            logger.error(msg)
            raise ValueError(msg)
        return pipeline

    runtime_pipeline = _resolve_runtime_pipeline(datamodule, species, track_names)
    if runtime_pipeline is not None:
        return runtime_pipeline

    dataset = _species_dataset(_get_eval_dataloader(datamodule, split).dataset, species)
    params = getattr(dataset, "target_transform_params", lambda: None)()
    if params is None:
        msg = (
            f"inverse_transform='auto' needs either a runtime target pipeline on the datamodule or the "
            f"target-space parameters recorded on the {split} dataset, but it has neither. Datasets built "
            "from published TFRecords carry them; ones built from bigWigs carry them only when zarr_build "
            "applied a target transform. Note that a zarr converted before the parameters were persisted "
            "may still hold squashed targets -- in that case give an explicit transform spec rather than "
            "assuming raw coverage."
        )
        logger.error(msg)
        raise ValueError(msg)
    # Legacy fallback only: the stored attrs describe the space the targets were *built* in, which
    # is a different (and weaker) record than a runtime pipeline.
    return TargetPipeline([BorzoiSquashedScale(params.select(list(track_names)))])
