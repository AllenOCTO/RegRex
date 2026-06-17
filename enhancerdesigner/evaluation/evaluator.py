"""Evaluation orchestrator.

Iterates over manifest entries, loads models and data, runs predictions,
computes metrics, and produces a tidy results DataFrame.
"""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from enhancerdesigner.evaluation._config_helpers import get_config_dir
from enhancerdesigner.evaluation.manifest import (
    EvalManifest,
    ValidatedEnhancerManifest,
    validate_validated_enhancer_entry,
)
from enhancerdesigner.evaluation.metrics_registry import (
    METRIC_REGISTRY,
    compute_numpy_metric,
    compute_torchmetrics_metric,
)
from enhancerdesigner.evaluation.predictor import PredBundle, predict_and_cache
from enhancerdesigner.evaluation.validated_enhancers import ValidatedEnhancerResult, run_validated_enhancer_eval
from enhancerdesigner.models import load_model
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _resolve_data_config(dataset_name: str, seed: int) -> DictConfig:
    """Load a data config from conf/data/{dataset_name}.yaml.

    Loads the YAML directly via OmegaConf (avoids GlobalHydra conflicts when
    called inside a ``@hydra.main()`` process) and resolves the ``${seed}``
    interpolation.

    Args:
        dataset_name: Name matching a YAML file under ``conf/data/``.
        seed: Random seed to interpolate into the config.

    Returns:
        Resolved DictConfig for the data module.

    Raises:
        FileNotFoundError: If the data config file does not exist.
    """
    config_dir = get_config_dir()
    data_config_path = config_dir / "data" / f"{dataset_name}.yaml"

    if not data_config_path.exists():
        logger.error("Data config not found: %s", data_config_path)
        raise FileNotFoundError(f"Data config not found: {data_config_path}")

    cfg = OmegaConf.load(data_config_path)
    # Resolve ${seed} interpolation by providing it as a parent context
    parent = OmegaConf.create({"seed": seed})
    cfg = OmegaConf.merge(parent, {"data": cfg})
    resolved = OmegaConf.to_container(cfg.data, resolve=True)
    return cast(DictConfig, OmegaConf.create(resolved))


def _compute_metrics_for_bundle(
    bundle: PredBundle,
    metric_names: list[str],
    device: torch.device,
) -> list[dict]:
    """Compute requested metrics on a prediction bundle.

    Args:
        bundle: Prediction results for one split.
        metric_names: List of metric keys from :data:`METRIC_REGISTRY`.
        device: Device for torchmetrics computation.

    Returns:
        List of result dicts, one per metric, with keys:
        ``metric``, ``mean``, ``median``, ``std``, ``n_values``, ``per_target_values``.
    """
    results = []

    for metric_name in metric_names:
        if metric_name not in METRIC_REGISTRY:
            logger.warning("Unknown metric '%s', skipping", metric_name)
            continue

        spec = METRIC_REGISTRY[metric_name]

        if spec.engine == "torchmetrics":
            preds_t = torch.from_numpy(bundle.preds).to(device)
            targets_t = torch.from_numpy(bundle.targets).to(device)
            mask_t = torch.from_numpy(bundle.mask).to(device)

            value = compute_torchmetrics_metric(spec, preds_t, targets_t, mask_t)
            value_np = value.cpu().numpy()

        elif spec.engine == "numpy":
            metric_result = compute_numpy_metric(spec, bundle.preds_collapsed, bundle.targets_collapsed)
            if isinstance(metric_result, (int, float)):
                value_np = np.array([metric_result])
            else:
                value_np = metric_result
        else:
            logger.warning("Unknown engine '%s' for metric '%s'", spec.engine, metric_name)
            continue

        value_np = np.atleast_1d(value_np.astype(np.float64))

        results.append(
            {
                "metric": metric_name,
                "mean": float(np.nanmean(value_np)),
                "median": float(np.nanmedian(value_np)),
                "std": float(np.nanstd(value_np)),
                "n_tracks": int(bundle.preds.shape[2]),
                "per_target_values": value_np if spec.is_per_target else None,
            }
        )

    return results


def run_evaluation(
    manifest: EvalManifest | ValidatedEnhancerManifest,
    cfg: DictConfig,
) -> pd.DataFrame | ValidatedEnhancerResult | None:
    """Single entry point for evaluation; dispatches on the manifest type.

    - :class:`EvalManifest` → Stage 1 model × dataset × split benchmarking,
      returning a tidy metrics :class:`~pandas.DataFrame`.
    - :class:`ValidatedEnhancerManifest` → validated natural-enhancer
      evaluation, returning a combined :class:`ValidatedEnhancerResult`, or
      ``None`` if no entries produced output.

    Args:
        manifest: Parsed evaluation manifest of either supported type.
        cfg: Top-level Hydra config (``seed``, ``device``, ``cache_dir``,
            ``output_dir``).

    Returns:
        A tidy DataFrame (Stage 1) or a :class:`ValidatedEnhancerResult`
        (validated-enhancer); ``None`` when the validated run is empty.
    """
    if isinstance(manifest, ValidatedEnhancerManifest):
        return _run_validated_enhancer_evaluation(manifest, cfg)
    return _run_stage1_evaluation(manifest, cfg)


def _run_stage1_evaluation(
    manifest: EvalManifest,
    cfg: DictConfig,
) -> pd.DataFrame:
    """Run Stage 1 evaluation for all manifest entries.

    For each entry × split: loads model, instantiates datamodule, runs prediction
    (with caching), computes metrics, and collects results into a tidy DataFrame.

    Args:
        manifest: Parsed Stage 1 evaluation manifest.
        cfg: Top-level Hydra config with keys: ``seed``, ``device``,
            ``cache_dir``, ``output_dir``.

    Returns:
        Tidy DataFrame with columns: ``model``, ``dataset``, ``split``,
        ``metric``, ``mean``, ``median``, ``std``, ``n_tracks``.
    """
    device = torch.device(cfg.get("device", "cpu"))
    seed = cfg.get("seed", 42)
    cache_dir = Path(cfg.get("cache_dir", "cache/eval"))
    use_cache = cfg.get("use_cache", True)

    torch.manual_seed(seed)

    all_rows: list[dict] = []

    for entry in manifest.entries:
        logger.info("=" * 60)
        logger.info("Evaluating: %s", entry.name)
        logger.info("  Model: %s", entry.model)
        logger.info("  Dataset: %s", entry.dataset)
        logger.info("  Splits: %s", entry.splits)
        logger.info("  Metrics: %s", entry.metrics)

        # Load model
        model = load_model_from_lightning_checkpoint(entry.model, map_location=str(device))
        model = model.to(device)
        model.eval()

        # Instantiate datamodule
        data_cfg = _resolve_data_config(entry.dataset, seed)
        datamodule = instantiate(data_cfg)
        # setup(stage=None) creates all splits; stage="test" only creates test dataset
        needs_train_val = any(s in ("train", "val") for s in entry.splits)
        if needs_train_val:
            datamodule.setup(stage=None)
        else:
            datamodule.setup(stage="test")

        # Run predictions
        bundles = predict_and_cache(
            model=model,
            datamodule=datamodule,
            entry_name=entry.name,
            splits=entry.splits,
            device=device,
            cache_dir=cache_dir,
            species_list=entry.eval_species,
            use_cache=use_cache,
        )

        # Compute metrics per split
        for split, bundle in bundles.items():
            metric_results = _compute_metrics_for_bundle(bundle, entry.metrics, device)

            for result in metric_results:
                all_rows.append(
                    {
                        "model": entry.name,
                        "dataset": entry.dataset,
                        "split": split,
                        "metric": result["metric"],
                        "mean": result["mean"],
                        "median": result["median"],
                        "std": result["std"],
                        "n_tracks": result["n_tracks"],
                    }
                )

        # Free GPU memory between entries
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if not all_rows:
        logger.warning("No evaluation results produced")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_rows)
    logger.info("Evaluation complete: %d result rows", len(results_df))
    return results_df


def _load_eval_model(model_ref: str, device: str | None) -> BaseModel:
    """Load a model for evaluation from either the model zoo or a local checkpoint.

    The ``model`` field of an eval manifest entry may be:

    - A registered model-zoo name (e.g. ``"BG-human-enformer"``) — looked up
      via :func:`enhancerdesigner.models.load_model`.
    - A HuggingFace repo ID (contains ``/`` but no path separators that point
      to a real local file) — also handled by :func:`load_model`.
    - A local Lightning checkpoint path (``.ckpt``) — architecture is
      auto-detected from ``hyper_parameters.model_config._target_`` and the
      matching ``load_<arch>_from_lightning_checkpoint`` loader is used.

    Args:
        model_ref: Model-zoo name, HuggingFace repo ID, or local checkpoint path.
        device: Device to map the loaded weights to.

    Returns:
        Loaded :class:`BaseModel` in eval mode.
    """
    candidate = Path(model_ref).expanduser()
    if candidate.is_file():
        from enhancerdesigner.hub.model_card import _get_architecture
        from enhancerdesigner.models.model_zoo import _load_from_checkpoint

        logger.info("Loading local checkpoint '%s'", candidate)
        checkpoint = torch.load(candidate, map_location="cpu", weights_only=False)
        architecture = _get_architecture(checkpoint.get("hyper_parameters", {}))
        if architecture is None:
            msg = (
                f"Cannot determine architecture from checkpoint '{candidate}'. "
                "hyper_parameters.model_config._target_ not found."
            )
            logger.error(msg)
            raise ValueError(msg)
        logger.info("Detected architecture: %s", architecture)
        model = _load_from_checkpoint(architecture=architecture, checkpoint_path=candidate, device=device)
        model.eval()
        if device is not None:
            model.to(device)
        return model

    return load_model(model_ref, device=device)


def _run_validated_enhancer_evaluation(
    manifest: ValidatedEnhancerManifest,
    cfg: DictConfig,
) -> ValidatedEnhancerResult | None:
    """Run validated natural enhancer evaluation for every entry in the manifest.

    For each entry: loads the model, validates the entry against it, scores the
    enhancer table, and renders per-model plots. The per-entry summary, per-row,
    and skipped tables (each carrying a ``model`` column) are concatenated into a
    single combined :class:`ValidatedEnhancerResult`.

    Args:
        manifest: Parsed validated-enhancer manifest.
        cfg: Top-level Hydra config; uses ``device``, ``seed``, ``output_dir``.

    Returns:
        Combined result across all models, or ``None`` if no entries produced output.
    """
    device = cfg.get("device", "cpu")
    output_dir = Path(cfg.get("output_dir", "eval_output"))
    torch.manual_seed(cfg.get("seed", 42))

    summary_frames: list[pd.DataFrame] = []
    per_row_frames: list[pd.DataFrame] = []
    skipped_frames: list[pd.DataFrame] = []

    for entry in manifest.entries:
        logger.info("=" * 60)
        logger.info("Validated-enhancer evaluation: %s (model '%s')", entry.name, entry.model)
        model = _load_eval_model(entry.model, device=device)
        validate_validated_enhancer_entry(entry=entry, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=output_dir)
        summary_frames.append(result.summary_table)
        per_row_frames.append(result.per_row_table)
        skipped_frames.append(result.skipped_table)

        del model
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    if not summary_frames:
        logger.warning("No validated-enhancer results produced — check manifest and data availability")
        return None

    return ValidatedEnhancerResult(
        summary_table=pd.concat(summary_frames, ignore_index=True),
        per_row_table=pd.concat(per_row_frames, ignore_index=True),
        skipped_table=pd.concat(skipped_frames, ignore_index=True),
    )
