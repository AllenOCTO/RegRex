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
from enhancerdesigner.evaluation.manifest import EvalManifest
from enhancerdesigner.evaluation.metrics_registry import (
    METRIC_REGISTRY,
    compute_numpy_metric,
    compute_torchmetrics_metric,
)
from enhancerdesigner.evaluation.predictor import PredBundle, predict_and_cache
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
    manifest: EvalManifest,
    cfg: DictConfig,
) -> pd.DataFrame:
    """Run evaluation for all manifest entries.

    For each entry × split: loads model, instantiates datamodule, runs prediction
    (with caching), computes metrics, and collects results into a tidy DataFrame.

    Args:
        manifest: Parsed evaluation manifest.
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
        logger.info("  Checkpoint: %s", entry.checkpoint)
        logger.info("  Dataset: %s", entry.dataset)
        logger.info("  Splits: %s", entry.splits)
        logger.info("  Metrics: %s", entry.metrics)

        # Load model
        model = load_model_from_lightning_checkpoint(entry.checkpoint, map_location=str(device))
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
