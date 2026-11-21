"""Evaluation orchestrator.

Iterates over manifest entries, loads models and data, runs predictions,
computes metrics, and produces a tidy results DataFrame.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from hydra.errors import HydraException
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict

from regrex._config import _compose_config, _config_root
from regrex.evaluation.accessibility import write_accessibility_report
from regrex.evaluation.manifest import (
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
    load_table,
    validate_validated_enhancer_cohorts,
    validate_validated_enhancer_entry,
)
from regrex.evaluation.metrics_registry import (
    METRIC_REGISTRY,
    compute_numpy_metric,
    compute_torchmetrics_metric,
)
from regrex.evaluation.predictor import (
    PredBundle,
    _resolve_prediction_routes,
    inverse_transform_bundle,
    predict_and_cache,
    resolve_inverse_transform,
)
from regrex.evaluation.score_source import build_score_source
from regrex.evaluation.validated_enhancers import (
    ValidatedEnhancerResult,
    entry_plot_subdirs,
    finalize_validated_enhancer_entry,
    score_validated_enhancer_entry,
    supported_labels,
    validate_cohort_enhancer_ids,
)
from regrex.models import load_model
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class EvaluationResults:
    """Combined output of a unified evaluation run.

    Holds whichever per-mode results the manifest produced; a field is ``None``
    when the manifest contained no entries of that type.

    Args:
        stage1: Tidy metrics DataFrame from Stage 1 entries.
        validated_enhancer: Combined result from validated-enhancer entries.
    """

    stage1: pd.DataFrame | None = None
    validated_enhancer: ValidatedEnhancerResult | None = None


def _resolve_data_config(
    dataset_name: str,
    seed: int,
    datamodule: str | None = None,
    *,
    data_overrides: Mapping[str, object] | None = None,
) -> DictConfig:
    """Compose a dataset and its explicit loading preset without changing Hydra state.

    Args:
        dataset_name: Name of a ``conf/data/*`` config.
        seed: Random seed to interpolate into the config.
        datamodule: Loading preset from ``conf/datamodule/``. Required for dataset-only
            configs; omit when the data config already defines a complete datamodule.
        data_overrides: Entry-specific data settings merged into the composed ``data`` node
            before its interpolations resolve, so a derived setting such as
            ``${data.batch_size}`` sees the overridden value.

    Returns:
        Resolved DictConfig for the data module.

    Raises:
        ValueError: If a selection cannot be composed or the loading selector is inappropriate.
    """
    overrides = [f"+data={dataset_name}", f"+seed={seed}"]
    if datamodule is not None:
        # Data configs carry no defaults list, so the raw file shows whether a datamodule is built in.
        # This reads the primary config tree only; a search-path override that shadows the file would
        # bypass the guard. Custom data configs with a built-in datamodule are unsupported here.
        identity_file = _config_root().joinpath("data", f"{dataset_name}.yaml")
        if identity_file.is_file() and "_target_" in OmegaConf.create(identity_file.read_text(encoding="utf-8")):
            msg = f"data={dataset_name} already defines a datamodule; omit the datamodule selector."
            logger.error(msg)
            raise ValueError(msg)
        overrides.append(f"+datamodule={datamodule}")
    try:
        cfg = _compose_config(overrides=overrides)
    except HydraException as exc:
        msg = f"Cannot compose evaluation data={dataset_name}, datamodule={datamodule}: {exc}"
        logger.error(msg)
        raise ValueError(msg) from exc
    if "_target_" not in cfg.data:
        if "datamodule" in cfg:
            msg = (
                f"datamodule={datamodule} composed under cfg.datamodule instead of cfg.data; "
                "its YAML must start with '# @package data'."
            )
        else:
            msg = f"data={dataset_name} requires an explicit datamodule loading selector."
        logger.error(msg)
        raise ValueError(msg)
    if data_overrides:
        # Entry overrides may add datamodule parameters the preset leaves at their defaults.
        with open_dict(cfg):
            cfg.merge_with({"data": dict(data_overrides)})
    resolved = OmegaConf.to_container(cfg.data, resolve=True)
    return cast(DictConfig, OmegaConf.create(resolved))


#: Value of the ``reporting_space`` result column for each space metrics can be computed in.
MODEL_SPACE = "model"
COVERAGE_SPACE = "coverage"


def _eval_track_indices(target_names: Sequence[str], eval_tracks: list[str], species: str | None) -> list[int]:
    """Resolve an ordered panel without guessing among missing or duplicate model names."""
    counts = Counter(target_names)
    missing = [name for name in eval_tracks if counts[name] == 0]
    if missing:
        msg = f"Unknown eval_tracks for species {species!r}: {missing}; use names from the model's target_names."
        logger.error(msg)
        raise ValueError(msg)
    ambiguous = [name for name in eval_tracks if counts[name] > 1]
    if ambiguous:
        msg = f"eval_tracks are ambiguous for species {species!r}: duplicate model target names {ambiguous}."
        logger.error(msg)
        raise ValueError(msg)
    positions = {name: index for index, name in enumerate(target_names)}
    return [positions[name] for name in eval_tracks]


def _select_eval_tracks(bundle: PredBundle, eval_tracks: list[str] | None) -> PredBundle:
    """Select the same track panel from every view without altering the cached bundle."""
    if eval_tracks is None:
        return bundle
    indices = _eval_track_indices(bundle.target_names, eval_tracks, bundle.species)
    return replace(
        bundle,
        preds=bundle.preds[..., indices],
        targets=bundle.targets[..., indices],
        mask=bundle.mask[..., indices],
        preds_collapsed=bundle.preds_collapsed[..., indices],
        targets_collapsed=bundle.targets_collapsed[..., indices],
        target_names=list(eval_tracks),
    )


def _compute_metrics_for_bundle(
    bundle: PredBundle,
    metric_names: list[str],
    device: torch.device,
    metric_batch_size: int = 64,
) -> list[dict]:
    """Compute requested metrics on a prediction bundle.

    Args:
        bundle: Prediction results for one split and one model head.
        metric_names: List of metric keys from :data:`METRIC_REGISTRY`.
        device: Device for torchmetrics computation.
        metric_batch_size: Chunk size for torchmetrics updates (bounds peak memory).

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

            value = compute_torchmetrics_metric(spec, preds_t, targets_t, mask_t, batch_size=metric_batch_size)
            value_np = value.cpu().numpy()

        elif spec.engine == "numpy":
            # The supervision mask is uniform across tracks, so a row either has a
            # supervised value for every track or for none; collapsed rows without
            # one are not observations and must not enter the metric as (0, 0).
            valid_rows = bundle.mask.reshape(bundle.mask.shape[0], -1).any(axis=1)
            if not valid_rows.all():
                logger.info(
                    "Metric '%s': dropping %d of %d rows with no supervised value",
                    metric_name,
                    int((~valid_rows).sum()),
                    valid_rows.size,
                )
            metric_result = compute_numpy_metric(
                spec, bundle.preds_collapsed[valid_rows], bundle.targets_collapsed[valid_rows]
            )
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
    manifest: EvaluationManifest,
    cfg: DictConfig,
) -> EvaluationResults:
    """Single entry point for evaluation.

    Partitions the manifest's entries by ``entry_type`` and runs each pipeline,
    returning an :class:`EvaluationResults` carrying the Stage 1 DataFrame and/or
    the validated-enhancer result (each ``None`` when that mode had no entries).

    Args:
        manifest: Parsed evaluation manifest.
        cfg: Top-level Hydra config (``seed``, ``device``, ``cache_dir``,
            ``output_dir``).

    Returns:
        An :class:`EvaluationResults` with the Stage 1 and/or validated-enhancer
        results filled in for whichever entry types the manifest contained.
    """
    stage1 = manifest.stage1_entries
    validated = manifest.validated_enhancer_entries
    return EvaluationResults(
        stage1=_run_stage1_evaluation(stage1, cfg) if stage1 else None,
        validated_enhancer=_run_validated_enhancer_evaluation(validated, cfg) if validated else None,
    )


def _run_stage1_evaluation(
    entries: list[EvalEntry],
    cfg: DictConfig,
) -> pd.DataFrame:
    """Run Stage 1 evaluation for a list of entries.

    For each entry × split: loads model, instantiates datamodule, runs prediction
    (with caching), computes metrics, and collects results into a tidy DataFrame.
    Each evaluated species/head contributes its own rows, tagged with the head
    identity and its ordered target vocabulary.

    Args:
        entries: Parsed Stage 1 evaluation entries.
        cfg: Top-level Hydra config with keys: ``seed``, ``device``,
            ``cache_dir``, ``output_dir``.

    Returns:
        Tidy DataFrame with columns: ``model``, ``dataset``, ``split``,
        ``species``, ``metric``, ``mean``, ``median``, ``std``, ``n_tracks``, ``target_names``,
        and ``reporting_space`` (``"model"`` or ``"coverage"``; values from different spaces are
        not comparable).
    """
    device = torch.device(cfg.get("device", "cpu"))
    seed = cfg.get("seed", 42)
    cache_dir = Path(cfg.get("cache_dir", "cache/eval"))
    use_cache = cfg.get("use_cache", True)
    metric_batch_size = cfg.get("metric_batch_size", 64)

    torch.manual_seed(seed)

    all_rows: list[dict] = []

    for entry in entries:
        logger.info("=" * 60)
        logger.info("Evaluating: %s", entry.name)
        logger.info("  Model: %s", entry.model)
        logger.info("  Dataset: %s", entry.dataset)
        logger.info("  Splits: %s", entry.splits)
        logger.info("  Metrics: %s", entry.metrics)
        if entry.eval_tracks is not None:
            logger.info("  Evaluation tracks: %s", entry.eval_tracks)

        model = load_model(entry.model, device=str(device))
        if entry.eval_tracks is not None:
            if "pearson_specificity" in entry.metrics and len(entry.eval_tracks) < 2:
                msg = "pearson_specificity requires at least two eval_tracks."
                logger.error(msg)
                raise ValueError(msg)
            multiclass_metrics = [
                name
                for name in entry.metrics
                if name in METRIC_REGISTRY
                and getattr(METRIC_REGISTRY[name].torchmetrics_class, "task", None) == "multiclass"
            ]
            for route in _resolve_prediction_routes(model, entry.eval_species):
                indices = _eval_track_indices(route.target_names, entry.eval_tracks, route.species)
                if multiclass_metrics and len(indices) != len(route.target_names):
                    msg = (
                        f"eval_tracks cannot exclude classes for multiclass metrics {multiclass_metrics} "
                        f"(species {route.species!r}); use the full target vocabulary or separate entries."
                    )
                    logger.error(msg)
                    raise ValueError(msg)

        data_cfg = _resolve_data_config(
            entry.dataset, seed, datamodule=entry.datamodule, data_overrides=entry.data_overrides
        )
        resolved_data = cast(dict[str, object], OmegaConf.to_container(data_cfg, resolve=True))
        datamodule = instantiate(data_cfg)
        needs_train_val = any(s in ("train", "val") for s in entry.splits)
        if needs_train_val:
            datamodule.setup(stage=None)
        else:
            datamodule.setup(stage="test")

        bundles = predict_and_cache(
            model=model,
            datamodule=datamodule,
            entry_name=entry.name,
            splits=entry.splits,
            device=device,
            cache_dir=cache_dir,
            model_reference=entry.model,
            data_config=resolved_data,
            species_list=entry.eval_species,
            use_cache=use_cache,
        )

        for bundle in bundles.values():
            bundle = _select_eval_tracks(bundle, entry.eval_tracks)
            # Optionally score in raw coverage space. Applied after caching so the cache always
            # holds native model output and its identity is independent of the reporting space.
            # Each bundle is already one (split, head), so invert it in its own species/vocabulary.
            transform = None
            if entry.inverse_transform is not None:
                transform = resolve_inverse_transform(
                    entry.inverse_transform, datamodule, bundle.split, bundle.target_names, bundle.species
                )
            reporting_space = MODEL_SPACE
            if transform is not None:
                logger.info(
                    "  Reporting %s/%s metrics in coverage space (inverse_transform=%s)",
                    bundle.split,
                    bundle.species,
                    entry.inverse_transform,
                )
                try:
                    bundle = inverse_transform_bundle(bundle, transform)
                except ValueError as exc:
                    # The transform rejects values its target space cannot hold (notably negatives).
                    # That aborts the run, so name the entry/split/species -- otherwise a sweep
                    # fails with no indication of which one.
                    msg = (
                        f"could not un-transform entry '{entry.name}' split '{bundle.split}' "
                        f"species {bundle.species!r} (model={entry.model}, dataset={entry.dataset}): {exc}"
                    )
                    logger.error(msg)
                    raise ValueError(msg) from exc
                reporting_space = COVERAGE_SPACE

            metric_results = _compute_metrics_for_bundle(bundle, entry.metrics, device, metric_batch_size)

            if entry.accessibility is not None:
                per_track = write_accessibility_report(
                    bundle,
                    entry.accessibility,
                    output_dir=Path(cfg.get("output_dir", "eval_output")),
                    entry_name=entry.name,
                    model_reference=entry.model,
                    dataset=entry.dataset,
                    reporting_space=reporting_space,
                    seed=seed,
                    data_config=resolved_data,
                    inverse_transform=transform.record.to_dict() if transform is not None else None,
                )
                for metric in ("pearson", "spearman"):
                    values = per_track[metric].dropna().to_numpy()
                    metric_results.append(
                        {
                            "metric": f"accessibility_{metric}",
                            "mean": float(values.mean()) if values.size else float("nan"),
                            "median": float(np.median(values)) if values.size else float("nan"),
                            "std": float(values.std()) if values.size else float("nan"),
                            "n_tracks": len(per_track),
                            "target_names": per_track["track"].tolist(),
                            "reporting_space": (
                                f"log1p({reporting_space})" if entry.accessibility.log_transform else reporting_space
                            ),
                        }
                    )

            for result in metric_results:
                all_rows.append(
                    {
                        "model": entry.name,
                        "dataset": entry.dataset,
                        "split": bundle.split,
                        "species": bundle.species,
                        "metric": result["metric"],
                        "mean": result["mean"],
                        "median": result["median"],
                        "std": result["std"],
                        "n_tracks": result["n_tracks"],
                        "target_names": result.get("target_names", list(bundle.target_names)),
                        # Values from different spaces are not comparable, and nothing else in
                        # the row distinguishes them.
                        "reporting_space": result.get("reporting_space", reporting_space),
                    }
                )

        # Avoid retaining one large model while the next entry loads.
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if not all_rows:
        logger.warning("No evaluation results produced")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_rows)
    logger.info("Evaluation complete: %d result rows", len(results_df))
    return results_df


def _resolve_shared_labels(scored_entries: list, entries: list[ValidatedEnhancerEntry]) -> set[str] | None:
    """Intersect the supported labels across one cohort's entries when restriction is requested.

    Returns ``None`` when no entry sets ``restrict_to_shared_targets`` (so each
    model uses its full track set). Otherwise returns the set of labels every
    model can predict, logging the shared set and what each model drops. For a
    single entry this is simply its own supported labels.

    Raises:
        ValueError: If the intersection is empty (no cell type is shared by all
            models), since nothing could be scored fairly.
    """
    if not any(entry.restrict_to_shared_targets for entry in entries):
        return None

    per_model = [supported_labels(scored.entry, scored.track_names) for scored in scored_entries]
    shared = set.intersection(*per_model) if per_model else set()
    logger.info("Shared target labels across %d models (%d): %s", len(per_model), len(shared), sorted(shared))
    for scored, labels in zip(scored_entries, per_model, strict=True):
        dropped = sorted(labels - shared)
        if dropped:
            logger.info("  %s drops %d non-shared labels: %s", scored.entry.name, len(dropped), dropped)
    if not shared:
        names = [scored.entry.name for scored in scored_entries]
        msg = f"restrict_to_shared_targets is set but no target label is shared by all models in {names}."
        logger.error(msg)
        raise ValueError(msg)
    return shared


def _resolve_shared_enhancer_ids(scored_entries: list, cohort: str) -> set[object]:
    """Intersect the enhancer IDs retained by every member of one matched cohort.

    The cohort's input table was checked by
    :func:`~regrex.evaluation.validated_enhancers.validate_cohort_enhancer_ids`
    before scoring, so every ID here names exactly one input row. An empty
    intersection is an error because no head-to-head metric can be computed.

    Raises:
        ValueError: If no ID is shared by all members.
    """
    per_source = [set(scored.table[scored.entry.enhancer_id_column].tolist()) for scored in scored_entries]
    shared = set.intersection(*per_source)
    logger.info("Cohort '%s': %d enhancer rows shared by all %d members", cohort, len(shared), len(scored_entries))
    for scored, enhancer_ids in zip(scored_entries, per_source, strict=True):
        n_dropped = len(enhancer_ids - shared)
        if n_dropped:
            logger.info("  %s drops %d enhancer rows not scored by every cohort member", scored.entry.name, n_dropped)
    if not shared:
        names = [scored.entry.name for scored in scored_entries]
        msg = f"Cohort '{cohort}': no enhancer row was retained by every member {names}."
        logger.error(msg)
        raise ValueError(msg)
    return shared


def _finalize_scored_entries(scored_entries: list, output_dir: Path) -> ValidatedEnhancerResult:
    """Finalize scored entries, matching populations only inside each declared cohort.

    Entries without a ``cohort`` are independent: their rows are never
    intersected with another entry, and ``restrict_to_shared_targets`` restricts
    them to their own supported labels. Entries sharing a ``cohort`` are
    finalized against the enhancer IDs (and, when requested, target labels)
    retained by every member of that cohort. Membership, the shared sets and
    every per-entry result depend only on the declared cohorts, not on entry
    order; output rows follow manifest order. Each entry's figures go to its own
    directory from :func:`entry_plot_subdirs`, so entries whose names share a
    basename (the same model in two cohorts) never overwrite each other.

    Args:
        scored_entries: Scored entries (``_ScoredEntry``) in manifest order.
        output_dir: Root of the eval output for per-model plots.

    Returns:
        Combined result whose tables concatenate every entry's tables.
    """
    by_cohort: dict[str, list] = {}
    for scored in scored_entries:
        if scored.entry.cohort is not None:
            by_cohort.setdefault(scored.entry.cohort, []).append(scored)

    shared_labels_by_cohort: dict[str, set[str] | None] = {}
    shared_ids_by_cohort: dict[str, set[object]] = {}
    for cohort, members in by_cohort.items():
        shared_labels_by_cohort[cohort] = _resolve_shared_labels(members, [member.entry for member in members])
        shared_ids_by_cohort[cohort] = _resolve_shared_enhancer_ids(members, cohort)

    plots_subdirs = entry_plot_subdirs(scored.entry.name for scored in scored_entries)
    results: list[ValidatedEnhancerResult] = []
    for scored in scored_entries:
        cohort = scored.entry.cohort
        if cohort is None:
            shared_labels = _resolve_shared_labels([scored], [scored.entry])
            shared_enhancer_ids = None
        else:
            shared_labels = shared_labels_by_cohort[cohort]
            shared_enhancer_ids = shared_ids_by_cohort[cohort]
        results.append(
            finalize_validated_enhancer_entry(
                scored=scored,
                output_dir=output_dir,
                shared_labels=shared_labels,
                shared_enhancer_ids=shared_enhancer_ids,
                plots_subdir=plots_subdirs[scored.entry.name],
            )
        )

    return ValidatedEnhancerResult(
        summary_table=pd.concat([result.summary_table for result in results], ignore_index=True),
        per_row_table=pd.concat([result.per_row_table for result in results], ignore_index=True),
        skipped_table=pd.concat([result.skipped_table for result in results], ignore_index=True),
        accounting_table=pd.concat([result.accounting_table for result in results], ignore_index=True),
    )


def _validate_cohort_tables(entries: list[ValidatedEnhancerEntry]) -> None:
    """Check each matched cohort's enhancer table identifies every row once, before any model loads.

    Cohort members share ``enhancer_table`` and ``enhancer_id_column`` (enforced
    by :func:`validate_validated_enhancer_cohorts`), so one table per cohort is read.
    """
    checked: set[str] = set()
    for entry in entries:
        if entry.cohort is None or entry.cohort in checked:
            continue
        validate_cohort_enhancer_ids(load_table(entry.enhancer_table), cohort=entry.cohort, entry=entry)
        checked.add(entry.cohort)


def _run_validated_enhancer_evaluation(
    entries: list[ValidatedEnhancerEntry],
    cfg: DictConfig,
) -> ValidatedEnhancerResult | None:
    """Run validated natural enhancer evaluation for a list of entries.

    Scores every entry first (loading each model once, then freeing it), then
    finalizes them with :func:`_finalize_scored_entries`: entries that declare
    the same ``cohort`` are evaluated on the enhancer IDs (and, with
    ``restrict_to_shared_targets``, the target labels) retained by every member
    of that cohort, while entries without a ``cohort`` keep their own
    populations. The per-entry summary, per-row, skipped and row-accounting
    tables (each carrying ``model`` and ``cohort`` columns) are concatenated
    into a single combined result.

    Args:
        entries: Parsed validated-enhancer entries.
        cfg: Top-level Hydra config; uses ``device``, ``seed``, ``output_dir``.

    Returns:
        Combined result across all models, or ``None`` if no entries produced output.
    """
    device = cfg.get("device", "cpu")
    output_dir = Path(cfg.get("output_dir", "eval_output"))
    torch.manual_seed(cfg.get("seed", 42))
    # Manifest parsing already ran this; repeat it so programmatically built entries get
    # the same unique-name and cohort checks before any model is loaded.
    validate_validated_enhancer_cohorts(entries)
    _validate_cohort_tables(entries)

    scored_entries = []
    for entry in entries:
        logger.info("=" * 60)
        logger.info("Validated-enhancer evaluation: %s (model '%s')", entry.name, entry.model)
        source = build_score_source(entry.model, device=device)
        table = load_table(entry.enhancer_table)
        validate_validated_enhancer_entry(entry=entry, model=source, table=table)
        scored_entries.append(score_validated_enhancer_entry(entry=entry, model=source, table=table))

        source.close()
        del source
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    if not scored_entries:
        logger.warning("No validated-enhancer results produced — check manifest and data availability")
        return None

    return _finalize_scored_entries(scored_entries, output_dir)
