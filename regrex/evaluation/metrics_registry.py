"""Metric registry for evaluation.

Provides a unified interface to compute metrics from both the training-time
``torchmetrics`` classes and additional NumPy-based metrics (Spearman, R², etc.).

Each :class:`MetricSpec` declares:
- ``engine``: ``"torchmetrics"`` (instantiate existing class) or ``"numpy"`` (pure function).
- ``input_view``: Which data view the metric operates on —
  ``"per_bin_masked"`` for ``(B, L, C)`` + mask, or ``"collapsed_scalar"`` for ``(N, C)``.
- ``higher_is_better``: For reporting / sorting.
- ``is_per_target``: Whether the metric returns ``(C,)`` per-target values.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from regrex.training.metrics import (
    ConcordanceCorrelationCoefficient,
    MaskedCosineSimilarity,
    MaskedMeanAbsoluteError,
    MaskedMeanSquaredError,
    MulticlassAUROCMetric,
    MulticlassAveragePrecisionMetric,
    MulticlassBalancedAccuracyMetric,
    MulticlassF1Metric,
    MulticlassMCCMetric,
    MultilabelAUROCMetric,
    MultilabelAveragePrecisionMetric,
    MultilabelF1Metric,
    PearsonCorrAcrossBatchPerTarget,
    PearsonCorrPerSequencePerTarget,
    ZeroPenaltyMetric,
)
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class MetricSpec:
    """Specification for a metric in the registry.

    Args:
        engine: ``"torchmetrics"`` or ``"numpy"``.
        input_view: ``"per_bin_masked"`` or ``"collapsed_scalar"``.
        higher_is_better: Whether higher values indicate better performance.
        is_per_target: Whether compute returns ``(C,)`` per-target or scalar.
        torchmetrics_class: Class to instantiate (for ``engine="torchmetrics"``).
        numpy_fn: Callable ``(preds, targets) -> float | np.ndarray`` (for ``engine="numpy"``).
        kwargs: Extra kwargs passed to the torchmetrics class constructor.
    """

    engine: str
    input_view: str
    higher_is_better: bool
    is_per_target: bool
    torchmetrics_class: type | None = None
    numpy_fn: Any = None
    kwargs: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# NumPy metric functions — operate on collapsed (N, C) arrays
# ---------------------------------------------------------------------------


def _spearman_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Spearman rank correlation per target across sequences.

    Args:
        preds: ``(N, C)`` predictions.
        targets: ``(N, C)`` targets.

    Returns:
        ``(C,)`` Spearman correlations.
    """
    from scipy.stats import spearmanr

    n_targets = preds.shape[1]
    correlations = np.zeros(n_targets)
    for c in range(n_targets):
        corr, _ = spearmanr(preds[:, c], targets[:, c])
        correlations[c] = corr if np.isfinite(corr) else 0.0
    return correlations


def _r2_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """R² (coefficient of determination) per target across sequences.

    Args:
        preds: ``(N, C)`` predictions.
        targets: ``(N, C)`` targets.

    Returns:
        ``(C,)`` R² values.
    """
    from sklearn.metrics import r2_score

    return r2_score(targets, preds, multioutput="raw_values")


def _log_mse_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Log-MSE per target (MSE in log1p space).

    Args:
        preds: ``(N, C)`` predictions (non-negative expected).
        targets: ``(N, C)`` targets (non-negative expected).

    Returns:
        ``(C,)`` log-MSE values.
    """
    log_preds = np.log1p(np.clip(preds, 0.0, None))
    log_targets = np.log1p(np.clip(targets, 0.0, None))
    return np.mean((log_preds - log_targets) ** 2, axis=0)


def _pearson_per_locus(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-locus (per-sequence) Pearson correlation across targets.

    Correlates across the C dimension for each sequence, then returns per-sequence values.

    Args:
        preds: ``(N, C)`` predictions.
        targets: ``(N, C)`` targets.

    Returns:
        ``(N,)`` per-locus Pearson correlations.
    """
    # Center across targets
    preds_c = preds - preds.mean(axis=1, keepdims=True)
    targets_c = targets - targets.mean(axis=1, keepdims=True)

    cov = np.sum(preds_c * targets_c, axis=1)
    pred_std = np.sqrt(np.sum(preds_c**2, axis=1))
    target_std = np.sqrt(np.sum(targets_c**2, axis=1))

    denom = pred_std * target_std
    corr = np.where(denom > 1e-8, cov / denom, 0.0)
    return np.nan_to_num(corr, nan=0.0)


def _pearson_normal_scores_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Normal-score Pearson correlation per target, without specificity centering.

    Rank-transforms both predictions and targets per target, maps to normal
    quantiles, then computes Pearson r.

    Args:
        preds: ``(N, C)`` predictions.
        targets: ``(N, C)`` targets.

    Returns:
        ``(C,)`` normal-score Pearson correlations.
    """
    from scipy.stats import norm, rankdata

    n_seqs, n_targets = preds.shape
    correlations = np.zeros(n_targets)

    for c in range(n_targets):
        # Rank-transform to quantiles
        pred_ranks = rankdata(preds[:, c]) / (n_seqs + 1)
        target_ranks = rankdata(targets[:, c]) / (n_seqs + 1)

        # Map to normal quantiles
        pred_qn = norm.ppf(pred_ranks)
        target_qn = norm.ppf(target_ranks)

        # Pearson r on quantile-normalized values
        pred_c = pred_qn - pred_qn.mean()
        target_c = target_qn - target_qn.mean()

        cov = np.sum(pred_c * target_c)
        denom = np.sqrt(np.sum(pred_c**2) * np.sum(target_c**2))
        correlations[c] = cov / denom if denom > 1e-8 else 0.0

    return np.nan_to_num(correlations, nan=0.0)


def _quantile_normalize_columns(values: np.ndarray) -> np.ndarray:
    """Match target-column distributions using mean sorted values and average ties."""
    reference = np.sort(values, axis=0).mean(axis=1)
    normalized = np.empty_like(values)
    for c in range(values.shape[1]):
        _, inverse, counts = np.unique(values[:, c], return_inverse=True, return_counts=True)
        starts = np.concatenate(([0], np.cumsum(counts[:-1])))
        normalized[:, c] = (np.add.reduceat(reference, starts) / counts)[inverse]
    return normalized


def _pearson_specificity_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Borzoi-style specificity Pearson per target across sequences.

    Independently log2(x + 1)-transform predictions and measurements, quantile
    normalize their target columns, then subtract each sequence's across-target
    mean before computing Pearson across sequences. This follows
    ``calico/borzoi``'s ``borzoi_test_genes.py`` gene-level evaluation.

    Args:
        preds: Finite, non-negative ``(N, C)`` predictions, N >= 2 and C >= 2.
        targets: Finite, non-negative ``(N, C)`` measurements in the same units.

    Returns:
        ``(C,)`` specificity correlations; zero (with a warning) when either
        residual column is constant and Pearson is undefined.
    """
    if preds.ndim != 2 or targets.shape != preds.shape or min(preds.shape) < 2:
        msg = "Specificity requires matching (N, C) arrays with at least two sequences and two targets"
        logger.error(msg)
        raise ValueError(msg)

    residuals = []
    nonconstant = []
    for name, values in (("predictions", preds), ("targets", targets)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            msg = f"Specificity requires finite, non-negative {name}; provide coverage-scale values"
            logger.error(msg)
            raise ValueError(msg)
        normalized = _quantile_normalize_columns(np.log1p(values.astype(np.float64)) / np.log(2.0))
        difference_scale = np.max(np.ptp(normalized, axis=1))
        # Removing a common reference first makes identical target profiles exactly zero.
        normalized -= normalized[:, :1].copy()
        normalized -= normalized.mean(axis=1, keepdims=True)
        normalized -= normalized.mean(axis=0, keepdims=True)
        column_scale = np.max(np.abs(normalized), axis=0)
        relative_spread = np.divide(
            column_scale, difference_scale, out=np.zeros_like(column_scale), where=difference_scale > 0
        )
        # Centering can leave a few rounding-error ULPs in a mathematically constant column.
        nonconstant.append(relative_spread > 8 * np.finfo(np.float64).eps)
        residuals.append(normalized)

    pred_c, target_c = residuals
    valid = nonconstant[0] & nonconstant[1]
    if not valid.all():
        logger.warning(
            "Specificity Pearson is undefined for %d targets with constant residuals; returning zero for those targets",
            np.count_nonzero(~valid),
        )
    pred_scale = np.max(np.abs(pred_c), axis=0)
    target_scale = np.max(np.abs(target_c), axis=0)
    pred_unit = np.divide(pred_c, pred_scale, out=np.zeros_like(pred_c), where=valid)
    target_unit = np.divide(target_c, target_scale, out=np.zeros_like(target_c), where=valid)
    denom = np.sqrt(np.sum(pred_unit**2, axis=0)) * np.sqrt(np.sum(target_unit**2, axis=0))
    correlations = np.divide(np.sum(pred_unit * target_unit, axis=0), denom, out=np.zeros(preds.shape[1]), where=valid)
    return np.clip(correlations, -1.0, 1.0)


def _pearson_proportion_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Correlate each target's share of total activity across sequences.

    Independently divide predictions and measurements by their across-target
    row totals, then compute Pearson across sequences for each target.

    Args:
        preds: Finite, non-negative ``(N, C)`` predictions, N >= 2 and C >= 2.
        targets: Matching measurements with comparable units across the C targets.

    Returns:
        ``(C,)`` correlations; zero (with a warning) when either share column
        is constant and Pearson is undefined.

    Raises:
        ValueError: If inputs are invalid or fewer than two sequences remain
            after excluding rows with zero prediction OR target totals.
            Exclusions use a common mask and their count is logged as a warning.
    """
    if preds.ndim != 2 or targets.shape != preds.shape or min(preds.shape) < 2:
        msg = "Proportion requires matching (N, C) arrays with at least two sequences and two targets"
        logger.error(msg)
        raise ValueError(msg)

    for name, values in (("predictions", preds), ("targets", targets)):
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            msg = f"Proportion requires finite, non-negative {name}; provide coverage-scale values"
            logger.error(msg)
            raise ValueError(msg)

    # For non-negative activities, a positive maximum also means a positive total.
    valid_rows = (preds.max(axis=1) > 0) & (targets.max(axis=1) > 0)
    if not valid_rows.all():
        logger.warning(
            "Proportion excludes %d sequences with zero prediction or target totals",
            np.count_nonzero(~valid_rows),
        )
    if np.count_nonzero(valid_rows) < 2:
        msg = "Proportion requires at least two valid sequences after excluding zero-total rows"
        logger.error(msg)
        raise ValueError(msg)

    centered_shares = []
    for values in (preds, targets):
        shares = values[valid_rows].astype(np.float64)
        # Scaling cancels in the ratio and prevents overflow in the row total.
        shares /= shares.max(axis=1, keepdims=True)
        shares /= shares.sum(axis=1, keepdims=True)
        # Compare each column's range to its own peak: row normalization can
        # make a constant share differ by a few floating-point rounding steps.
        peak = shares.max(axis=0)
        shares -= shares.min(axis=0)
        span = shares.max(axis=0)
        varying = span > (4 * np.finfo(shares.dtype).eps) * peak
        # Pearson is scale-invariant. Rescale before centering and squaring so
        # even shares of order 1e-200 retain their relative variation.
        np.divide(shares, span, out=shares, where=varying)
        shares[:, ~varying] = 0
        shares -= shares.mean(axis=0, keepdims=True)
        centered_shares.append(shares)

    pred_c, target_c = centered_shares
    denom = np.sqrt(np.sum(pred_c**2, axis=0)) * np.sqrt(np.sum(target_c**2, axis=0))
    valid = denom > 0
    if not valid.all():
        logger.warning(
            "Proportion Pearson is undefined for %d targets with constant shares; returning zero for those targets",
            np.count_nonzero(~valid),
        )
    correlations = np.divide(np.sum(pred_c * target_c, axis=0), denom, out=np.zeros(preds.shape[1]), where=valid)
    return np.clip(correlations, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

METRIC_REGISTRY: dict[str, MetricSpec] = {
    # --- TorchMetrics-based (training-compatible) ---
    "pearson_per_target": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=True,
        torchmetrics_class=PearsonCorrPerSequencePerTarget,
    ),
    "pearson_across_batch": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=True,
        torchmetrics_class=PearsonCorrAcrossBatchPerTarget,
    ),
    "mae": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=False,
        is_per_target=False,
        torchmetrics_class=MaskedMeanAbsoluteError,
    ),
    "mse": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=False,
        is_per_target=False,
        torchmetrics_class=MaskedMeanSquaredError,
    ),
    "cosine": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MaskedCosineSimilarity,
    ),
    "ccc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=True,
        torchmetrics_class=ConcordanceCorrelationCoefficient,
    ),
    "zero_penalty": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=False,
        is_per_target=False,
        torchmetrics_class=ZeroPenaltyMetric,
    ),
    # --- NumPy-based (collapsed scalar view) ---
    "spearman_per_target": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_spearman_per_target,
    ),
    "r2": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_r2_per_target,
    ),
    "log_mse": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=False,
        is_per_target=True,
        numpy_fn=_log_mse_per_target,
    ),
    "pearson_per_locus": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=False,
        numpy_fn=_pearson_per_locus,
    ),
    "pearson_normal_scores": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_pearson_normal_scores_per_target,
    ),
    "pearson_specificity": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_pearson_specificity_per_target,
    ),
    "pearson_proportion": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_pearson_proportion_per_target,
    ),
    # --- Classification (torchmetrics) — num_classes inferred from C at compute time.
    # Fed the (N, 1, C) logits view; the wrappers squeeze and activate internally.
    "multiclass_auroc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MulticlassAUROCMetric,
    ),
    "multiclass_auprc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MulticlassAveragePrecisionMetric,
    ),
    "multiclass_f1": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MulticlassF1Metric,
    ),
    "multiclass_mcc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MulticlassMCCMetric,
    ),
    "multiclass_balanced_accuracy": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MulticlassBalancedAccuracyMetric,
    ),
    "multilabel_auroc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MultilabelAUROCMetric,
    ),
    "multilabel_auprc": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MultilabelAveragePrecisionMetric,
    ),
    "multilabel_f1": MetricSpec(
        engine="torchmetrics",
        input_view="per_bin_masked",
        higher_is_better=True,
        is_per_target=False,
        torchmetrics_class=MultilabelF1Metric,
    ),
}


def compute_torchmetrics_metric(
    spec: MetricSpec,
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
    batch_size: int = 64,
) -> torch.Tensor:
    """Instantiate a torchmetrics metric and compute it on full prediction/target arrays.

    Feeds data in chunks of ``batch_size`` sequences to bound peak memory on large
    datasets; smaller values trade speed for lower memory (relevant for big models).

    Args:
        spec: Metric specification from the registry.
        preds: Full predictions ``(N, L, C)``.
        targets: Full targets ``(N, L, C)``.
        mask: Optional mask ``(N, L, C)``.
        batch_size: Number of sequences fed to the metric per update step.

    Returns:
        Computed metric value (scalar or ``(C,)``).
    """
    metric = spec.torchmetrics_class(**spec.kwargs).to(preds.device)
    n_seqs = preds.shape[0]

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        batch_mask = mask[start:end] if mask is not None else None
        metric.update(preds[start:end], targets[start:end], batch_mask)

    return metric.compute()


def compute_numpy_metric(
    spec: MetricSpec,
    preds: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray | float:
    """Compute a NumPy-based metric on collapsed scalar arrays.

    Args:
        spec: Metric specification from the registry.
        preds: ``(N, C)`` collapsed predictions.
        targets: ``(N, C)`` collapsed targets.

    Returns:
        Metric result — ``(C,)`` array or scalar float.
    """
    return spec.numpy_fn(preds, targets)


# ---------------------------------------------------------------------------
# Validated-enhancer metrics — operate on (N, C) score matrix + target_mask
# ---------------------------------------------------------------------------


def _validate_score_inputs(scores: torch.Tensor, target_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.ndim != 2:
        msg = f"Expected scores to have shape (N, C), got {tuple(scores.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if target_mask.shape != scores.shape:
        msg = f"Expected target_mask to have shape {tuple(scores.shape)}, got {tuple(target_mask.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    target_mask_bool = target_mask.bool()
    if not target_mask_bool.any(dim=1).all():
        msg = "Every row of target_mask must mark at least one target track"
        logger.error(msg)
        raise ValueError(msg)
    return scores.float(), target_mask_bool


def _best_target_scores(scores: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    """Max score across each row's target tracks."""
    masked = scores.masked_fill(~target_mask, float("-inf"))
    return masked.max(dim=1).values


@dataclass
class ValidatedEnhancerPerRow:
    """Per-row quantities derived once from a ``(N, C)`` score matrix + target mask.

    Every validated-enhancer metric is an aggregate of these tensors, so they are
    computed in a single pass and shared by both the summary aggregation and the
    per-row results table. All tensors are 1-D ``(N,)``: ``top1_hit`` / ``topk_hit``
    are bool, ``pred_top1`` / ``target_rank`` are long, the rest are float.
    """

    pred_top1: torch.Tensor
    top1_hit: torch.Tensor
    topk_hit: torch.Tensor
    target_scores: torch.Tensor
    target_rank: torch.Tensor
    target_rank_normalized: torch.Tensor
    specificity_ratio: torch.Tensor
    top1_top2_gap: torch.Tensor


def compute_validated_enhancer_per_row(
    scores: torch.Tensor, target_mask: torch.Tensor, topk: int = 5
) -> ValidatedEnhancerPerRow:
    """Compute every validated-enhancer per-row quantity in one validated pass.

    Validates the inputs once, then derives argmax/top-1 hit, top-k hit, best
    target score, raw + normalized target rank, specificity ratio, and top1-top2
    gap. For single-track models the rank/specificity collapse to 1.0 and the gap
    to 0.0 (the off-target comparison is undefined). Rows whose tracks are all
    targets get a specificity ratio of 1.0 (no off-target tracks to contrast).

    Args:
        scores: ``(N, C)`` predicted score matrix.
        target_mask: ``(N, C)`` bool mask, true where a column is a target track.
        topk: ``k`` for the top-k hit flag.
    """
    scores, target_mask = _validate_score_inputs(scores, target_mask)
    n_rows, n_tracks = scores.shape

    pred_top1 = scores.argmax(dim=1)
    top1_hit = target_mask[torch.arange(n_rows), pred_top1]

    k = max(1, min(int(topk), n_tracks))
    topk_idx = torch.topk(scores, k=k, dim=1).indices
    topk_hit = target_mask.gather(dim=1, index=topk_idx).any(dim=1)

    target_scores = _best_target_scores(scores, target_mask)
    target_rank = (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1

    if n_tracks == 1:
        target_rank_normalized = torch.ones(n_rows, dtype=torch.float32)
        specificity_ratio = torch.ones(n_rows, dtype=torch.float32)
        top1_top2_gap = torch.zeros(n_rows, dtype=torch.float32)
    else:
        target_rank_normalized = 1.0 - (target_rank.float() - 1.0) / float(n_tracks - 1)
        non_target_count = (~target_mask).sum(dim=1).float()
        rows_with_off_target = non_target_count > 0
        off_target_sum = scores.masked_fill(target_mask, 0.0).sum(dim=1)
        denom = torch.where(
            rows_with_off_target, off_target_sum / non_target_count.clamp(min=1.0), torch.ones_like(off_target_sum)
        ).clamp(min=1e-6)
        specificity_ratio = torch.where(rows_with_off_target, target_scores / denom, torch.ones_like(target_scores))
        top2_values = torch.topk(scores, k=2, dim=1).values
        top1_top2_gap = top2_values[:, 0] - top2_values[:, 1]

    return ValidatedEnhancerPerRow(
        pred_top1=pred_top1,
        top1_hit=top1_hit,
        topk_hit=topk_hit,
        target_scores=target_scores,
        target_rank=target_rank,
        target_rank_normalized=target_rank_normalized,
        specificity_ratio=specificity_ratio,
        top1_top2_gap=top1_top2_gap,
    )


def validated_enhancer_top1_accuracy(per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Top-1 accuracy: fraction of rows whose argmax falls on a target track."""
    return {"validated_enhancer_top1_accuracy": float(per_row.top1_hit.float().mean().item())}


def validated_enhancer_topk_accuracy(per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Top-k accuracy: fraction of rows with any target track in the top-k."""
    return {"validated_enhancer_topk_accuracy": float(per_row.topk_hit.float().mean().item())}


def validated_enhancer_target_rank(per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Mean and median normalized target rank (1.0 = best, 0.0 = worst)."""
    normalized = per_row.target_rank_normalized
    return {
        "validated_enhancer_target_rank_mean": float(normalized.mean().item()),
        "validated_enhancer_target_rank_median": float(normalized.median().item()),
    }


def validated_enhancer_specificity_ratio(per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Mean of max(target) / mean(non-target) per row."""
    return {"validated_enhancer_specificity_ratio": float(per_row.specificity_ratio.mean().item())}


def validated_enhancer_top1_top2_gap(per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Mean and worst-case (min) margin between the top-1 and top-2 scores per row.

    Captures model confidence: large gaps mean the top track is well-separated
    from the runner-up.
    """
    gap = per_row.top1_top2_gap
    return {
        "validated_enhancer_top1_top2_gap_mean": float(gap.mean().item()),
        "validated_enhancer_top1_top2_gap_min": float(gap.min().item()),
    }


@dataclass
class ValidatedEnhancerMetricSpec:
    """Specification for a validated-enhancer metric, mirroring :class:`MetricSpec`.

    Args:
        fn: Aggregator mapping per-row quantities to ``{metric_key: value}``.
        higher_is_better: Whether higher values indicate better performance
            (for reporting / sorting).
    """

    fn: Callable[[ValidatedEnhancerPerRow], dict[str, float]]
    higher_is_better: bool


_VALIDATED_ENHANCER_METRICS: dict[str, ValidatedEnhancerMetricSpec] = {
    "validated_enhancer_top1_accuracy": ValidatedEnhancerMetricSpec(validated_enhancer_top1_accuracy, True),
    "validated_enhancer_topk_accuracy": ValidatedEnhancerMetricSpec(validated_enhancer_topk_accuracy, True),
    "validated_enhancer_target_rank": ValidatedEnhancerMetricSpec(validated_enhancer_target_rank, True),
    "validated_enhancer_specificity_ratio": ValidatedEnhancerMetricSpec(validated_enhancer_specificity_ratio, True),
    "validated_enhancer_top1_top2_gap": ValidatedEnhancerMetricSpec(validated_enhancer_top1_top2_gap, True),
}


def compute_validated_enhancer_metric(metric_name: str, per_row: ValidatedEnhancerPerRow) -> dict[str, float]:
    """Aggregate one validated-enhancer metric from precomputed per-row quantities.

    Args:
        metric_name: One of the ``validated_enhancer_*`` metric names.
        per_row: Per-row quantities from :func:`compute_validated_enhancer_per_row`.

    Returns:
        Dict mapping metric key(s) to float values.

    Raises:
        ValueError: If ``metric_name`` is not a known validated-enhancer metric.
    """
    if metric_name not in _VALIDATED_ENHANCER_METRICS:
        available = sorted(_VALIDATED_ENHANCER_METRICS)
        msg = f"Unknown validated-enhancer metric '{metric_name}'. Available: {available}"
        logger.error(msg)
        raise ValueError(msg)
    return _VALIDATED_ENHANCER_METRICS[metric_name].fn(per_row)
