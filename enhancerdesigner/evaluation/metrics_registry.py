"""Metric registry for evaluation.

Provides a unified interface to compute metrics from both the training-time
``torchmetrics`` classes and additional NumPy-based metrics (Spearman, R², etc.).

Each :class:`MetricSpec` declares:
- ``engine``: ``"torchmetrics"`` (instantiate existing class) or ``"numpy"`` (pure function).
- ``input_view``: Which data view the metric operates on —
  ``"per_bin_masked"`` for ``(B, L, C)`` + mask, or ``"collapsed_scalar"`` for ``(N, C)``.
- ``higher_is_better``: For reporting / sorting.
- ``is_per_target``: Whether the metric returns ``[C]`` per-target values.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from enhancerdesigner.training.metrics import (
    ConcordanceCorrelationCoefficient,
    MaskedCosineSimilarity,
    MaskedMeanAbsoluteError,
    MaskedMeanSquaredError,
    PearsonCorrAcrossBatchPerTarget,
    PearsonCorrPerSequencePerTarget,
    ZeroPenaltyMetric,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class MetricSpec:
    """Specification for a metric in the registry.

    Args:
        engine: ``"torchmetrics"`` or ``"numpy"``.
        input_view: ``"per_bin_masked"`` or ``"collapsed_scalar"``.
        higher_is_better: Whether higher values indicate better performance.
        is_per_target: Whether compute returns ``[C]`` per-target or scalar.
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
    ss_res = np.sum((targets - preds) ** 2, axis=0)
    ss_tot = np.sum((targets - targets.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = np.where(ss_tot > 1e-8, 1.0 - ss_res / ss_tot, 0.0)
    return r2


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


def _pearson_qn_centered_per_target(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Quantile-normalized centered Pearson correlation per target.

    Rank-transforms both predictions and targets per target, maps to normal
    quantiles, then computes Pearson r.

    Args:
        preds: ``(N, C)`` predictions.
        targets: ``(N, C)`` targets.

    Returns:
        ``(C,)`` QN-centered Pearson correlations.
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
    "pearson_qn_centered": MetricSpec(
        engine="numpy",
        input_view="collapsed_scalar",
        higher_is_better=True,
        is_per_target=True,
        numpy_fn=_pearson_qn_centered_per_target,
    ),
}


def compute_torchmetrics_metric(
    spec: MetricSpec,
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """Instantiate a torchmetrics metric and compute it on full prediction/target arrays.

    Feeds data in batches of 64 to avoid OOM on large datasets.

    Args:
        spec: Metric specification from the registry.
        preds: Full predictions ``(N, L, C)``.
        targets: Full targets ``(N, L, C)``.
        mask: Optional mask ``(N, L, C)``.

    Returns:
        Computed metric value (scalar or ``[C]``).
    """
    metric = spec.torchmetrics_class(**spec.kwargs).to(preds.device)
    batch_size = 64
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
# Validated-enhancer metrics — operate on (N, T) score matrix + target_idx
# ---------------------------------------------------------------------------


def _validate_score_inputs(scores: torch.Tensor, target_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if scores.ndim != 2:
        msg = f"Expected scores to have shape (N, T), got {tuple(scores.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if target_idx.ndim != 1:
        msg = f"Expected target_idx to have shape (N,), got {tuple(target_idx.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if scores.shape[0] != target_idx.shape[0]:
        msg = f"scores and target_idx must have same N dimension, got {scores.shape[0]} and {target_idx.shape[0]}"
        logger.error(msg)
        raise ValueError(msg)
    return scores.float(), target_idx.long()


def _normalized_target_ranks(scores: torch.Tensor, target_idx: torch.Tensor) -> torch.Tensor:
    target_scores = scores[torch.arange(scores.shape[0]), target_idx]
    better_counts = (scores > target_scores.unsqueeze(1)).sum(dim=1).float()
    rank = better_counts + 1.0
    if scores.shape[1] == 1:
        return torch.ones_like(rank)
    return 1.0 - (rank - 1.0) / float(scores.shape[1] - 1)


def validated_enhancer_top1_accuracy(
    scores: torch.Tensor, target_idx: torch.Tensor, _topk: int = 5
) -> dict[str, float]:
    """Top-1 accuracy over rows of a ``(N, T)`` score matrix.

    Args:
        scores: ``(N, T)`` predicted scores.
        target_idx: ``(N,)`` target track indices.
        _topk: Unused; present for uniform signature.

    Returns:
        Dict with key ``validated_enhancer_top1_accuracy``.
    """
    scores, target_idx = _validate_score_inputs(scores, target_idx)
    pred_idx = scores.argmax(dim=1)
    return {"validated_enhancer_top1_accuracy": float((pred_idx == target_idx).float().mean().item())}


def validated_enhancer_topk_accuracy(
    scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5
) -> dict[str, float]:
    """Top-k accuracy over rows of a ``(N, T)`` score matrix.

    Args:
        scores: ``(N, T)`` predicted scores.
        target_idx: ``(N,)`` target track indices.
        topk: Number of top predictions to consider.

    Returns:
        Dict with key ``validated_enhancer_topk_accuracy``.
    """
    scores, target_idx = _validate_score_inputs(scores, target_idx)
    k = max(1, min(int(topk), scores.shape[1]))
    topk_idx = torch.topk(scores, k=k, dim=1).indices
    match = (topk_idx == target_idx.unsqueeze(1)).any(dim=1)
    return {"validated_enhancer_topk_accuracy": float(match.float().mean().item())}


def validated_enhancer_target_rank(
    scores: torch.Tensor, target_idx: torch.Tensor, _topk: int = 5
) -> dict[str, float]:
    """Mean/median normalized target rank (1.0 = best, 0.0 = worst).

    Args:
        scores: ``(N, T)`` predicted scores.
        target_idx: ``(N,)`` target track indices.
        _topk: Unused; present for uniform signature.

    Returns:
        Dict with keys ``validated_enhancer_target_rank_mean`` and
        ``validated_enhancer_target_rank_median``.
    """
    scores, target_idx = _validate_score_inputs(scores, target_idx)
    normalized = _normalized_target_ranks(scores, target_idx)
    return {
        "validated_enhancer_target_rank_mean": float(normalized.mean().item()),
        "validated_enhancer_target_rank_median": float(normalized.median().item()),
    }


def validated_enhancer_specificity_ratio(
    scores: torch.Tensor, target_idx: torch.Tensor, _topk: int = 5
) -> dict[str, float]:
    """Mean target / non-target score ratio with denominator clamping.

    Args:
        scores: ``(N, T)`` predicted scores.
        target_idx: ``(N,)`` target track indices.
        _topk: Unused; present for uniform signature.

    Returns:
        Dict with key ``validated_enhancer_specificity_ratio``.
    """
    scores, target_idx = _validate_score_inputs(scores, target_idx)
    n_rows, n_tracks = scores.shape
    target_scores = scores[torch.arange(n_rows), target_idx]
    if n_tracks == 1:
        ratio = torch.ones_like(target_scores)
    else:
        off_target = scores.sum(dim=1) - target_scores
        denom = off_target / float(n_tracks - 1)
        denom = torch.clamp(denom, min=1e-6)
        ratio = target_scores / denom
    return {"validated_enhancer_specificity_ratio": float(ratio.mean().item())}


_VALIDATED_ENHANCER_METRIC_FNS: dict = {
    "validated_enhancer_top1_accuracy": validated_enhancer_top1_accuracy,
    "validated_enhancer_topk_accuracy": validated_enhancer_topk_accuracy,
    "validated_enhancer_target_rank": validated_enhancer_target_rank,
    "validated_enhancer_specificity_ratio": validated_enhancer_specificity_ratio,
}


def compute_metric(metric_name: str, scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5) -> dict[str, float]:
    """Compute a validated-enhancer metric by name.

    Args:
        metric_name: One of the ``validated_enhancer_*`` metric names.
        scores: ``(N, T)`` predicted score matrix.
        target_idx: ``(N,)`` target track index per row.
        topk: ``k`` for top-k accuracy.

    Returns:
        Dict mapping metric key(s) to float values.

    Raises:
        ValueError: If ``metric_name`` is not a known validated-enhancer metric.
    """
    if metric_name not in _VALIDATED_ENHANCER_METRIC_FNS:
        available = sorted(_VALIDATED_ENHANCER_METRIC_FNS)
        msg = f"Unknown validated-enhancer metric '{metric_name}'. Available: {available}"
        logger.error(msg)
        raise ValueError(msg)
    return _VALIDATED_ENHANCER_METRIC_FNS[metric_name](scores, target_idx, topk)
