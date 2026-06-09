"""Metrics registry for evaluation harness tasks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

# Metric function signature:
# scores: (N, T), target_idx: (N,), topk: top-k cutoff parameter.
MetricFn = Callable[[torch.Tensor, torch.Tensor, int], dict[str, float]]


@dataclass(frozen=True)
class MetricSpec:
    """Specification for an evaluation metric."""

    name: str
    fn: MetricFn
    engine: str
    input_view: str


def _validate_inputs(scores: torch.Tensor, target_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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


def validated_enhancer_top1_accuracy(scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5) -> dict[str, float]:
    """Top-1 accuracy over rows of a ``(N, T)`` score matrix."""
    _ = topk
    scores, target_idx = _validate_inputs(scores, target_idx)
    pred_idx = scores.argmax(dim=1)
    return {"validated_enhancer_top1_accuracy": float((pred_idx == target_idx).float().mean().item())}


def validated_enhancer_topk_accuracy(scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5) -> dict[str, float]:
    """Top-k accuracy over rows of a ``(N, T)`` score matrix."""
    scores, target_idx = _validate_inputs(scores, target_idx)
    k = max(1, min(int(topk), scores.shape[1]))
    topk_idx = torch.topk(scores, k=k, dim=1).indices
    match = (topk_idx == target_idx.unsqueeze(1)).any(dim=1)
    return {"validated_enhancer_topk_accuracy": float(match.float().mean().item())}


def validated_enhancer_target_rank(scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5) -> dict[str, float]:
    """Mean/median normalized target rank (1.0 best, 0.0 worst)."""
    _ = topk
    scores, target_idx = _validate_inputs(scores, target_idx)
    normalized = _normalized_target_ranks(scores, target_idx)
    return {
        "validated_enhancer_target_rank_mean": float(normalized.mean().item()),
        "validated_enhancer_target_rank_median": float(normalized.median().item()),
    }


def validated_enhancer_specificity_ratio(
    scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5
) -> dict[str, float]:
    """Mean target/non-target ratio with denominator clamping for stability."""
    _ = topk
    scores, target_idx = _validate_inputs(scores, target_idx)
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


METRICS: dict[str, MetricSpec] = {
    "validated_enhancer_top1_accuracy": MetricSpec(
        name="validated_enhancer_top1_accuracy",
        fn=validated_enhancer_top1_accuracy,
        engine="numpy",
        input_view="scores: (N, T), target_idx: (N,)",
    ),
    "validated_enhancer_topk_accuracy": MetricSpec(
        name="validated_enhancer_topk_accuracy",
        fn=validated_enhancer_topk_accuracy,
        engine="numpy",
        input_view="scores: (N, T), target_idx: (N,)",
    ),
    "validated_enhancer_target_rank": MetricSpec(
        name="validated_enhancer_target_rank",
        fn=validated_enhancer_target_rank,
        engine="numpy",
        input_view="scores: (N, T), target_idx: (N,)",
    ),
    "validated_enhancer_specificity_ratio": MetricSpec(
        name="validated_enhancer_specificity_ratio",
        fn=validated_enhancer_specificity_ratio,
        engine="numpy",
        input_view="scores: (N, T), target_idx: (N,)",
    ),
}


def compute_metric(metric_name: str, scores: torch.Tensor, target_idx: torch.Tensor, topk: int = 5) -> dict[str, float]:
    """Compute a registered metric by name."""
    if metric_name not in METRICS:
        available = sorted(METRICS)
        msg = f"Unknown metric '{metric_name}'. Available metrics: {available}"
        logger.error(msg)
        raise ValueError(msg)
    return METRICS[metric_name].fn(scores, target_idx, topk)
