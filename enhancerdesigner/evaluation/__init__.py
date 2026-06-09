"""Evaluation / benchmarking harness for trained sequence-to-function models."""

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.evaluation.manifest import EvalEntry, EvalManifest
from enhancerdesigner.evaluation.metrics_registry import METRIC_REGISTRY
from enhancerdesigner.evaluation.predictor import PredBundle, predict_and_cache

__all__ = [
    "EvalEntry",
    "EvalManifest",
    "METRIC_REGISTRY",
    "PredBundle",
    "predict_and_cache",
    "run_evaluation",
]
