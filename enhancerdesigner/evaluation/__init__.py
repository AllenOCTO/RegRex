"""Evaluation / benchmarking harness for trained sequence-to-function models."""

from enhancerdesigner.evaluation.evaluator import run_evaluation
from enhancerdesigner.evaluation.manifest import (
    EvalEntry,
    EvalManifest,
    ValidatedEnhancerEntry,
    load_validated_enhancer_entry,
)
from enhancerdesigner.evaluation.metrics_registry import METRIC_REGISTRY
from enhancerdesigner.evaluation.predictor import PredBundle, predict_and_cache
from enhancerdesigner.evaluation.prepare_validated_enhancer_eval import prepare_validated_enhancer_eval
from enhancerdesigner.evaluation.validated_enhancers import ValidatedEnhancerResult, run_validated_enhancer_eval

__all__ = [
    "EvalEntry",
    "EvalManifest",
    "METRIC_REGISTRY",
    "PredBundle",
    "ValidatedEnhancerEntry",
    "ValidatedEnhancerResult",
    "load_validated_enhancer_entry",
    "predict_and_cache",
    "prepare_validated_enhancer_eval",
    "run_evaluation",
    "run_validated_enhancer_eval",
]
