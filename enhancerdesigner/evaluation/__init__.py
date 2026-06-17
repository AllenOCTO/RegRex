"""Evaluation / benchmarking harness for trained sequence-to-function models."""

from enhancerdesigner.evaluation.evaluator import EvaluationResults, run_evaluation
from enhancerdesigner.evaluation.manifest import (
    EvalEntry,
    EvalManifest,
    EvaluationManifest,
    ValidatedEnhancerEntry,
    ValidatedEnhancerManifest,
    load_validated_enhancer_entry,
)
from enhancerdesigner.evaluation.metrics_registry import METRIC_REGISTRY
from enhancerdesigner.evaluation.predictor import PredBundle, predict_and_cache
from enhancerdesigner.evaluation.prepare_manifest import (
    prepare_evaluation_manifest,
    prepare_validated_enhancer_eval,
)
from enhancerdesigner.evaluation.reporter import write_validated_enhancer_summary
from enhancerdesigner.evaluation.validated_enhancers import ValidatedEnhancerResult, run_validated_enhancer_eval

__all__ = [
    "EvalEntry",
    "EvalManifest",
    "EvaluationManifest",
    "EvaluationResults",
    "METRIC_REGISTRY",
    "PredBundle",
    "ValidatedEnhancerEntry",
    "ValidatedEnhancerManifest",
    "ValidatedEnhancerResult",
    "load_validated_enhancer_entry",
    "predict_and_cache",
    "prepare_evaluation_manifest",
    "prepare_validated_enhancer_eval",
    "run_evaluation",
    "run_validated_enhancer_eval",
    "write_validated_enhancer_summary",
]
