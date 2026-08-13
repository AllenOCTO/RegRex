"""Evaluation / benchmarking harness for trained sequence-to-function models."""

from regrex.evaluation.evaluator import EvaluationResults, run_evaluation
from regrex.evaluation.manifest import (
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
    load_validated_enhancer_entry,
)
from regrex.evaluation.metrics_registry import METRIC_REGISTRY
from regrex.evaluation.predictor import PredBundle, PredictionBundles, predict_and_cache
from regrex.evaluation.prepare_manifest import (
    prepare_evaluation_manifest,
    prepare_validated_enhancer_eval,
)
from regrex.evaluation.reporter import write_validated_enhancer_summary
from regrex.evaluation.validated_enhancers import ValidatedEnhancerResult, run_validated_enhancer_eval

__all__ = [
    "EvalEntry",
    "EvaluationManifest",
    "EvaluationResults",
    "METRIC_REGISTRY",
    "PredictionBundles",
    "PredBundle",
    "ValidatedEnhancerEntry",
    "ValidatedEnhancerResult",
    "load_validated_enhancer_entry",
    "predict_and_cache",
    "prepare_evaluation_manifest",
    "prepare_validated_enhancer_eval",
    "run_evaluation",
    "run_validated_enhancer_eval",
    "write_validated_enhancer_summary",
]
