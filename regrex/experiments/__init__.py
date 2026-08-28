"""Reusable foundations for config-driven ``Experiment`` facades.

This package provides the shared building blocks (config composition, deterministic
scientific identity, output-directory resolution, provenance, and metadata-only preview
primitives), plus task-specific ``Experiment`` classes built on them, including
:class:`regrex.experiments.variant_effects.VariantEffectExperiment` and
:class:`regrex.experiments.interpretation.InterpretationExperiment`. Common experiment
classes are re-exported here; selected classes are also available as lazy top-level
``regrex`` imports.

``BenchmarkExperiment``/``BenchmarkPreview`` are imported from
:mod:`regrex.experiments.benchmark` directly rather than re-exported here: that module
imports back into :mod:`regrex.evaluation`, and :mod:`regrex.evaluation.cache_identity`
imports this package's :mod:`~regrex.experiments.identity` module, so re-exporting it here
would create an import cycle.
"""

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import (
    DEFAULT_EXCLUDED_KEY_NAMES,
    DEFAULT_EXCLUDED_PATHS,
    canonical_json,
    canonical_value,
    compute_experiment_id,
    resolve_config_for_identity,
    scientific_config_view,
)
from regrex.experiments.inference import InferenceExperiment, InferenceExperimentResult
from regrex.experiments.interpretation import InterpretationExperiment, InterpretationExperimentResult
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import (
    CompatibilityIssue,
    ExperimentPreview,
    NonSerializableInput,
    check_serializability,
    describe_serializability,
    is_json_safe,
)
from regrex.experiments.provenance import Provenance, build_provenance, write_provenance

__all__ = [
    "DEFAULT_EXCLUDED_KEY_NAMES",
    "DEFAULT_EXCLUDED_PATHS",
    "CompatibilityIssue",
    "ExperimentPreview",
    "InferenceExperiment",
    "InferenceExperimentResult",
    "InterpretationExperiment",
    "InterpretationExperimentResult",
    "NonSerializableInput",
    "Provenance",
    "build_provenance",
    "canonical_json",
    "canonical_value",
    "check_serializability",
    "compose_experiment_config",
    "compute_experiment_id",
    "describe_serializability",
    "is_json_safe",
    "resolve_config_for_identity",
    "resolve_output_dir",
    "scientific_config_view",
    "write_provenance",
]
