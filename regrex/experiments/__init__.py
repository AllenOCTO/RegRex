"""Reusable foundations for config-driven ``Experiment`` facades.

This package currently provides the shared building blocks (config composition,
deterministic scientific identity, output-directory resolution, provenance, and
metadata-only preview primitives) used by task-specific ``Experiment`` classes added in
later slices. It does not yet define any ``Experiment`` subclasses.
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
