"""
RegRex: decoding the regex of regulatory DNA.

A modular deep learning toolkit for regulatory genomics. It provides tools to
train and evaluate sequence-to-function models, interpret their predictions
(attribution, in silico mutagenesis, motif analysis), design synthetic
cell-type-specific enhancers, and predict the effects of non-coding variants.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import evaluation, experiments, generating, hub, models, training, utils
    from .api import (
        ContributionScores,
        Data,
        GenerationCollection,
        GenerationResult,
        Model,
        TargetMetadata,
        Task,
        TrainingResult,
        TrainingStageResult,
        VariantEffects,
        VariantProfiles,
        contributions,
        list_models,
        score_variants,
        set_config_dirs,
        variant_profiles,
    )

__version__ = "0.9.0"  # x-release-please-version

_MODULE_EXPORTS = ("evaluation", "experiments", "generating", "hub", "models", "training", "utils")
_API_EXPORTS = (
    "ContributionScores",
    "contributions",
    "Data",
    "GenerationCollection",
    "GenerationResult",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingResult",
    "TrainingStageResult",
    "list_models",
    "set_config_dirs",
    "VariantEffects",
    "VariantProfiles",
    "score_variants",
    "variant_profiles",
)

__all__ = [
    "evaluation",
    "experiments",
    "generating",
    "hub",
    "models",
    "training",
    "utils",
    "ContributionScores",
    "contributions",
    "Data",
    "GenerationCollection",
    "GenerationResult",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingResult",
    "TrainingStageResult",
    "list_models",
    "set_config_dirs",
    "VariantEffects",
    "VariantProfiles",
    "score_variants",
    "variant_profiles",
]


def __getattr__(name: str) -> object:
    """Load public modules and API declarations on access, without hiding dependency errors."""
    if name in _MODULE_EXPORTS:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _API_EXPORTS:
        exported = getattr(import_module(".api", __name__), name)
        globals()[name] = exported
        return exported
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the public exports and the module's dunder attributes."""
    dunders = {name for name in globals() if name.startswith("__") and name.endswith("__")}
    return sorted({*__all__, *dunders})
