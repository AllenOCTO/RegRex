"""
RegRex: decoding the regex of regulatory DNA.

A modular deep learning toolkit for regulatory genomics. It provides tools to
train and evaluate sequence-to-function models, interpret their predictions
(attribution, in silico mutagenesis, motif analysis), design synthetic
cell-type-specific enhancers, and predict the effects of non-coding variants.
"""

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from .api import CheckpointInfo, Data, Model, StageResult, TargetMetadata, Task, TrainingExperiment, TrainingResult

if TYPE_CHECKING:
    from . import evaluation, generating, hub, models, training, utils

__version__ = "0.4.2"  # x-release-please-version

_MODULE_EXPORTS = ("evaluation", "generating", "hub", "models", "training", "utils")

__all__ = [
    "evaluation",
    "generating",
    "hub",
    "models",
    "training",
    "utils",
    "Data",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingExperiment",
    "TrainingResult",
    "StageResult",
    "CheckpointInfo",
]


def __getattr__(name: str) -> ModuleType:
    """Load existing module exports on access, without hiding dependency errors."""
    if name in _MODULE_EXPORTS:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy module exports in introspection."""
    return sorted(set(globals()) | set(__all__))
