"""Public Python API contracts; value records, metadata schemas and config-directory defaults are implemented."""

from __future__ import annotations

from ._config_context import set_config_dirs
from .attribution import ContributionScores, contributions
from .data import Data, TargetMetadata
from .model import Model
from .task import Task
from .training import TrainingResult, TrainingStageResult

__all__ = [
    "ContributionScores",
    "contributions",
    "Data",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingResult",
    "TrainingStageResult",
    "set_config_dirs",
]
