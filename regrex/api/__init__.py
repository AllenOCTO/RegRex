"""Public Python API contracts; value records, metadata schemas and config-directory defaults are implemented."""

from __future__ import annotations

from ._config_context import set_config_dirs
from .data import Data, TargetMetadata
from .model import Model
from .task import Task
from .training import TrainingExperiment, TrainingResult, TrainingStageResult

__all__ = [
    "Data",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingExperiment",
    "TrainingResult",
    "TrainingStageResult",
    "set_config_dirs",
]
