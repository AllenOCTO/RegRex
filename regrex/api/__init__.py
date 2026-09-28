"""Public Python API contracts; only value records and metadata schemas are implemented."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ._contracts import _unsupported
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


def set_config_dirs(config_dirs: Sequence[str | Path]) -> None:
    """Declare global default directories for future named-config lookup calls.

    Omitting a per-call ``config_dirs`` snapshots these defaults; an explicit
    sequence replaces them, with [] selecting packaged configs only. Changing
    defaults does not alter existing declarations. Preserve directory order
    under Hydra's search semantics and export captured dirs as ``hydra.searchpath``.
    This contract-only operation does not yet store global state.
    """
    _unsupported("set_config_dirs")
