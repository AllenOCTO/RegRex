"""Public Python API contracts; value records, metadata schemas and config-directory defaults are implemented."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ._config_context import _set_default_config_dirs
from .data import Data, TargetMetadata
from .model import Model
from .task import Task
from .training import StageResult, TrainingExperiment, TrainingResult

__all__ = [
    "Data",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingExperiment",
    "TrainingResult",
    "StageResult",
    "set_config_dirs",
]


def set_config_dirs(config_dirs: Sequence[str | Path]) -> None:
    """Replace the global default directories for future named-config lookup calls.

    Each entry must be an existing local directory; relative paths resolve against
    the current working directory now. Directories are searched in order after the
    packaged configs, as Hydra searches ``hydra.searchpath``, so packaged configs win
    same-named collisions. Omitting a per-call ``config_dirs`` snapshots these
    defaults; an explicit sequence replaces them, with ``[]`` selecting packaged
    configs only. Changing defaults does not alter existing captures.

    Raises
    ------
    TypeError
        If *config_dirs* is ``None``, a single path rather than a sequence, or
        contains a non-path entry.
    ValueError, NotADirectoryError
        If an entry is empty, a URI, or not an existing directory.
    """
    _set_default_config_dirs(config_dirs)
