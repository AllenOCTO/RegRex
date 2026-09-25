"""Task configuration contracts; discovery and composition are not implemented."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ._contracts import _unsupported

if TYPE_CHECKING:
    import torch
    from torchmetrics import MetricCollection

    from .data import Data
    from .model import Model


class Task:
    """Describe a named Hydra task or inline configurable pieces.

    The ``task/`` config group, including external Hydra search paths, is the
    only registry. Config-only inline tasks are exportable; live loss/metric
    components are executable only in future runtime work and are non-exportable.
    All operations currently raise NotImplementedError.
    """

    def __init__(self, config: str | None = None, **config_params: object) -> None:
        """Declare a named task or inline pieces such as loss, metrics and requirements."""
        _unsupported("Task")

    @classmethod
    def list(cls, *, model: Model | None = None, data: Data | None = None) -> list[Task]:
        """List task configs, optionally filtered by model/data compatibility."""
        _unsupported("Task.list")

    def preview(self) -> Mapping[str, object]:
        """Describe ``config``, ``requires`` and ``exportable`` without building components."""
        _unsupported("Task.preview")

    def to_yaml(self, path: str | Path) -> Path:
        """Write reusable task YAML and return its path; reject non-exportable live components."""
        _unsupported("Task.to_yaml")

    @property
    def loss(self) -> str | Mapping[str, object] | torch.nn.Module:
        """Return the loss config selection, inline config or borrowed live module."""
        _unsupported("Task.loss")

    @property
    def metrics(self) -> str | Mapping[str, object] | MetricCollection:
        """Return the metrics config selection, inline components or live collection."""
        _unsupported("Task.metrics")

    @property
    def target_array(self) -> str:
        """Return the explicitly selected target array name."""
        _unsupported("Task.target_array")

    @property
    def requires(self) -> Mapping[str, object]:
        """Return declared data, model and augmentation compatibility requirements."""
        _unsupported("Task.requires")
