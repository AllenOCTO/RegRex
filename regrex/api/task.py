"""Task configuration contracts; discovery and composition are not implemented."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import torch

    from .data import Data
    from .model import Model


class Task:
    """Describe a named Hydra task or inline configurable pieces.

    The ``task/`` config group, including external Hydra search paths, is the
    only registry. Named declarations capture ``config_dirs`` using
    ``set_config_dirs`` semantics. Config-only inline tasks are exportable;
    live losses are non-exportable. Metrics accept only config names or recipe
    mappings, never live objects. Each run builds fresh metrics per phase and
    species rather than sharing accumulated state.
    All operations currently raise NotImplementedError.
    """

    def __init__(
        self,
        config: str | None = None,
        *,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a named task or inline pieces such as loss, metrics and requirements."""
        _unsupported("Task")

    @classmethod
    def list(
        cls,
        *,
        model: Model | None = None,
        data: Data | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> list[Task]:
        """List compatible task configs using this call's captured config directories."""
        _unsupported("Task.list")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Task:
        """Load reusable task YAML, preserving its recorded configuration and search directories."""
        _unsupported("Task.from_yaml")

    def preview(self) -> Mapping[str, object]:
        """Describe ``config``, ``requires`` and ``exportable`` without building components."""
        _unsupported("Task.preview")

    def to_yaml(self, path: str | Path) -> Path:
        """Write reusable task YAML with captured search directories; reject live losses."""
        _unsupported("Task.to_yaml")

    @property
    def loss(self) -> str | Mapping[str, object] | torch.nn.Module:
        """Return the loss config selection, inline config or borrowed live module."""
        _unsupported("Task.loss")

    @property
    def metrics(self) -> str | Mapping[str, object]:
        """Return metric recipes, built fresh per run, phase and species; live objects are invalid."""
        _unsupported("Task.metrics")

    @property
    def target_array(self) -> str:
        """Return the explicitly selected target array name."""
        _unsupported("Task.target_array")

    @property
    def requires(self) -> Mapping[str, object]:
        """Return declared data, model and augmentation compatibility requirements."""
        _unsupported("Task.requires")
