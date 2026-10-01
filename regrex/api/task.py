"""Task declarations composed from Hydra ``task/`` configs or inline pieces.

A declaration records composed, uninstantiated configuration: the task-owned
``loss``, ``metrics`` and ``callbacks`` at the config root, and ``task`` settings
such as ``target_array`` and ``requires``. Model/Data compatibility filtering is
not implemented.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_error, _ConfigContext, _group_options
from regrex._config.task import _compose_task_config, _mapping, _merge_task_config
from regrex.utils.logger import setup_logger

from ._config_context import _capture_config_context
from ._contracts import _OMITTED, _Omitted

if TYPE_CHECKING:
    from .data import Data
    from .model import Model

logger = setup_logger(__name__)


class Task:
    """Describe a named Hydra task or inline configurable pieces.

    The ``task/`` config group, including external Hydra search paths, is the
    only registry. Declarations capture ``config_dirs`` once using
    ``set_config_dirs`` semantics and compose configuration without importing
    or instantiating losses, metrics or callbacks. Config-only tasks are
    exportable; a borrowed live loss module is kept by identity and makes the
    task non-exportable. Metrics accept only config names or recipe mappings,
    never live objects. Each run builds fresh metrics per phase and species
    rather than sharing accumulated state. Compatibility with a Model or Data is
    not checked here.
    """

    _context: _ConfigContext
    _config: DictConfig
    _live_loss: torch.nn.Module | None

    def __init__(
        self,
        config: str | None = None,
        *,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a named task or inline pieces such as loss, metrics and requirements.

        ``config`` names a ``task/`` option; ``None`` starts an inline declaration.
        ``loss`` and ``metrics`` take a config option name, which is composed from
        its group, or a recipe mapping, which replaces the whole component;
        ``loss`` may instead be a live ``torch.nn.Module``. ``callbacks`` maps
        callback names to a ``callbacks`` option name, a recipe mapping, or
        ``None`` to disable that callback; unnamed task callbacks are kept.
        ``name``, ``target_array`` and ``requires`` set the ``task`` node, as do
        other keys an external task config declares. Omitted parameters keep
        the composed config; an explicit ``None`` is written as null and fails
        where null is invalid.
        """
        self._declare(_capture_config_context(config_dirs), config, config_params)

    def _declare(self, context: _ConfigContext, config: str | None, params: Mapping[str, object]) -> None:
        base = _compose_task_config(config, context)
        self._set(context, base, params, source=f"task config {config!r}" if config else "inline task")

    def _set(self, context: _ConfigContext, base: dict[str, Any], params: Mapping[str, object], source: str) -> None:
        loss = params.get("loss")
        live_loss = loss if isinstance(loss, torch.nn.Module) else None
        if live_loss is not None:
            base.pop("loss", None)
            params = {key: value for key, value in params.items() if key != "loss"}
        config = _merge_task_config(base, params, context, source, has_live_loss=live_loss is not None)
        self._context = context
        self._live_loss = live_loss
        self._config = config

    @classmethod
    def list(
        cls,
        *,
        model: Model | None = None,
        data: Data | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> list[Task]:
        """List task configs using this call's captured config directories.

        Every ``task/`` config on that search path is listed, including nested
        ones such as ``task/lab/custom.yaml`` as ``lab/custom``. Filtering by
        ``model`` or ``data`` is not implemented and fails before any discovery.
        Unfiltered results are declarations, not compatibility checks; a task
        config that cannot be declared raises.
        """
        if model is not None or data is not None:
            message = (
                "Task.list(model=..., data=...) filtering is not implemented: task requirements and Data "
                "metadata contracts are incomplete. Call Task.list() without filters for unfiltered discovery."
            )
            logger.error(message)
            raise NotImplementedError(message)
        context = _capture_config_context(config_dirs)
        tasks = []
        for name in _group_options("task", context, nested=True):
            task = cls.__new__(cls)
            task._declare(context, name, {})
            tasks.append(task)
        return tasks

    @classmethod
    def from_yaml(cls, path: str | Path) -> Task:
        """Load reusable task YAML, preserving its recorded configuration and search directories.

        The file's ``hydra.searchpath`` is the only config-directory source;
        current global defaults and the working directory are not consulted.
        """
        loaded = OmegaConf.load(path)
        content = _mapping(loaded) if isinstance(loaded, DictConfig) else None
        hydra = content.pop("hydra", None) if content is not None else None
        if not isinstance(hydra, dict) or set(hydra) != {"searchpath"}:
            raise _config_error(
                ValueError,
                f"{path} is not exported task YAML: it must be a mapping whose 'hydra' entry records only "
                "'searchpath' (use [] for packaged configs). Write it with Task.to_yaml(path).",
            )
        task = cls.__new__(cls)
        task._set(_ConfigContext.from_searchpath(hydra["searchpath"]), content, {}, source=f"task YAML {str(path)!r}")
        return task

    def preview(self) -> Mapping[str, object]:
        """Describe ``config``, ``requires`` and ``exportable`` without building components.

        ``config`` is a fresh copy with lazy interpolations unresolved; a borrowed
        loss appears there as the live module. ``requires`` is ``None`` when the
        task declares no requirements, which is not a compatibility declaration.
        """
        config = _mapping(self._config)
        if self._live_loss is not None:
            config = {"loss": self._live_loss, **config}
        requires = OmegaConf.select(self._config, "task.requires")
        return {
            "config": config,
            "requires": None if requires is None else _mapping(requires),
            "exportable": self._live_loss is None,
        }

    def to_yaml(self, path: str | Path) -> Path:
        """Write reusable task YAML with captured search directories; reject live losses."""
        if self._live_loss is not None:
            raise _config_error(
                ValueError,
                f"This task borrows a live {type(self._live_loss).__name__} loss and is not exportable; "
                "declare the loss by config name or recipe mapping to write task YAML.",
            )
        export = OmegaConf.create({"hydra": {"searchpath": self._context.searchpath()}, **_mapping(self._config)})
        path = Path(path)
        OmegaConf.save(export, path, resolve=False)
        return path

    @property
    def loss(self) -> str | Mapping[str, object] | torch.nn.Module:
        """Return a copy of the composed loss recipe, or the borrowed live module itself."""
        if self._live_loss is not None:
            return self._live_loss
        return _mapping(self._config.loss)

    @property
    def metrics(self) -> str | Mapping[str, object]:
        """Return a copy of the metric recipes, built fresh per run, phase and species."""
        return _mapping(self._config.metrics)

    @property
    def target_array(self) -> str:
        """Return the explicitly selected target array name."""
        target_array = OmegaConf.select(self._config, "task.target_array")
        if target_array is None:
            raise _config_error(
                LookupError, "This task selects no target array; declare it with target_array=<array name>."
            )
        return target_array

    @property
    def requires(self) -> Mapping[str, object]:
        """Return a copy of the declared data, model and augmentation compatibility requirements.

        Raises ``LookupError`` when the task declares none; absence is not an
        empty, permissive requirement set.
        """
        requires = OmegaConf.select(self._config, "task.requires")
        if requires is None:
            raise _config_error(
                LookupError,
                f"{self!r} has no declared requirements; its compatibility is unknown, not unconstrained.",
            )
        return _mapping(requires)

    def __repr__(self) -> str:
        name = OmegaConf.select(self._config, "task.name")
        return f"Task({name!r})" if name is not None else "Task(<inline>)"
