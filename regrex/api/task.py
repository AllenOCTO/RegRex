"""Task declarations composed from Hydra ``task/`` configs or inline pieces.

A declaration records composed, uninstantiated configuration: the task-owned
``loss``, ``metrics`` and ``callbacks`` at the config root, and ``task`` settings
such as ``target_array`` and ``requires``. Discovery can filter tasks by Model or
Data metadata; ``regrex.experiments.TrainingTask`` is this same declaration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_error, _ConfigContext, _group_options
from regrex._config.facts import data_facts, model_facts
from regrex._config.obligations import Obligation
from regrex._config.recipes import Family, _compose_training, _evaluate, _export, _load, _obligations, _report
from regrex._config.requirements import overall
from regrex._config.task import _mapping, _merge_task_config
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
    rather than sharing accumulated state. Declaring a task does not check its
    compatibility with a Model or Data; filtered ``list`` does, from metadata.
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
        base = _compose_training(config, context)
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
        ones such as ``task/lab/custom.yaml`` as ``lab/custom``; a task config
        that cannot be declared raises. With ``model`` and/or ``data``, a task is
        kept only if every rule of its ``requires`` on the supplied sides passes,
        from metadata only: no component is built, no weights are loaded and no
        sequence or target values are read. ``FAIL`` and ``UNKNOWN`` exclude a
        task, and each exclusion is logged with its reasons and fixes. Filtering
        is not proof that a run binding them, with its augmentations and
        callbacks, is executable.
        """
        facts = _recipe_facts(model=model, data=data)
        context = _capture_config_context(config_dirs)
        tasks = []
        for name in _group_options("task", context, nested=True):
            task = cls.__new__(cls)
            task._declare(context, name, {})
            tasks.append(task)
        return _filtered("training", tasks, facts)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Task:
        """Load reusable task YAML, preserving its recorded configuration and search directories.

        The file's ``hydra.searchpath`` is the only config-directory source;
        current global defaults and the working directory are not consulted.
        """
        context, content = _load(path, "training")
        task = cls.__new__(cls)
        task._set(context, content, {}, source=f"task YAML {str(path)!r}")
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
        return _export(self._config, self._context, path)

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

    def _obligations(self) -> tuple[Obligation, ...]:
        """Return the value- and weight-dependent checks that executing this task must perform."""
        return _obligations("training", self._config, live_loss=self._live_loss)

    def __repr__(self) -> str:
        name = OmegaConf.select(self._config, "task.name")
        kind = type(self).__name__
        return f"{kind}({name!r})" if name is not None else f"{kind}(<inline>)"


def _recipe_facts(*, model: object, data: object) -> dict[str, Any]:
    """Project the supplied Model and Data into plain metadata facts for recipe discovery.

    Uses ``Model._preview()`` (and the class of an existing live module), ``Data.preview()``
    and each species' verified track IDs; never builds a model, loads weights or reads
    sequence or target values.
    """
    facts: dict[str, Any] = {}
    if model is not None:
        from .model import Model

        if not isinstance(model, Model):
            raise _config_error(TypeError, f"model must be a regrex.Model, got {type(model).__name__}.")
        preview = model._preview()
        module_type = type(model.module) if preview["live"] else None
        facts["model"] = model_facts(preview, module_type=module_type)
    if data is not None:
        from .data import Data

        if not isinstance(data, Data):
            raise _config_error(TypeError, f"data must be a regrex.Data, got {type(data).__name__}.")
        facts["data"] = data_facts(*_data_snapshot(data))
    return facts


def _data_snapshot(data: Data) -> tuple[dict[str, Any], dict[str, tuple[str, ...]]]:
    """Return ``Data.preview()`` and each species' selected track IDs, from metadata only."""
    preview = cast(dict[str, Any], data.preview())
    species = cast(Mapping[str, object], preview["species"])
    track_ids = {name: tuple(str(track) for track in data.select(species=name).tracks["track_id"]) for name in species}
    return preview, track_ids


def _filtered(family: Family, recipes: list[Any], facts: Mapping[str, Any]) -> list[Any]:
    """Keep the *recipes* whose rules on the supplied *facts* all pass; log each exclusion."""
    if not facts:
        return recipes
    kept = []
    for recipe in recipes:
        results = _evaluate(family, recipe._config, **facts)
        if overall(results) == "PASS":
            kept.append(recipe)
        else:
            logger.info(_report(repr(recipe), results))
    return kept
