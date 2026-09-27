"""Task declarations composed from Hydra ``task/`` configs or inline pieces.

A declaration records composed, uninstantiated configuration: the task-owned
``loss``, ``metrics`` and ``callbacks`` at the config root, and ``task`` settings
such as ``target_array`` and ``requires``. Model/Data compatibility filtering is
not implemented.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from regrex._config import _compose_config, _config_error, _ConfigContext, _group_options
from regrex.utils.logger import setup_logger

from ._config_context import _capture_config_context
from ._contracts import _OMITTED, _Omitted

if TYPE_CHECKING:
    from .data import Data
    from .model import Model

logger = setup_logger(__name__)

# Root-level components owned by a task; the rest live under the ``task`` node.
_COMPONENT_KEYS = ("loss", "metrics", "callbacks")
_TASK_KEYS = ("name", "target_array", "requires")
# Config option names and callback keys become Hydra override strings.
_OPTION_NAME = re.compile(r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*")
_CALLBACK_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLAIN_SCALARS = (str, int, float, bool, type(None))


def _option_name(value: object, what: str) -> str:
    is_yaml = str(value).endswith((".yaml", ".yml"))
    if not isinstance(value, str) or _OPTION_NAME.fullmatch(value) is None or is_yaml:
        hint = " Load exported task YAML with Task.from_yaml(path)." if is_yaml else ""
        raise _config_error(
            TypeError if not isinstance(value, str) else ValueError,
            f"{what} must be a Hydra config option name such as 'mse' or 'lab/custom', got {value!r}.{hint}",
        )
    return value


def _plain(value: object, where: str, *, metrics: bool = False) -> object:
    """Return *value* as plain config containers; reject live objects anywhere inside it."""
    if isinstance(value, DictConfig | ListConfig):
        return OmegaConf.to_container(value, resolve=False)
    if isinstance(value, _PLAIN_SCALARS):
        return value
    if isinstance(value, Mapping):
        plain = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _config_error(TypeError, f"{where} keys must be strings, got {key!r}.")
            plain[key] = _plain(item, f"{where}.{key}", metrics=metrics)
        return plain
    if isinstance(value, list | tuple):
        return [_plain(item, f"{where}[{index}]", metrics=metrics) for index, item in enumerate(value)]
    if metrics:
        message = (
            f"{where} is a live {type(value).__name__} object. Task metrics accept only a metrics config name "
            "or recipe mappings such as {'_target_': 'regrex.training.metrics.MaskedMeanSquaredError'}; "
            "every run builds fresh metric instances."
        )
    else:
        message = f"{where} is a live {type(value).__name__} object; task configuration accepts only config values."
    raise _config_error(TypeError, message)


def _mapping(node: object) -> dict[str, Any]:
    """Return an OmegaConf mapping node as a fresh plain dict with interpolations unresolved."""
    return cast(dict[str, Any], OmegaConf.to_container(node, resolve=False))


def _recipe(value: object, where: str, *, metrics: bool = False) -> dict[str, object]:
    plain = _plain(value, where, metrics=metrics)
    if not isinstance(plain, dict):
        raise _config_error(TypeError, f"{where} must be a config option name or a recipe mapping, got {value!r}.")
    return plain


def _compose_option(group: str, package: str, name: str, context: _ConfigContext) -> object:
    """Compose one *group* option under *context*, returning the node at *package*."""
    cfg = _compose_config(overrides=[f"+{group}@{package}={name}"], context=context)
    node = OmegaConf.select(cfg, package)
    return OmegaConf.to_container(node, resolve=False) if isinstance(node, DictConfig | ListConfig) else node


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
        if config is not None:
            config = _option_name(config, "Task config")
        self._declare(_capture_config_context(config_dirs), config, config_params)

    def _declare(self, context: _ConfigContext, config: str | None, params: Mapping[str, object]) -> None:
        base: dict[str, Any] = {}
        if config is not None:
            composed = _compose_config(overrides=[f"+task={config}"], context=context)
            base = _mapping(composed)
        self._set(context, base, params, source=f"task config {config!r}" if config else "inline task")

    def _set(self, context: _ConfigContext, base: dict[str, Any], params: Mapping[str, object], source: str) -> None:
        task_keys = self._task_keys(base, params, source)
        live_loss = None
        for key, value in params.items():
            if value is None and key in {*_COMPONENT_KEYS, *_TASK_KEYS}:
                hints = {
                    "requires": " Omit it to keep the configured requirements.",
                    "callbacks": " Disable one callback with callbacks={name: None}.",
                }
                raise _config_error(TypeError, f"Task parameter {key!r} cannot be None.{hints.get(key, '')}")
            if key == "loss" and isinstance(value, torch.nn.Module):
                live_loss = value
                base.pop("loss", None)
            elif key in ("loss", "metrics"):
                if isinstance(value, str):
                    base[key] = _compose_option(key, key, _option_name(value, key), context)
                else:
                    base[key] = _recipe(value, key, metrics=key == "metrics")
            elif key == "callbacks":
                base["callbacks"] = self._callbacks(self._referenced(base, "callbacks", source), value, context, source)
            elif key in task_keys:
                base.setdefault("task", {})[key] = _plain(value, key)
            else:
                base[key] = _plain(value, key)

        config = OmegaConf.create(base)
        OmegaConf.set_readonly(config, True)
        self._validate(base, config, live_loss, source)
        self._context = context
        self._live_loss = live_loss
        self._config = config

    @staticmethod
    def _task_keys(base: dict[str, Any], params: Mapping[str, object], source: str) -> set[str]:
        """Reject unknown *params* for *base*; return the parameters that belong under ``task``.

        Keys an external config declares at its root or under ``task`` are parameters too.
        """
        task_node = base.setdefault("task", {})
        if not isinstance(task_node, dict):
            raise _config_error(TypeError, f"{source}: 'task' must be a mapping, got {task_node!r}.")
        if not task_node:
            del base["task"]
        task_keys = {*_TASK_KEYS, *task_node}
        extra_root = set(base) - {"task", *_COMPONENT_KEYS}
        ambiguous = extra_root & (task_keys - set(_TASK_KEYS))
        if ambiguous:
            raise _config_error(ValueError, f"{source} declares {sorted(ambiguous)} both at the root and under 'task'.")
        allowed = {*_COMPONENT_KEYS, *task_keys, *extra_root}
        unknown = sorted(set(params) - allowed)
        if unknown:
            suggestions = {key: difflib.get_close_matches(key, allowed, n=1) for key in unknown}
            hints = "".join(f" Did you mean {match[0]!r} for {key!r}?" for key, match in suggestions.items() if match)
            raise _config_error(
                TypeError,
                f"Unknown Task parameter(s) {unknown} for {source}; valid parameters are {sorted(allowed)}.{hints}",
            )
        return task_keys

    @staticmethod
    def _referenced(base: dict[str, Any], key: str, source: str) -> object:
        """Return ``base[key]``, replacing a whole-value reference by the mapping it names in *base*.

        Only that reference is resolved; interpolations inside the mapping stay unresolved.
        """
        value = base.get(key)
        if not isinstance(value, str):
            return value
        try:
            node = OmegaConf.create(base)[key]
        except InterpolationResolutionError as exc:
            raise _config_error(ValueError, f"{source}: {key} must resolve within the task config; {exc}") from exc
        return _mapping(node) if isinstance(node, DictConfig) else value

    @staticmethod
    def _callbacks(current: object, value: object, context: _ConfigContext, source: str) -> dict[str, object]:
        if not isinstance(value, Mapping):
            raise _config_error(TypeError, f"callbacks must map callback names to configs, got {value!r}.")
        if current is None:
            current = {}
        if not isinstance(current, dict):
            raise _config_error(TypeError, f"{source}: 'callbacks' must be a mapping, got {current!r}.")
        callbacks = dict(current)
        for key, entry in value.items():
            if not isinstance(key, str) or _CALLBACK_KEY.fullmatch(key) is None:
                raise _config_error(ValueError, f"Callback names must be identifiers, got {key!r}.")
            if isinstance(entry, str):
                callbacks[key] = _compose_option("callbacks", f"callbacks.{key}", _option_name(entry, key), context)
            elif entry is None:
                callbacks[key] = None
            else:
                callbacks[key] = _recipe(entry, f"callbacks.{key}")
        return callbacks

    @staticmethod
    def _validate(base: Mapping[str, Any], config: DictConfig, live_loss: torch.nn.Module | None, source: str) -> None:
        """Type-check the declared structure of *config*, composed from the plain *base*.

        Each structural value's own interpolation is resolved within *config* before
        its type is checked; interpolations nested inside it stay unresolved.
        """

        def resolved(parent: DictConfig, key: str, path: str) -> object:
            try:
                return parent[key]
            except InterpolationResolutionError as exc:
                raise _config_error(ValueError, f"{source}: {path} must resolve within the task config; {exc}") from exc

        if live_loss is None and not ("loss" in base and isinstance(resolved(config, "loss", "loss"), DictConfig)):
            raise _config_error(
                ValueError,
                f"{source} declares no loss recipe (got {base.get('loss')!r}); pass loss=<loss config name>, "
                "a recipe mapping or a torch.nn.Module.",
            )
        if not ("metrics" in base and isinstance(resolved(config, "metrics", "metrics"), DictConfig)):
            raise _config_error(
                ValueError,
                f"{source} declares no metrics recipe (got {base.get('metrics')!r}); "
                "pass metrics=<metrics config name> or a recipe mapping.",
            )
        if "callbacks" in base:
            callbacks = resolved(config, "callbacks", "callbacks")
            if not isinstance(callbacks, DictConfig) or not all(
                entry is None or isinstance(entry, DictConfig)
                for entry in (resolved(callbacks, name, f"callbacks.{name}") for name in map(str, callbacks))
            ):
                raise _config_error(
                    TypeError,
                    f"{source}: callbacks must map names to recipe mappings or null, got {base['callbacks']!r}.",
                )
        task_node = base.get("task", {})
        for key, expected in (("name", str), ("target_array", str), ("requires", DictConfig)):
            if key not in task_node:
                continue
            value = resolved(config.task, key, f"task.{key}")
            if not (isinstance(value, expected) and value != ""):
                kind = "a mapping" if expected is DictConfig else "a non-empty string"
                raise _config_error(TypeError, f"{source}: task.{key} must be {kind}, got {task_node[key]!r}.")

    @classmethod
    def list(
        cls,
        *,
        model: Model | None = None,
        data: Data | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> list[Task]:
        """List task configs using this call's captured config directories.

        Filtering by ``model`` or ``data`` is not implemented and fails before
        any discovery. Unfiltered results are declarations, not compatibility
        checks; a task config that cannot be declared raises.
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
        for name in _group_options("task", context):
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
