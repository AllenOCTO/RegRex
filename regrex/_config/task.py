"""Internal task composition, override merging and structural validation.

Helpers use an explicit config context and leave component recipes uninstantiated.
Live-loss ownership and public declaration views belong to the API's Task.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from typing import Any, cast

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from .hydra import _compose_config, _config_error, _ConfigContext
from .requirements import validate_training_requires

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


def _compose_task_config(config: str | None, context: _ConfigContext) -> dict[str, Any]:
    """Compose a named task, or return an empty base for an inline declaration."""
    if config is None:
        return {}
    name = _option_name(config, "Task config")
    return _mapping(_compose_config(overrides=[f"+task={name}"], context=context))


def _merge_task_config(
    base: dict[str, Any],
    params: Mapping[str, object],
    context: _ConfigContext,
    source: str,
    *,
    has_live_loss: bool = False,
) -> DictConfig:
    """Apply overrides to *base*, merging callbacks last, and return a validated read-only config."""
    task_keys = _task_keys(base, params, source)
    for key, value in params.items():
        if value is None and key in {*_COMPONENT_KEYS, *_TASK_KEYS}:
            hints = {
                "requires": " Omit it to keep the configured requirements.",
                "callbacks": " Disable one callback with callbacks={name: None}.",
            }
            raise _config_error(TypeError, f"Task parameter {key!r} cannot be None.{hints.get(key, '')}")
        if key in ("loss", "metrics"):
            if isinstance(value, str):
                base[key] = _compose_option(key, key, _option_name(value, key), context)
            else:
                base[key] = _recipe(value, key, metrics=key == "metrics")
        elif key == "callbacks":
            continue
        elif key in task_keys:
            base.setdefault("task", {})[key] = _plain(value, key)
        else:
            base[key] = _plain(value, key)

    if "callbacks" in params:
        base["callbacks"] = _callbacks(_referenced(base, "callbacks", source), params["callbacks"], context, source)

    config = OmegaConf.create(base)
    OmegaConf.set_readonly(config, True)
    _validate_task_config(base, config, has_live_loss=has_live_loss, source=source)
    return config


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


def _validate_task_config(base: Mapping[str, Any], config: DictConfig, *, has_live_loss: bool, source: str) -> None:
    """Type-check the declared structure of *config*, composed from the plain *base*.

    Each structural value's own interpolation is resolved within *config* before
    its type is checked; interpolations nested inside it stay unresolved.
    """

    def resolved(parent: DictConfig, key: str, path: str) -> object:
        try:
            return parent[key]
        except InterpolationResolutionError as exc:
            raise _config_error(ValueError, f"{source}: {path} must resolve within the task config; {exc}") from exc

    if not has_live_loss and not ("loss" in base and isinstance(resolved(config, "loss", "loss"), DictConfig)):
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
        if key == "requires":
            validate_training_requires(_requires(config, source), source)


def _requires(config: DictConfig, source: str) -> dict[str, Any] | None:
    """Return the resolved plain ``task.requires`` of a validated *config*, or ``None`` when undeclared."""
    node = OmegaConf.select(config, "task.requires")
    if node is None:
        return None
    try:
        return cast(dict[str, Any], OmegaConf.to_container(node, resolve=True))
    except InterpolationResolutionError as exc:
        raise _config_error(ValueError, f"{source}: task.requires must resolve within the task config; {exc}") from exc
