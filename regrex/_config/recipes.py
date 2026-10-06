"""Typed recipe families over the existing config groups.

Training recipes are ``task/`` options (composed by :mod:`regrex._config.task`).
Inference recipes are ``method/`` options whose runner (``method.name``) has a bundled
canonical preset declaring ``recipe.family: inference``. That capability metadata is
the only family discriminator: interpretation methods declare none, and an external
preset may reuse an inference runner but never defines or changes its metadata.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

from .hydra import _config_error, _config_root, _ConfigContext, _group_options
from .requirements import (
    INFERENCE_FAMILY,
    Obligation,
    RuleResult,
    evaluate_inference,
    evaluate_training,
    inference_obligations,
    training_obligations,
    validate_inference_recipe,
)
from .task import _compose_option, _compose_task_config, _mapping, _option_name, _plain, _requires

Family = Literal["training", "inference"]
_GROUPS: dict[Family, str] = {"training": "task", "inference": "method"}
_CLASSES: dict[Family, str] = {"training": "TrainingTask", "inference": "InferenceTask"}
_RECIPE_KEY = "recipe"
_RUNNER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _canonical_method(name: object) -> dict[str, Any] | None:
    """Return the bundled canonical preset of method runner *name*, or ``None`` if none is bundled."""
    if not isinstance(name, str) or _RUNNER.fullmatch(name) is None:
        return None
    path = _config_root().joinpath("method", f"{name}.yaml")
    if not path.is_file():
        return None
    return _mapping(OmegaConf.create(path.read_text(encoding="utf-8")))


def _inference_capability(node: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the canonical inference metadata of a composed method *node*, or ``None`` for another family."""
    canonical = _canonical_method(node.get("name"))
    recipe = None if canonical is None else canonical.get(_RECIPE_KEY)
    if isinstance(recipe, dict) and recipe.get("family") == INFERENCE_FAMILY:
        return recipe
    return None


def _check_family(family: Family, name: str, context: _ConfigContext) -> None:
    """Reject *name* when it is an option of the other family's group but not of this one."""
    if name in _group_options(_GROUPS[family], context, nested=True):
        return
    other: Family = "inference" if family == "training" else "training"
    if name in _group_options(_GROUPS[other], context, nested=True):
        raise _config_error(
            TypeError,
            f"{name!r} is a {_GROUPS[other]}/ preset, not a {_GROUPS[family]}/ preset. Training tasks are task/ "
            "presets declared with regrex.experiments.TrainingTask; inference recipes are method/ presets declared "
            "with regrex.experiments.InferenceTask.",
        )


def _compose_training(config: str | None, context: _ConfigContext) -> dict[str, Any]:
    """Compose a named training task (rejecting another family's preset), or an empty inline base."""
    if config is not None:
        _check_family("training", _option_name(config, "Task config"), context)
    return _compose_task_config(config, context)


def _compose_inference(config: str, options: Mapping[str, object], context: _ConfigContext, source: str) -> DictConfig:
    """Compose method preset *config*, apply recipe *options* and validate it as an inference recipe."""
    name = _option_name(config, "InferenceTask config")
    _check_family("inference", name, context)
    node = _compose_option("method", "method", name, context)
    if not isinstance(node, dict):
        raise _config_error(TypeError, f"{source}: the method preset must be a mapping, got {node!r}.")
    canonical = _canonical_method(node.get("name")) or {}
    allowed = sorted(set(canonical) - {"name", _RECIPE_KEY})
    unknown = sorted(set(options) - set(allowed))
    if unknown and _inference_capability(node) is not None:
        hints = "".join(
            f" Did you mean {match[0]!r} for {key!r}?"
            for key in unknown
            if (match := difflib.get_close_matches(key, allowed, n=1))
        )
        raise _config_error(
            TypeError,
            f"Unknown option(s) {unknown} for inference recipe {node['name']!r}; valid options are {allowed}.{hints}",
        )
    for key, value in options.items():
        node[key] = _plain(value, key)
    return _inference_config(node, source)


def _inference_config(node: dict[str, Any], source: str) -> DictConfig:
    """Validate a plain method *node* as an inference recipe; return a read-only ``{"method": node}``.

    The runner's canonical preset defines the valid keys, the capability metadata and
    the values of keys an external preset omits; the result records all of them.
    """
    recipe = _inference_capability(node)
    runner = node.get("name")
    if recipe is None:
        defines = (
            " and defines recipe metadata, which only a bundled inference preset may declare"
            if (_RECIPE_KEY in node)
            else ""
        )
        raise _config_error(
            TypeError,
            f"{source} selects method runner {runner!r}{defines}; it is not an inference recipe, because only "
            "inference presets declare recipe.family: inference (interpretation and other CLI methods do not). "
            "InferenceTask.list() lists inference recipes.",
        )
    canonical = _canonical_method(runner)
    assert canonical is not None
    unknown = sorted(set(node) - set(canonical))
    if unknown:
        raise _config_error(
            ValueError,
            f"{source}: unknown keys {unknown} for inference runner {runner!r}; valid keys are {sorted(canonical)}.",
        )
    node = {**canonical, **node}
    if node[_RECIPE_KEY] != recipe:
        raise _config_error(
            ValueError,
            f"{source}: recipe metadata is fixed by the bundled {runner!r} preset and cannot be changed.",
        )
    config = OmegaConf.create({"method": node})
    OmegaConf.set_readonly(config, True)
    validate_inference_recipe(recipe, _inference_options(config, source), source)
    return config


def _inference_options(config: DictConfig, source: str) -> dict[str, Any]:
    """Return the resolved recipe options of a validated inference *config*."""
    try:
        method = OmegaConf.to_container(config.method, resolve=True)
    except InterpolationResolutionError as exc:
        raise _config_error(ValueError, f"{source}: recipe options must resolve within the recipe; {exc}") from exc
    assert isinstance(method, dict)
    return {str(key): value for key, value in method.items() if key not in ("name", _RECIPE_KEY)}


def _inference_options_on_path(context: _ConfigContext) -> list[str]:
    """Return the ``method/`` options on *context*'s search path that are inference recipes, in order."""
    names = []
    for name in _group_options("method", context, nested=True):
        node = _compose_option("method", "method", name, context)
        if isinstance(node, dict) and (_inference_capability(node) is not None or _RECIPE_KEY in node):
            names.append(name)
    return names


# ---------------------------------------------------------------------------
# Exported recipe YAML
# ---------------------------------------------------------------------------
def _export(config: DictConfig, context: _ConfigContext, path: str | Path) -> Path:
    """Write *config* with the captured search path as reusable recipe YAML."""
    export = OmegaConf.create({"hydra": {"searchpath": context.searchpath()}, **_mapping(config)})
    path = Path(path)
    OmegaConf.save(export, path, resolve=False)
    return path


def _load(path: str | Path, family: Family) -> tuple[_ConfigContext, dict[str, Any]]:
    """Read exported recipe YAML of *family*: its captured context and its plain content."""
    loaded = OmegaConf.load(path)
    content = _mapping(loaded) if isinstance(loaded, DictConfig) else None
    hydra = content.pop("hydra", None) if content is not None else None
    writer = f"{_CLASSES[family]}.to_yaml(path)" if family == "inference" else "Task.to_yaml(path)"
    if not isinstance(hydra, dict) or set(hydra) != {"searchpath"}:
        raise _config_error(
            ValueError,
            f"{path} is not exported {'inference recipe' if family == 'inference' else 'task'} YAML: it must be a "
            "mapping whose 'hydra' entry records only 'searchpath' (use [] for packaged configs). "
            f"Write it with {writer}.",
        )
    assert content is not None
    found: Family = "inference" if set(content) == {"method"} else "training"
    if found != family:
        raise _config_error(
            TypeError,
            f"{path} holds {'an inference recipe' if found == 'inference' else 'a training task'}; load it with "
            f"{_CLASSES[found]}.from_yaml(path).",
        )
    return _ConfigContext.from_searchpath(hydra["searchpath"]), content


# ---------------------------------------------------------------------------
# Evaluation of declared recipes
# ---------------------------------------------------------------------------
def _evaluate(
    family: Family,
    config: DictConfig,
    *,
    data: Mapping[str, Mapping[str, Any]] | None = None,
    model: Mapping[str, Any] | None = None,
) -> tuple[RuleResult, ...]:
    """Evaluate a declared recipe *config* of *family* against the supplied fact sides only."""
    if family == "training":
        target_array = OmegaConf.select(config, "task.target_array")
        return evaluate_training(_requires(config, "task"), target_array=target_array, data=data, model=model)
    return evaluate_inference(_mapping(config.method.recipe.requires), data=data, model=model)


def _obligations(family: Family, config: DictConfig, *, live_loss: object = None) -> tuple[Obligation, ...]:
    """Return the execution checks a declared recipe *config* of *family* leaves pending.

    A borrowed *live_loss* replaces the configured loss recipe.
    """
    if family == "training":
        if live_loss is not None:
            loss_target: str | None = f"{type(live_loss).__module__}.{type(live_loss).__qualname__}"
            log_input = getattr(live_loss, "log_input", True)
        else:
            loss_target = OmegaConf.select(config, "loss._target_")
            log_input = OmegaConf.select(config, "loss.log_input", default=True)
        return training_obligations(loss_target, _requires(config, "task"), log_input=log_input)
    return inference_obligations(_mapping(config.method.recipe), _inference_options(config, "inference recipe"))


def _report(name: str, results: Sequence[RuleResult]) -> str:
    """Describe why recipe *name* was excluded from filtered discovery."""
    lines = [f"{name}: excluded"]
    for result in results:
        if result.outcome == "PASS":
            continue
        where = f" [{result.species}]" if result.species else ""
        cause = f" ({result.cause})" if result.cause else ""
        fix = f"; {result.fix}" if result.fix else ""
        lines.append(f"  {result.outcome}{cause} {result.rule}{where}: {result.reason}{fix}")
    return "\n".join(lines)
