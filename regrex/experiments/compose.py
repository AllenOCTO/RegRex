"""Compose Hydra configuration objects without a running Hydra app.

Lets the ``Experiment`` facade, tests, and notebooks build the same resolved
configuration that ``@hydra.main`` produces for the CLIs, using the Hydra Compose API
pinned to the repository's ``conf/`` tree (not the caller's working directory).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

#: Absolute path to the repository's Hydra config tree, resolved relative to this file so
#: composition works regardless of the caller's current working directory.
CONFIG_DIR: Path = Path(__file__).resolve().parents[2] / "conf"


def _format_override_value(value: object) -> str:
    """Render a Python value as a Hydra override-string value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, Path):
        return json.dumps(str(value))
    if isinstance(value, Mapping):
        return "{" + ",".join(f"{key}:{_format_override_value(item)}" for key, item in value.items()) + "}"
    if isinstance(value, Sequence):
        return "[" + ",".join(_format_override_value(item) for item in value) + "]"
    return str(value)


def _override_strings(overrides: Mapping[str, object]) -> list[str]:
    """Translate a dotted-key/value mapping into ``key=value`` override strings.

    A ``None`` value emits no override at all, so Hydra's composed default for that key
    wins -- this is the documented "``None`` means use the composed default" convention.
    """
    return [f"{key}={_format_override_value(value)}" for key, value in overrides.items() if value is not None]


def compose_experiment_config(
    config_name: str,
    overrides: Mapping[str, object] | None = None,
    *,
    extra_overrides: Sequence[str] = (),
    return_hydra_config: bool = False,
) -> DictConfig:
    """Compose a top-level ``conf/config_*.yaml`` file via the Hydra Compose API.

    Args:
        config_name: Name of a config under ``conf/`` (e.g. ``"config_evaluate"``), without
            the ``.yaml`` suffix.
        overrides: Dotted-key/value pairs translated to ``key=value`` override strings and
            applied first. A ``None`` value is omitted so the composed default is kept.
        extra_overrides: Raw Hydra override strings applied after ``overrides``, so they
            always take precedence over the translated keyword overrides -- advanced,
            explicit overrides win.
        return_hydra_config: When ``True``, the returned config carries a ``hydra`` node
            (Hydra's own defaults-group choices, job/runtime metadata) alongside the
            resolved config, matching ``hydra.compose(..., return_hydra_config=True)``.
            Needed by callers (e.g. ``TrainingExperiment``) whose composed config contains
            ``${hydra:...}`` interpolations that must resolve outside an active
            ``@hydra.main`` run.

    Returns:
        The resolved ``DictConfig``, composed identically to what ``@hydra.main`` would
        produce for the same config name and overrides, without requiring a running Hydra
        app or ``HydraConfig`` initialization.
    """
    override_strings = _override_strings(overrides or {})
    override_strings.extend(extra_overrides)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name=config_name, overrides=override_strings, return_hydra_config=return_hydra_config)
