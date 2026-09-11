"""Compose Hydra configuration objects without a running Hydra app.

Lets the ``Experiment`` facade, tests, and notebooks build the same resolved
configuration that ``@hydra.main`` produces for the CLIs, using the Hydra Compose API
with packaged configuration resources (or the source tree in editable installs).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from importlib.resources import as_file, files
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf


def _format_override_value(value: object) -> str:
    """Render a Python value as a Hydra override-string value."""
    if value is None:
        return "null"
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
    config_dir: str | Path | None = None,
    extra_overrides: Sequence[str] = (),
    return_hydra_config: bool = True,
) -> DictConfig:
    """Compose a bundled or user-owned config via the Hydra Compose API.

    Args:
        config_name: Name of a config (e.g. ``"config_evaluate"``), without the
            ``.yaml`` suffix.
        overrides: Dotted-key/value pairs translated to ``key=value`` override strings and
            applied first. A ``None`` value is omitted so the composed default is kept.
        config_dir: Optional primary config directory. Relative paths are resolved from
            the current working directory. Bundled presets are available through
            ``hydra.searchpath``; an explicit search-path override replaces this fallback.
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
        A lazily resolved ``DictConfig`` including Hydra metadata by default so ``hydra.run.dir``
        remains available outside a runtime. Runtime-only metadata is not resolved,
        and ``HydraConfig`` is not initialized.
    """
    override_strings = _override_strings(overrides or {})
    override_strings.extend(extra_overrides)
    config_resource = files("regrex").joinpath("conf")
    if not config_resource.is_dir():
        config_resource = Path(__file__).resolve().parents[2] / "conf"
    with as_file(config_resource) as bundled_dir:
        primary_dir = Path(config_dir).expanduser().resolve() if config_dir is not None else bundled_dir
        if config_dir is not None:
            parsed_overrides = OverridesParser.create().parse_overrides(override_strings)
            if not any(override.get_key_element() == "hydra.searchpath" for override in parsed_overrides):
                config_file = primary_dir / (config_name if config_name.endswith(".yaml") else f"{config_name}.yaml")
                primary_config = OmegaConf.load(config_file) if config_file.is_file() else OmegaConf.create({})
                searchpath = list(OmegaConf.select(primary_config, "hydra.searchpath", default=[]) or [])
                searchpath.append(f"file://{bundled_dir}")
                override_strings.append(f"hydra.searchpath={_format_override_value(searchpath)}")
        with initialize_config_dir(version_base=None, config_dir=str(primary_dir)):
            return compose(config_name=config_name, overrides=override_strings, return_hydra_config=return_hydra_config)
