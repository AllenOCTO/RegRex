"""Output-directory resolution shared by Hydra-launched and composed/notebook runs.

CLIs launched via ``@hydra.main`` get their output directory from ``HydraConfig``, which
Hydra only initializes for its own runtime. The Compose API path (tests, notebooks, the
``Experiment`` facade) retains ``hydra.run.dir`` without initializing ``HydraConfig``.
Composed runs use that template; plain mappings without it fall back to the runtime
directory or the legacy ``${name}/${date}/${time}`` layout.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import cast

from omegaconf import MISSING, DictConfig, OmegaConf

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_DEFAULT_RUN_ROOT = "hydraruns"
_HYDRA_OUTPUT_DIR_ENV = "HYDRA_OUTPUT_DIR"


def _hydra_runtime_output_dir() -> Path | None:
    """Return HydraConfig's runtime output dir if Hydra initialized it, else ``None``."""
    from hydra.core.hydra_config import HydraConfig

    if not HydraConfig.initialized():
        return None
    return Path(HydraConfig.get().runtime.output_dir)


def _config_runtime_output_dir(config: Mapping[str, object]) -> Path | None:
    """Return the runtime directory stored on this composed config, if present."""
    hydra_node = config.get("hydra")
    if not isinstance(hydra_node, Mapping):
        return None
    runtime_node = hydra_node.get("runtime")
    if not isinstance(runtime_node, Mapping):
        return None
    output_dir = runtime_node.get("output_dir")
    return Path(str(output_dir)) if output_dir else None


def resolve_output_dir(config: Mapping[str, object], *, now: datetime | None = None) -> Path:
    """Resolve the run's output directory, with or without an active Hydra runtime.

    Composed configs use their own ``hydra.run.dir``, even if another run initialized
    ``HydraConfig``. CLI configs (which Hydra strips of metadata) use the active runtime's
    ``runtime.output_dir``. Without either, this reconstructs the
    ``${oc.env:HYDRA_OUTPUT_DIR,hydraruns}/${name}/${now:%Y-%m-%d}/${now:%H-%M-%S}``
    layout used by the repository's Hydra configs directly from ``config``.

    Args:
        config: Experiment config, optionally with unresolved Hydra metadata. Must expose
            ``name`` if neither a configured run directory nor a runtime is available.
        now: Timestamp used to fill ``${date}/${time}`` outside a Hydra runtime. Defaults
            to the current time; pass an explicit value for deterministic tests.

    Returns:
        Path to the run's output directory. The directory is not created.

    Raises:
        KeyError: If the output directory requires a name that is absent or mandatory-missing.
    """
    if "hydra" in config:
        config_output_dir = _config_runtime_output_dir(config)
        if config_output_dir is not None:
            return config_output_dir
    else:
        hydra_output_dir = _hydra_runtime_output_dir()
        if hydra_output_dir is not None:
            return hydra_output_dir

    timestamp = now or datetime.now()
    configured_run_dir = _configured_run_dir(config, timestamp)
    if configured_run_dir is not None:
        return configured_run_dir

    hydra_output_dir = _hydra_runtime_output_dir()
    if hydra_output_dir is not None:
        return hydra_output_dir

    if "name" not in config:
        raise KeyError("config must define 'name' to resolve an output directory outside a Hydra runtime")
    root = os.environ.get(_HYDRA_OUTPUT_DIR_ENV, _DEFAULT_RUN_ROOT)
    return Path(root) / str(config["name"]) / timestamp.strftime("%Y-%m-%d") / timestamp.strftime("%H-%M-%S")


def _configured_run_dir(config: Mapping[str, object], timestamp: datetime) -> Path | None:
    """Resolve the interpolation forms used by repository ``hydra.run.dir`` values."""
    if isinstance(config, DictConfig):
        unresolved = OmegaConf.to_container(config, resolve=False)
        if not isinstance(unresolved, Mapping):
            return None
        config = cast(Mapping[str, object], unresolved)
    hydra = config.get("hydra")
    if not isinstance(hydra, Mapping):
        return None
    run = hydra.get("run")
    if not isinstance(run, Mapping) or run.get("dir") is None:
        return None

    value = str(run["dir"])
    value = value.replace(
        "${oc.env:HYDRA_OUTPUT_DIR,hydraruns}",
        os.environ.get(_HYDRA_OUTPUT_DIR_ENV, _DEFAULT_RUN_ROOT),
    )
    if "${name}" in value:
        if "name" not in config or config["name"] == MISSING:
            message = "config must define 'name' because hydra.run.dir references it"
            logger.error(message)
            raise KeyError(message)
        value = value.replace("${name}", str(config["name"]))
    value = re.sub(r"\$\{now:([^}]+)\}", lambda match: timestamp.strftime(match.group(1)), value)
    return Path(value)
