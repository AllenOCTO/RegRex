"""Output-directory resolution shared by Hydra-launched and composed/notebook runs.

CLIs launched via ``@hydra.main`` get their output directory from ``HydraConfig``, which
Hydra only initializes for its own runtime. The Compose API path (tests, notebooks, the
``Experiment`` facade) never initializes ``HydraConfig``, so this module resolves the same
``${name}/${date}/${time}`` layout directly from the resolved config when ``HydraConfig``
is unavailable, keeping both entry points writing into the same directory layout.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

_DEFAULT_RUN_ROOT = "hydraruns"
_HYDRA_OUTPUT_DIR_ENV = "HYDRA_OUTPUT_DIR"


def _hydra_runtime_output_dir() -> Path | None:
    """Return HydraConfig's runtime output dir if Hydra initialized it, else ``None``."""
    from hydra.core.hydra_config import HydraConfig

    if not HydraConfig.initialized():
        return None
    return Path(HydraConfig.get().runtime.output_dir)


def resolve_output_dir(config: Mapping[str, object], *, now: datetime | None = None) -> Path:
    """Resolve the run's output directory, with or without an active Hydra runtime.

    Under an active ``@hydra.main`` runtime, this returns ``HydraConfig``'s authoritative
    ``runtime.output_dir``. Otherwise it reconstructs the same
    ``${oc.env:HYDRA_OUTPUT_DIR,hydraruns}/${name}/${now:%Y-%m-%d}/${now:%H-%M-%S}``
    layout used by the repository's Hydra configs directly from ``config``.

    Args:
        config: Resolved experiment config. Must expose a ``name`` key when no active
            Hydra runtime is present.
        now: Timestamp used to fill ``${date}/${time}`` outside a Hydra runtime. Defaults
            to the current time; pass an explicit value for deterministic tests.

    Returns:
        Path to the run's output directory. The directory is not created.

    Raises:
        KeyError: If no Hydra runtime is active and ``config`` has no ``name`` key.
    """
    hydra_output_dir = _hydra_runtime_output_dir()
    if hydra_output_dir is not None:
        return hydra_output_dir

    if "name" not in config:
        raise KeyError("config must define 'name' to resolve an output directory outside a Hydra runtime")
    timestamp = now or datetime.now()
    root = os.environ.get(_HYDRA_OUTPUT_DIR_ENV, _DEFAULT_RUN_ROOT)
    return Path(root) / str(config["name"]) / timestamp.strftime("%Y-%m-%d") / timestamp.strftime("%H-%M-%S")
