"""JSON-safe provenance records written alongside experiment outputs."""

from __future__ import annotations

import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue

import regrex
from regrex.experiments.identity import canonical_value
from regrex.utils.versioning import get_git_info

#: Filename ``write_provenance`` writes into an experiment's output directory.
PROVENANCE_FILENAME = "provenance.json"


@dataclass(frozen=True)
class Provenance:
    """JSON-safe record of what produced a run's outputs.

    Every field is already JSON-serializable, so ``to_json_dict()`` can be passed directly
    to ``json.dumps`` without further conversion.
    """

    experiment_id: str
    config: dict[str, object]
    git_commit: str
    git_branch: str
    git_dirty: bool
    regrex_version: str
    seed: int | None
    device: str | None
    host: str
    started_at: str
    completed_at: str | None
    artifacts: dict[str, str | list[str]] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, object]:
        """Return this provenance record as a plain JSON-safe dict."""
        return asdict(self)


def resolve_run_config(config: DictConfig) -> dict[str, object]:
    """Resolve run settings while retaining unset values and unused Hydra templates.

    Args:
        config: Run configuration with optional Hydra runtime and sweep metadata.

    Returns:
        An independent plain mapping suitable for logging and provenance. Explicit
        missing values and Hydra interpolations into unset sweep metadata are retained.
    """

    def resolve_node(node: Any, hydra_metadata: bool = False) -> Any:
        if not isinstance(node, (DictConfig, ListConfig)):
            return node
        raw: Any = OmegaConf.to_container(node, resolve=False)
        keys = node.keys() if isinstance(node, DictConfig) else range(len(node))
        resolved = {}
        for key in keys:
            if OmegaConf.is_missing(node, key):
                resolved[key] = raw[key]
                continue
            allow_missing = hydra_metadata or (node is config and key == "hydra")
            try:
                value = node[key] if isinstance(node, DictConfig) else node[cast(int, key)]
                resolved[key] = resolve_node(value, allow_missing)
            except (InterpolationToMissingValueError, MissingMandatoryValue):
                if not allow_missing:
                    raise
                resolved[key] = raw[key]
        return list(resolved.values()) if isinstance(node, ListConfig) else resolved

    return cast(dict[str, object], resolve_node(config))


def build_provenance(
    config: Mapping[str, object],
    experiment_id: str,
    *,
    started_at: datetime,
    completed_at: datetime | None = None,
    seed: int | None = None,
    device: str | None = None,
    artifacts: Mapping[str, Path | Sequence[Path]] | None = None,
) -> Provenance:
    """Build a :class:`Provenance` record from a resolved config and run metadata.

    Args:
        config: Resolved experiment config (``dict`` or ``DictConfig``); canonicalized
            with :func:`regrex.experiments.identity.canonical_value` so the record is
            always JSON-safe.
        experiment_id: Deterministic id from
            :func:`regrex.experiments.identity.compute_experiment_id`.
        started_at: Run start time; stored as an ISO-8601 UTC timestamp.
        completed_at: Run end time, if the run has finished.
        seed: Seed used for the run, if any.
        device: Device the run executed on, if known.
        artifacts: Mapping of artifact name to one path or an ordered path
            sequence; stored as strings or string lists.

    Returns:
        A JSON-safe :class:`Provenance` record ready for :func:`write_provenance`.
    """
    git_info = get_git_info()
    return Provenance(
        experiment_id=experiment_id,
        config=cast(dict, canonical_value(dict(config))),
        git_commit=git_info["commit"],
        git_branch=git_info["branch"],
        git_dirty=git_info["dirty"],
        regrex_version=regrex.__version__,
        seed=seed,
        device=device,
        host=platform.node(),
        started_at=started_at.astimezone(UTC).isoformat(),
        completed_at=completed_at.astimezone(UTC).isoformat() if completed_at is not None else None,
        artifacts={
            name: str(paths) if isinstance(paths, Path) else [str(path) for path in paths]
            for name, paths in (artifacts or {}).items()
        },
    )


def write_provenance(output_dir: Path, provenance: Provenance) -> Path:
    """Write ``provenance.json`` into ``output_dir``, creating the directory if needed.

    Returns:
        The path to the written ``provenance.json`` file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / PROVENANCE_FILENAME
    path.write_text(json.dumps(provenance.to_json_dict(), indent=2, sort_keys=True))
    return path
