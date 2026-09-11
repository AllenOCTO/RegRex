"""Deterministic canonicalization and scientific identity for experiments.

This module owns the single canonicalizer used across RegRex for content-addressable
identities. ``regrex.evaluation.cache_identity`` imports :func:`canonical_value` and
:func:`canonical_json` from here instead of re-implementing them, so prediction-cache
identities and experiment identities always canonicalize configuration the same way.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

#: Version of the identity payload and default filtering policy. Version 2 retains
#: training device/node counts; ids recorded under version 1 must be recomputed.
EXPERIMENT_ID_SCHEMA_VERSION = 2

#: Length, in hex characters, of the truncated identity digest returned by
#: :func:`compute_experiment_id`.
EXPERIMENT_ID_LENGTH = 16

#: Dotted config paths excluded from the scientific experiment identity, matched as an
#: exact path or as a subtree (``"hydra.job.chdir"`` is excluded by the ``"hydra"`` entry).
#: These control bookkeeping and output destinations. Training device/node counts remain
#: in the identity because distributed topology can change effective batch size.
DEFAULT_EXCLUDED_PATHS: frozenset[str] = frozenset(
    {
        "hydra",
        "logger",
        "trainer.default_root_dir",
        "callbacks.model_checkpoint.dirpath",
    }
)

#: Bare key names excluded from the scientific experiment identity wherever they occur in
#: the config tree, regardless of nesting. These name operational/output concerns
#: (parallelism, filesystem destinations, plot rendering) that do not change results.
DEFAULT_EXCLUDED_KEY_NAMES: frozenset[str] = frozenset(
    {
        "num_workers",
        "output_dir",
        "output_path",
        "work_dir",
        "run_dir",
        "dpi",
    }
)


def canonical_value(value: object) -> object:
    """Convert configuration values to best-effort deterministic JSON-compatible objects.

    Mappings are recursively converted with keys sorted as strings; sequences (other than
    strings/bytes) are recursively converted element-wise; ``Path`` becomes its string
    form; ``None``/``bool``/``int``/``float``/``str`` pass through unchanged. Anything else
    falls back to ``repr()`` so the result is always JSON-serializable, even if not
    round-trippable. Stable identities therefore require JSON-safe configuration values;
    unsupported objects may have process-specific representations.
    """
    if isinstance(value, Mapping):
        return {str(key): canonical_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [canonical_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return repr(value)


def canonical_json(value: object) -> str:
    """Serialize an identity object deterministically (sorted keys, stable separators)."""
    return json.dumps(canonical_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _is_excluded(path: tuple[str, ...], excluded_paths: frozenset[str], excluded_key_names: frozenset[str]) -> bool:
    """Return whether a dotted config path is excluded from the scientific view."""
    if path[-1] in excluded_key_names:
        return True
    joined = ""
    for segment in path:
        joined = segment if not joined else f"{joined}.{segment}"
        if joined in excluded_paths:
            return True
    return False


_FILTERED_BRANCH = object()


def _filtered_view(
    value: object,
    path: tuple[str, ...],
    excluded_paths: frozenset[str],
    excluded_key_names: frozenset[str],
) -> object:
    if isinstance(value, Mapping):
        filtered: dict[str, object] = {}
        for key, item in value.items():
            child_path = (*path, str(key))
            if _is_excluded(child_path, excluded_paths, excluded_key_names):
                continue
            child = _filtered_view(item, child_path, excluded_paths, excluded_key_names)
            if child is not _FILTERED_BRANCH:
                filtered[str(key)] = child
        return _FILTERED_BRANCH if value and not filtered else filtered
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        children = [_filtered_view(item, path, excluded_paths, excluded_key_names) for item in value]
        return [{} if child is _FILTERED_BRANCH else child for child in children]
    return value


def scientific_config_view(
    config: Mapping[str, object],
    *,
    excluded_paths: frozenset[str] = DEFAULT_EXCLUDED_PATHS,
    excluded_key_names: frozenset[str] = DEFAULT_EXCLUDED_KEY_NAMES,
) -> dict[str, object]:
    """Return ``config`` with non-scientific keys removed.

    Excludes keys matched by ``excluded_paths`` (exact dotted path or ancestor subtree,
    e.g. ``"hydra"`` drops all of ``hydra.*``) and by ``excluded_key_names`` (bare key name,
    matched at any depth, e.g. ``data.loader.num_workers`` and ``trainer.num_workers`` are
    both dropped by ``"num_workers"``). See ``DEFAULT_EXCLUDED_PATHS`` and
    ``DEFAULT_EXCLUDED_KEY_NAMES`` for the documented default policy and its rationale.
    Mapping branches emptied by filtering are omitted; explicit empty containers and
    sequence positions are preserved.
    """
    filtered = _filtered_view(config, (), excluded_paths, excluded_key_names)
    return {} if filtered is _FILTERED_BRANCH else cast(dict[str, object], filtered)


def resolve_config_for_identity(
    config: Mapping[str, object],
    *,
    excluded_paths: frozenset[str] = DEFAULT_EXCLUDED_PATHS,
    excluded_key_names: frozenset[str] = DEFAULT_EXCLUDED_KEY_NAMES,
) -> dict[str, object]:
    """Filter operational keys before resolving a Hydra configuration.

    Filtering first prevents operational interpolations such as
    ``${hydra:run.dir}`` from requiring an active Hydra runtime merely to compute
    scientific identity. Plain mappings retain their existing literal-value behavior.

    Args:
        config: Plain mapping or OmegaConf ``DictConfig``.
        excluded_paths: Dotted paths and subtrees to remove.
        excluded_key_names: Bare key names to remove at any depth.

    Returns:
        A plain dictionary containing only resolved scientific configuration.
    """
    if not isinstance(config, DictConfig):
        return scientific_config_view(
            config,
            excluded_paths=excluded_paths,
            excluded_key_names=excluded_key_names,
        )

    unresolved = OmegaConf.to_container(config, resolve=False)
    if not isinstance(unresolved, Mapping):
        raise TypeError("experiment configuration must resolve to a mapping")
    filtered = scientific_config_view(
        cast(Mapping[str, object], unresolved),
        excluded_paths=excluded_paths,
        excluded_key_names=excluded_key_names,
    )
    resolved = OmegaConf.to_container(OmegaConf.create(filtered), resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("experiment configuration must resolve to a dictionary")
    return cast(dict[str, object], resolved)


def compute_experiment_id(
    config: Mapping[str, object],
    *,
    excluded_paths: frozenset[str] = DEFAULT_EXCLUDED_PATHS,
    excluded_key_names: frozenset[str] = DEFAULT_EXCLUDED_KEY_NAMES,
    schema_version: int = EXPERIMENT_ID_SCHEMA_VERSION,
    length: int = EXPERIMENT_ID_LENGTH,
) -> str:
    """Compute a deterministic fingerprint of the selected experiment configuration.

    The id is stable across key ordering and across plain-``dict``/``DictConfig`` inputs
    because both are canonicalized identically by :func:`canonical_value`. It changes
    whenever a scientific config value changes, and is unaffected by changes to keys
    excluded by ``excluded_paths``/``excluded_key_names`` (operational concerns such as
    ``hydra.*``, ``num_workers``, output directories, and ``plot.dpi``). Training
    device/node counts are retained. Equal ids do not establish equal input file
    contents or numerical results; this is not a unique execution id.

    Args:
        config: Fully resolved experiment configuration (``dict`` or ``DictConfig``).
        excluded_paths: Dotted paths (and their subtrees) to drop before hashing.
        excluded_key_names: Bare key names to drop at any depth before hashing.
        schema_version: Version tag mixed into the hash payload; bump when the payload
            shape or default filtering policy changes. This tag does not select a
            historical filtering policy.
        length: Number of hex characters of the SHA-256 digest to return.

    Returns:
        A ``length``-character lowercase hex digest.
    """
    scientific_view = resolve_config_for_identity(
        config,
        excluded_paths=excluded_paths,
        excluded_key_names=excluded_key_names,
    )
    payload = {"schema_version": schema_version, "config": scientific_view}
    digest = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    return digest[:length]
