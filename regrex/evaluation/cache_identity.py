"""Deterministic identities for evaluation prediction caches."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping, Sequence, Sized
from enum import Enum
from pathlib import Path
from typing import cast

import numpy as np
import torch

import regrex
from regrex.data.target_processing import TargetPipeline
from regrex.data.target_storage import TARGET_PIPELINE_FINGERPRINT_ATTR
from regrex.data.target_transforms import BorzoiSquashedScale
from regrex.models.base import BaseModel
from regrex.utils.versioning import get_git_info

PREDICTION_CACHE_SCHEMA_VERSION = 5
_HASH_CHUNK_SIZE_BYTES = 1024 * 1024
_PATH_KEY_SUFFIXES = ("_path", "_root", "_dir")
_ZARR_METADATA_NAMES = {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}
_UNSUPPORTED_CONFIG_VALUE = object()


def _canonical_value(value: object) -> object:
    """Convert configuration values to deterministic JSON-compatible objects."""
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_canonical_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return repr(value)


def _canonical_json(value: object) -> str:
    """Serialize an identity object deterministically."""
    return json.dumps(_canonical_value(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_file(path: Path) -> str:
    """Hash a file without loading the whole artifact into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_identity(path: Path) -> dict[str, object]:
    """Identify a directory using root state and bounded source metadata."""
    stat = path.stat()
    metadata: list[dict[str, object]] = []
    zarr_metadata = {
        candidate
        for name in _ZARR_METADATA_NAMES
        for pattern in (name, f"*/{name}", f"*/*/{name}")
        for candidate in path.glob(pattern)
        if candidate.is_file()
    }
    candidates = zarr_metadata or {candidate for candidate in path.iterdir() if candidate.is_file()}
    for candidate in sorted(candidates, key=lambda item: item.as_posix()):
        candidate_stat = candidate.stat()
        metadata.append(
            {
                "path": candidate.relative_to(path).as_posix(),
                "size": candidate_stat.st_size,
                "mtime_ns": candidate_stat.st_mtime_ns,
                "sha256": _sha256_file(candidate),
            }
        )
    return {
        "kind": "directory",
        "path": str(path.resolve()),
        "mtime_ns": stat.st_mtime_ns,
        "metadata": metadata,
    }


def _path_identity(path: Path) -> dict[str, object]:
    """Return a content identity for a local file or metadata identity for a directory."""
    if path.is_file():
        stat = path.stat()
        return {
            "kind": "file",
            "path": str(path.resolve()),
            "size": stat.st_size,
            "sha256": _sha256_file(path),
        }
    return _directory_identity(path)


def _local_source_identities(config: Mapping[str, object]) -> dict[str, object]:
    """Fingerprint local data sources named by resolved configuration."""
    sources: dict[str, object] = {}

    def visit(value: object, key_path: tuple[str, ...]) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                visit(item, (*key_path, str(key)))
            return
        if not key_path or not key_path[-1].endswith(_PATH_KEY_SUFFIXES):
            return
        if not isinstance(value, str | Path) or "://" in str(value):
            return
        path = Path(value).expanduser()
        if path.exists():
            sources[".".join(key_path)] = _path_identity(path)

    visit(config, ())
    return sources


def _model_state_fingerprint(model: BaseModel) -> str:
    """Hash model parameters and buffers in deterministic key order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        shape = list(tensor.shape)
        value = tensor.detach().cpu().contiguous().reshape(-1)
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(_canonical_json(shape).encode())
        digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def _stable_config_value(value: object) -> object:
    """Return a deterministic constructor value or an unsupported sentinel."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _stable_config_value(value.value)
    if isinstance(value, torch.device | torch.dtype):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            canonical_item = _stable_config_value(item)
            if canonical_item is _UNSUPPORTED_CONFIG_VALUE:
                return _UNSUPPORTED_CONFIG_VALUE
            result[str(key)] = canonical_item
        return result
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        result_list: list[object] = []
        for item in value:
            canonical_item = _stable_config_value(item)
            if canonical_item is _UNSUPPORTED_CONFIG_VALUE:
                return _UNSUPPORTED_CONFIG_VALUE
            result_list.append(canonical_item)
        return result_list
    return _UNSUPPORTED_CONFIG_VALUE


def _model_constructor_config(model: BaseModel) -> dict[str, object]:
    """Capture stable model attributes corresponding to constructor arguments."""
    try:
        parameters = inspect.signature(type(model).__init__).parameters.values()
    except (TypeError, ValueError):
        return {}

    attributes = vars(model)
    config: dict[str, object] = {}
    for parameter in parameters:
        if parameter.name == "self" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        candidate_names = (
            parameter.name,
            f"_{parameter.name}",
            f"_{parameter.name}_override",
        )
        for attribute_name in candidate_names:
            if attribute_name not in attributes:
                continue
            value = _stable_config_value(attributes[attribute_name])
            if value is not _UNSUPPORTED_CONFIG_VALUE:
                config[attribute_name] = value
    return config


def _model_structure_identity(model: BaseModel) -> dict[str, object]:
    """Identify parameterless modules and constructor-backed runtime configuration."""
    modules = [
        {
            "name": name,
            "class": f"{type(module).__module__}.{type(module).__qualname__}",
            "extra_repr": module.extra_repr(),
        }
        for name, module in model.named_modules()
    ]
    return {
        "modules": modules,
        "constructor_config": _model_constructor_config(model),
    }


def _model_artifact_identity(model_reference: str | None) -> dict[str, object] | None:
    """Identify a local model artifact when the manifest reference resolves to one."""
    if model_reference is None or "://" in model_reference:
        return None
    path = Path(model_reference).expanduser()
    if not path.is_file():
        return None
    return _path_identity(path)


def _source_fingerprint(model: BaseModel) -> str:
    """Hash model-class and complete RegRex package source for dirty-checkout safety."""
    digest = hashlib.sha256()
    try:
        model_source = inspect.getsource(type(model))
    except (OSError, TypeError):
        model_source = f"{type(model).__module__}.{type(model).__qualname__}"
    digest.update(model_source.encode())

    package_root = Path(regrex.__file__).resolve().parent
    for source_path in sorted(package_root.rglob("*.py"), key=lambda path: path.relative_to(package_root).as_posix()):
        digest.update(source_path.relative_to(package_root).as_posix().encode())
        digest.update(source_path.read_bytes())
    return digest.hexdigest()


def _indices_identity(indices: object) -> dict[str, object]:
    """Return a compact exact identity for split or sampling indices."""
    array = np.asarray(indices)
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256(memoryview(contiguous.view(np.uint8))).hexdigest()
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "sha256": digest,
    }


def _attribute(value: object, name: str) -> object:
    """Read an optional dataset attribute by its runtime name."""
    return getattr(value, name)


def _target_view_identity(dataset: object) -> dict[str, object]:
    """Identity of the stored target view and space, or empty when it is unrecorded.

    The prediction cache stores the dataset's raw targets, so a changed target view or space must
    invalidate it: a rebuilt store with different transform parameters, or one read from a
    different array, produces different cached targets. This adds the target-processing pipeline
    ``.fingerprint`` (the recorded stored-target provenance) and the target array name.

    A published derived array carries the authoritative fingerprint as an attr but need not
    carry the legacy Borzoi ``track_*`` params, so that attr is read first and only legacy
    squashed source arrays fall back to reconstructing the fingerprint from their params.

    Both keys are omitted when neither is available -- a legacy or untransformed store whose
    space cannot be inferred. That keeps the identity byte-for-byte unchanged for such
    datasets, so their existing caches are not spuriously invalidated.
    """
    targets = getattr(dataset, "targets", None)
    attrs = getattr(targets, "attrs", None)
    stored_fingerprint = attrs.get(TARGET_PIPELINE_FINGERPRINT_ATTR) if hasattr(attrs, "get") else None

    if stored_fingerprint is not None:
        fingerprint: str | None = str(stored_fingerprint)
    else:
        params_fn = getattr(dataset, "target_transform_params", None)
        params = params_fn() if callable(params_fn) else None
        fingerprint = None if params is None else TargetPipeline([BorzoiSquashedScale(params)]).fingerprint

    if fingerprint is None:
        return {}
    identity: dict[str, object] = {"target_processing": fingerprint}
    array_name = getattr(targets, "name", None)
    if array_name is not None:
        identity["target_array"] = str(array_name)
    return identity


def build_dataset_cache_identity(dataset: object) -> dict[str, object]:
    """Identify resolved split membership and target metadata for a dataset."""
    try:
        dataset_source = inspect.getsource(type(dataset))
    except (OSError, TypeError):
        dataset_source = repr(type(dataset))
    identity: dict[str, object] = {
        "class": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
        "size": len(cast(Sized, dataset)),
        "source_sha256": hashlib.sha256(dataset_source.encode()).hexdigest(),
    }
    for attribute in ("split", "species", "species_list", "celltype_names", "dataset_sizes"):
        if hasattr(dataset, attribute):
            identity[attribute] = _canonical_value(_attribute(dataset, attribute))
    if hasattr(dataset, "indices"):
        identity["indices"] = _indices_identity(_attribute(dataset, "indices"))
    if hasattr(dataset, "sampling_indices"):
        sampling_indices = _attribute(dataset, "sampling_indices")
        if isinstance(sampling_indices, Mapping):
            identity["sampling_indices"] = {
                str(species): _indices_identity(indices) for species, indices in sorted(sampling_indices.items())
            }
    identity.update(_target_view_identity(dataset))
    nested_datasets = getattr(dataset, "datasets", None)
    if isinstance(nested_datasets, Mapping):
        identity["datasets"] = {
            str(name): build_dataset_cache_identity(nested)
            for name, nested in sorted(nested_datasets.items(), key=lambda pair: str(pair[0]))
        }
    return identity


def _trained_view_identity(model: BaseModel) -> dict[str, str] | None:
    """Per-species fingerprints of the views a model's checkpoint was trained on.

    The model state fingerprint covers weights only, so two checkpoints with identical
    weights but different recorded trained views would otherwise share a cache entry.
    This is the *checkpoint's* trained identity, deliberately distinct from the runtime
    target-view key the dataset identity already carries for the current run.

    Args:
        model: Loaded model, possibly carrying trained views.

    Returns:
        ``{species: fingerprint}``, or ``None`` when the trained views are unknown.
    """
    views = model.trained_target_views
    if not views:
        return None
    return {species: view.fingerprint for species, view in sorted(views.items())}


def build_prediction_cache_identity(
    model: BaseModel,
    model_reference: str | None,
    data_config: Mapping[str, object],
) -> dict[str, object]:
    """Build the model, data, targets, and code identity shared by all splits.

    Args:
        model: Loaded model whose exact state will be fingerprinted.
        model_reference: Manifest model reference used to load ``model``, if known.
        data_config: Fully resolved data-module configuration.

    Returns:
        JSON-compatible cache identity shared by all evaluated splits.
    """
    git_info = get_git_info()
    return {
        "schema_version": PREDICTION_CACHE_SCHEMA_VERSION,
        "model": {
            "reference": model_reference,
            "artifact": _model_artifact_identity(model_reference),
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "state_sha256": _model_state_fingerprint(model),
            "structure": _model_structure_identity(model),
            "target_names": _canonical_value(model.target_names),
            "trained_target_views": _trained_view_identity(model),
            "input_length": model.input_length,
            "bin_size": model.bin_size,
            "output_bins": model.output_bins,
        },
        "data": {
            "config": _canonical_value(data_config),
            "local_sources": _local_source_identities(data_config),
        },
        "code": {
            "regrex_version": regrex.__version__,
            "git_commit": git_info["commit"],
            "git_dirty": git_info["dirty"],
            "prediction_source_sha256": _source_fingerprint(model),
        },
    }


def finalize_prediction_cache_identity(
    base_identity: Mapping[str, object],
    split: str,
    dataset_identity: Mapping[str, object],
    species: str | None,
    target_names: Sequence[str],
    *,
    runtime_pipeline: TargetPipeline | None = None,
) -> tuple[dict[str, object], str]:
    """Fingerprint the split, dataset, head, ordered vocabulary, and runtime target processing.

    Args:
        base_identity: Model, data, and code identity shared by all splits.
        split: Split being evaluated.
        dataset_identity: Identity of the resolved split dataset.
        species: Head/species being evaluated, or ``None`` for a flat single-head run.
        target_names: Ordered track vocabulary of the evaluated head.
        runtime_pipeline: Effective runtime target pipeline applied to this head's targets
            before metrics, or ``None`` for the no-op path. Two runs whose stored targets are
            identical but whose runtime pipelines differ produce different cached targets, so
            the pipeline fingerprint participates in cache identity. The key is omitted
            entirely when there is no pipeline, keeping legacy identities byte-identical.

    Returns:
        The full identity and its fingerprint.
    """
    evaluation: dict[str, object] = {
        "split": split,
        "dataset": dataset_identity,
        "species": species,
        "target_names": list(target_names),
    }
    if runtime_pipeline is not None:
        evaluation["runtime_target_processing"] = runtime_pipeline.fingerprint
    identity = {**base_identity, "evaluation": evaluation}
    fingerprint = hashlib.sha256(_canonical_json(identity).encode()).hexdigest()
    return identity, fingerprint


def serialize_cache_metadata(identity: Mapping[str, object], fingerprint: str) -> str:
    """Serialize non-sensitive cache metadata for storage inside the NPZ file."""
    return _canonical_json(
        {
            "schema_version": identity["schema_version"],
            "fingerprint": fingerprint,
        }
    )
