"""Deterministic identities for evaluation prediction caches."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping, Sequence, Sized
from pathlib import Path
from typing import cast

import numpy as np
import torch

import regrex
from regrex.models.base import BaseModel
from regrex.training import batch_utils
from regrex.utils.versioning import get_git_info

PREDICTION_CACHE_SCHEMA_VERSION = 2
_PATH_KEY_SUFFIXES = ("_path", "_root", "_dir")
_ZARR_METADATA_NAMES = {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}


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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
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


def _source_fingerprint(model: BaseModel) -> str:
    """Hash prediction-path and model-class source for dirty-checkout safety."""
    digest = hashlib.sha256()
    source_objects = (
        type(model),
        batch_utils.process_single_batch,
        batch_utils.process_multi_batch,
    )
    for source_object in source_objects:
        try:
            source = inspect.getsource(source_object)
        except (OSError, TypeError):
            source = repr(source_object)
        digest.update(source.encode())
    for source_path in (Path(__file__), Path(__file__).with_name("predictor.py")):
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
    nested_datasets = getattr(dataset, "datasets", None)
    if isinstance(nested_datasets, Mapping):
        identity["datasets"] = {
            str(name): build_dataset_cache_identity(nested)
            for name, nested in sorted(nested_datasets.items(), key=lambda pair: str(pair[0]))
        }
    return identity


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
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "state_sha256": _model_state_fingerprint(model),
            "target_names": _canonical_value(model.target_names),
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
    species_list: list[str] | None,
) -> tuple[dict[str, object], str]:
    """Add split-specific inputs and return the identity with its SHA-256 digest."""
    identity = {
        **base_identity,
        "evaluation": {
            "split": split,
            "dataset": dataset_identity,
            "species_list": species_list,
        },
    }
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
