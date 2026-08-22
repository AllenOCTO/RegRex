"""Selection of source and published derived target arrays.

Chunked materialization of pipelines into new Zarr arrays is a separate, deferred
concern; this module only publishes-record identity and resolves an array by name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import zarr

from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.utils.logger import setup_logger

__all__ = [
    "TARGET_MATERIALIZATIONS_ATTR",
    "TARGET_PIPELINE_FINGERPRINT_ATTR",
    "TargetMaterializationRecord",
    "get_materialization_registry",
    "resolve_target_array",
]

logger = setup_logger(__name__)

TARGET_PIPELINE_FINGERPRINT_ATTR = "target_processing_fingerprint"
TARGET_MATERIALIZATIONS_ATTR = "target_materializations"


@dataclass(frozen=True)
class TargetMaterializationRecord:
    """Published identity of a completed derived target array."""

    array_name: str
    source_array: str
    source_sha256: str
    input_space: str
    output_space: str
    pipeline_fingerprint: str
    materialization_fingerprint: str
    track_names: tuple[str, ...]
    shape: tuple[int, int, int]
    dtype: str
    schema_version: int = TARGET_PROCESSING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "array_name",
            "source_array",
            "source_sha256",
            "input_space",
            "output_space",
            "pipeline_fingerprint",
            "materialization_fingerprint",
            "dtype",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                msg = f"TargetMaterializationRecord.{field_name} must be a non-empty string"
                logger.error(msg)
                raise ValueError(msg)
        if self.schema_version != TARGET_PROCESSING_SCHEMA_VERSION:
            msg = (
                f"unsupported target materialization schema_version={self.schema_version}; "
                f"expected {TARGET_PROCESSING_SCHEMA_VERSION}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if not self.track_names or len(set(self.track_names)) != len(self.track_names):
            msg = "materialization track_names must be non-empty and unique"
            logger.error(msg)
            raise ValueError(msg)
        if len(self.shape) != 3 or any(axis < 1 for axis in self.shape):
            msg = f"materialization shape must be positive (N, output_bins, C), got {self.shape}"
            logger.error(msg)
            raise ValueError(msg)
        if self.shape[-1] != len(self.track_names):
            msg = f"materialization shape has C={self.shape[-1]}, but {len(self.track_names)} track names were recorded"
            logger.error(msg)
            raise ValueError(msg)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible registry record."""
        return {
            "schema_version": self.schema_version,
            "array_name": self.array_name,
            "source_array": self.source_array,
            "source_sha256": self.source_sha256,
            "input_space": self.input_space,
            "output_space": self.output_space,
            "pipeline_fingerprint": self.pipeline_fingerprint,
            "materialization_fingerprint": self.materialization_fingerprint,
            "track_names": list(self.track_names),
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetMaterializationRecord:
        """Restore and validate a registry record."""
        required = {
            "schema_version",
            "array_name",
            "source_array",
            "source_sha256",
            "input_space",
            "output_space",
            "pipeline_fingerprint",
            "materialization_fingerprint",
            "track_names",
            "shape",
            "dtype",
        }
        missing = sorted(required - set(value))
        if missing:
            msg = f"target materialization record is missing {missing}"
            logger.error(msg)
            raise KeyError(msg)

        track_names = value["track_names"]
        shape = value["shape"]
        if not isinstance(track_names, Sequence) or isinstance(track_names, str | bytes):
            msg = "materialization track_names must be a sequence"
            logger.error(msg)
            raise TypeError(msg)
        if not isinstance(shape, Sequence) or isinstance(shape, str | bytes):
            msg = "materialization shape must be a sequence"
            logger.error(msg)
            raise TypeError(msg)

        return cls(
            schema_version=int(cast("int", value["schema_version"])),
            array_name=str(value["array_name"]),
            source_array=str(value["source_array"]),
            source_sha256=str(value["source_sha256"]),
            input_space=str(value["input_space"]),
            output_space=str(value["output_space"]),
            pipeline_fingerprint=str(value["pipeline_fingerprint"]),
            materialization_fingerprint=str(value["materialization_fingerprint"]),
            track_names=tuple(str(name) for name in track_names),
            shape=cast("tuple[int, int, int]", tuple(int(axis) for axis in shape)),
            dtype=str(value["dtype"]),
        )


def get_materialization_registry(group: zarr.Group) -> dict[str, TargetMaterializationRecord]:
    """Read and validate published target materializations."""
    raw = group.attrs.get(TARGET_MATERIALIZATIONS_ATTR, {})
    if not isinstance(raw, Mapping):
        msg = f"{TARGET_MATERIALIZATIONS_ATTR} must be a mapping"
        logger.error(msg)
        raise ValueError(msg)

    registry: dict[str, TargetMaterializationRecord] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not isinstance(value, Mapping):
            msg = f"{TARGET_MATERIALIZATIONS_ATTR} contains a malformed entry"
            logger.error(msg)
            raise ValueError(msg)
        record = TargetMaterializationRecord.from_dict(cast("Mapping[str, object]", value))
        if record.array_name != name:
            msg = f"materialization registry key {name!r} disagrees with record {record.array_name!r}"
            logger.error(msg)
            raise ValueError(msg)
        registry[name] = record
    return registry


def resolve_target_array(
    group: zarr.Group,
    array_name: str = "target",
    *,
    expected_pipeline_fingerprint: str | None = None,
) -> zarr.Array:
    """Resolve a source or published derived target array.

    The canonical source array named "target" remains backwards compatible.
    Any other array must have a completed record in the materialization registry.
    """
    if array_name not in group:
        msg = f"target array {array_name!r} does not exist"
        logger.error(msg)
        raise KeyError(msg)

    target = group[array_name]
    if not isinstance(target, zarr.Array):
        msg = f"target entry {array_name!r} is not a Zarr array"
        logger.error(msg)
        raise TypeError(msg)

    if array_name == "target":
        # The raw source has no pipeline, so a caller expecting a processed view
        # asked for the wrong array rather than getting a silent unprocessed one.
        if expected_pipeline_fingerprint is not None:
            msg = (
                "source target 'target' has no pipeline, but a materialization with fingerprint "
                f"{expected_pipeline_fingerprint} was expected"
            )
            logger.error(msg)
            raise ValueError(msg)
        return target

    registry = get_materialization_registry(group)
    if array_name not in registry:
        msg = f"target array {array_name!r} exists but is not a published materialization"
        logger.error(msg)
        raise ValueError(msg)

    record = registry[array_name]
    stored_fingerprint = target.attrs.get(TARGET_PIPELINE_FINGERPRINT_ATTR)
    if stored_fingerprint != record.pipeline_fingerprint:
        msg = f"target array {array_name!r} pipeline fingerprint disagrees with its registry record"
        logger.error(msg)
        raise ValueError(msg)
    # The registry promises specific target dimensions; a resized or mis-published array must
    # not pass selection and deliver incompatible shapes/dtypes downstream.
    if tuple(target.shape) != record.shape:
        msg = f"target array {array_name!r} shape {tuple(target.shape)} disagrees with its record {record.shape}"
        logger.error(msg)
        raise ValueError(msg)
    if str(target.dtype) != record.dtype:
        msg = f"target array {array_name!r} dtype {target.dtype} disagrees with its record {record.dtype!r}"
        logger.error(msg)
        raise ValueError(msg)
    if expected_pipeline_fingerprint is not None and record.pipeline_fingerprint != expected_pipeline_fingerprint:
        msg = (
            f"target array {array_name!r} has pipeline fingerprint {record.pipeline_fingerprint}, "
            f"expected {expected_pipeline_fingerprint}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return target
