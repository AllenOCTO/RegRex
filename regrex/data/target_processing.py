"""Contracts for reproducible target-space processing.

This module separates target-processing definitions from their execution. A
pipeline records ordered, fitted stages and can be applied lazily or materialized
by storage-specific code without changing its identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Protocol, cast, runtime_checkable

import torch

from regrex.utils.logger import setup_logger

__all__ = [
    "TARGET_PROCESSING_SCHEMA_VERSION",
    "ApplicationKind",
    "InverseKind",
    "TargetChunk",
    "TargetChunkSource",
    "TargetFitter",
    "TargetPipeline",
    "TargetStageRecord",
    "TargetTransform",
]

logger = setup_logger(__name__)

TARGET_PROCESSING_SCHEMA_VERSION = 1

type InverseKind = Literal["exact", "approximate", "lossy", "unavailable"]
type ApplicationKind = Literal["pointwise", "per_track", "neighborhood", "global"]

# Only these can run through the masked forward_chunk gather: it collapses the
# (B, output_bins) layout, so neighborhood/global stages must be materialized instead.
_LAZY_SAFE_APPLICATIONS = frozenset({"pointwise", "per_track"})


def _normalize_json(value: object, path: str = "parameters") -> object:
    """Return a deterministic JSON-compatible copy of the value."""
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                msg = f"{path} keys must be strings, got {type(key).__name__}"
                logger.error(msg)
                raise TypeError(msg)
            normalized[key] = _normalize_json(item, f"{path}.{key}")
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_normalize_json(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f"{path} must contain only finite floats, got {value}"
            logger.error(msg)
            raise ValueError(msg)
        return value

    msg = f"{path} contains non-JSON value of type {type(value).__name__}"
    logger.error(msg)
    raise TypeError(msg)


def _freeze_json(value: object) -> object:
    """Recursively freeze a normalized JSON value."""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    """Convert frozen JSON state back to ordinary containers."""
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: object) -> str:
    """Serialize a validated identity deterministically."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class TargetStageRecord:
    """Serializable identity and fitted state for one target-processing stage.

    Args:
        name: Stable stage identifier.
        implementation_version: Version of the stage algorithm.
        input_space: Target space consumed by the stage.
        output_space: Target space produced by the stage.
        inverse_kind: Accuracy or availability of the inverse operation.
        application: How the stage reads its input; gates lazy vs materialized execution.
        fit_scope: Rows used to fit state, such as "all" or "external".
        track_names: Ordered identifiers aligned to the target C axis.
        generator: Fully-qualified callable that produced or initialized this stage's state
            (e.g. the fitter for data-fitted state, or the loader for declared params).
        regrex_version: RegRex version at creation. Provenance only, so it is excluded from
            the fingerprint: a version bump must not change a stage's identity.
        parameters: JSON-compatible configured and fitted state.
        schema_version: Storage schema for this record.
    """

    name: str
    implementation_version: str
    input_space: str
    output_space: str
    inverse_kind: InverseKind
    application: ApplicationKind
    fit_scope: str
    track_names: tuple[str, ...]
    generator: str
    regrex_version: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    schema_version: int = TARGET_PROCESSING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "name",
            "implementation_version",
            "input_space",
            "output_space",
            "fit_scope",
            "generator",
            "regrex_version",
        ):
            if not getattr(self, field_name):
                msg = f"TargetStageRecord.{field_name} must not be empty"
                logger.error(msg)
                raise ValueError(msg)
        if self.inverse_kind not in {"exact", "approximate", "lossy", "unavailable"}:
            msg = f"unsupported inverse_kind {self.inverse_kind!r}"
            logger.error(msg)
            raise ValueError(msg)
        if self.application not in {"pointwise", "per_track", "neighborhood", "global"}:
            msg = f"unsupported application {self.application!r}"
            logger.error(msg)
            raise ValueError(msg)
        if self.schema_version != TARGET_PROCESSING_SCHEMA_VERSION:
            msg = (
                f"unsupported target-processing schema_version={self.schema_version}; "
                f"expected {TARGET_PROCESSING_SCHEMA_VERSION}"
            )
            logger.error(msg)
            raise ValueError(msg)
        if not self.track_names:
            msg = "TargetStageRecord.track_names must contain at least one track"
            logger.error(msg)
            raise ValueError(msg)
        if any(not name for name in self.track_names):
            msg = "TargetStageRecord.track_names must not contain empty names"
            logger.error(msg)
            raise ValueError(msg)
        if len(set(self.track_names)) != len(self.track_names):
            msg = "TargetStageRecord.track_names must be unique and ordered"
            logger.error(msg)
            raise ValueError(msg)

        normalized = _normalize_json(self.parameters)
        object.__setattr__(self, "parameters", cast("Mapping[str, object]", _freeze_json(normalized)))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible representation."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "implementation_version": self.implementation_version,
            "input_space": self.input_space,
            "output_space": self.output_space,
            "inverse_kind": self.inverse_kind,
            "application": self.application,
            "fit_scope": self.fit_scope,
            "track_names": list(self.track_names),
            "generator": self.generator,
            "regrex_version": self.regrex_version,
            "parameters": _thaw_json(self.parameters),
        }

    def identity(self) -> dict[str, object]:
        """Fingerprint-relevant fields: what the stage does, excluding provenance."""
        return {key: value for key, value in self.to_dict().items() if key not in ("generator", "regrex_version")}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetStageRecord:
        """Restore and validate a stage record."""
        required = {
            "schema_version",
            "name",
            "implementation_version",
            "input_space",
            "output_space",
            "inverse_kind",
            "application",
            "fit_scope",
            "track_names",
            "generator",
            "regrex_version",
            "parameters",
        }
        missing = sorted(required - set(value))
        if missing:
            msg = f"target stage record is missing {missing}"
            logger.error(msg)
            raise KeyError(msg)

        track_names = value["track_names"]
        parameters = value["parameters"]
        if not isinstance(track_names, Sequence) or isinstance(track_names, str | bytes):
            msg = "target stage record track_names must be a sequence"
            logger.error(msg)
            raise TypeError(msg)
        if not isinstance(parameters, Mapping):
            msg = "target stage record parameters must be a mapping"
            logger.error(msg)
            raise TypeError(msg)

        return cls(
            schema_version=int(cast("int", value["schema_version"])),
            name=str(value["name"]),
            implementation_version=str(value["implementation_version"]),
            input_space=str(value["input_space"]),
            output_space=str(value["output_space"]),
            inverse_kind=cast("InverseKind", value["inverse_kind"]),
            application=cast("ApplicationKind", value["application"]),
            fit_scope=str(value["fit_scope"]),
            track_names=tuple(str(name) for name in track_names),
            generator=str(value["generator"]),
            regrex_version=str(value["regrex_version"]),
            parameters=cast("Mapping[str, object]", parameters),
        )


@dataclass(frozen=True)
class TargetChunk:
    """Target values and optional bin-validity mask.

    Args:
        values: Target tensor shaped (B, output_bins, C).
        valid_mask: Optional boolean mask shaped (B, output_bins). Invalid
            bins are excluded from fitting and retain their source fill value.
    """

    values: torch.Tensor
    valid_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.values.dim() != 3:
            msg = f"target values must have shape (B, output_bins, C), got {tuple(self.values.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if self.valid_mask is None:
            return
        if self.valid_mask.dtype != torch.bool:
            msg = f"target valid_mask must be boolean, got {self.valid_mask.dtype}"
            logger.error(msg)
            raise TypeError(msg)
        if tuple(self.valid_mask.shape) != tuple(self.values.shape[:2]):
            msg = (
                f"target valid_mask shape {tuple(self.valid_mask.shape)} must match "
                f"(B, output_bins)={tuple(self.values.shape[:2])}"
            )
            logger.error(msg)
            raise ValueError(msg)
        # forward_chunk indexes values with the mask, which raises a cryptic low-level error
        # on a device mismatch; surface it here instead.
        if self.valid_mask.device != self.values.device:
            msg = f"target valid_mask device {self.valid_mask.device} must match values device {self.values.device}"
            logger.error(msg)
            raise ValueError(msg)


@runtime_checkable
class TargetTransform(Protocol):
    """An immutable fitted transform between two named target spaces."""

    @property
    def record(self) -> TargetStageRecord:
        """Serializable identity and fitted state."""
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (B, output_bins, C) targets into the output space."""
        ...

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Map targets back toward the input space when supported."""
        ...


@runtime_checkable
class TargetChunkSource(Protocol):
    """A reusable source of target chunks for data-dependent fitting."""

    @property
    def target_space(self) -> str:
        """Space of values returned by iter_chunks()."""
        ...

    @property
    def track_names(self) -> tuple[str, ...]:
        """Track identifiers aligned to the C axis."""
        ...

    def iter_chunks(self) -> Iterator[TargetChunk]:
        """Return a fresh iterator for one pass over all target rows."""
        ...


@runtime_checkable
class TargetFitter(Protocol):
    """Fit a target transform from a reusable chunk source."""

    def fit(self, source: TargetChunkSource) -> TargetTransform:
        """Fit over the source and return an immutable transform."""
        ...


class TargetPipeline:
    """Ordered fitted target transforms with deterministic provenance."""

    def __init__(self, transforms: Sequence[TargetTransform]) -> None:
        if not transforms:
            msg = "TargetPipeline requires at least one transform"
            logger.error(msg)
            raise ValueError(msg)

        self._transforms = tuple(transforms)
        self._records = tuple(transform.record for transform in self._transforms)
        first_tracks = self._records[0].track_names

        for previous, current in zip(self._records, self._records[1:], strict=False):
            if previous.output_space != current.input_space:
                msg = (
                    f"target stage order is invalid: {previous.name!r} outputs "
                    f"{previous.output_space!r}, but {current.name!r} expects {current.input_space!r}"
                )
                logger.error(msg)
                raise ValueError(msg)
            if current.track_names != first_tracks:
                msg = f"target stage {current.name!r} track order does not match {self._records[0].name!r}"
                logger.error(msg)
                raise ValueError(msg)

    @property
    def records(self) -> tuple[TargetStageRecord, ...]:
        """Stage records in application order."""
        return self._records

    @property
    def track_names(self) -> tuple[str, ...]:
        """Track identifiers aligned to the target C axis."""
        return self._records[0].track_names

    @property
    def input_space(self) -> str:
        """Space consumed by the first stage."""
        return self._records[0].input_space

    @property
    def output_space(self) -> str:
        """Space produced by the last stage."""
        return self._records[-1].output_space

    def to_dict(self) -> dict[str, object]:
        """Return ordered JSON-compatible provenance."""
        return {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "stages": [record.to_dict() for record in self._records],
        }

    @property
    def fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of ordered stage identity.

        Built from each stage's ``identity()`` (not ``to_dict()``) so provenance such as
        ``generator`` and ``regrex_version`` does not change what the pipeline is.
        """
        identity = {
            "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
            "stages": [record.identity() for record in self._records],
        }
        return hashlib.sha256(_canonical_json(identity).encode()).hexdigest()

    def _validate_values(self, x: torch.Tensor) -> None:
        if x.dim() != 3:
            msg = f"target pipeline expects (B, output_bins, C), got {tuple(x.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if x.shape[-1] != len(self.track_names):
            msg = f"target pipeline has C={len(self.track_names)} tracks, but input has C={x.shape[-1]}"
            logger.error(msg)
            raise ValueError(msg)

    @staticmethod
    def _validate_result(before: torch.Tensor, after: torch.Tensor, stage_name: str) -> None:
        if tuple(after.shape) != tuple(before.shape):
            msg = f"target stage {stage_name!r} changed shape from {tuple(before.shape)} to {tuple(after.shape)}"
            logger.error(msg)
            raise ValueError(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stages in recorded order."""
        self._validate_values(x)
        result = x
        for transform, record in zip(self._transforms, self._records, strict=True):
            updated = transform.forward(result)
            self._validate_result(result, updated, record.name)
            result = updated
        return result

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply supported inverses in reverse stage order."""
        self._validate_values(x)
        result = x
        for transform, record in zip(reversed(self._transforms), reversed(self._records), strict=True):
            if record.inverse_kind == "unavailable":
                msg = f"target stage {record.name!r} has no inverse"
                logger.error(msg)
                raise NotImplementedError(msg)
            updated = transform.inverse(result)
            self._validate_result(result, updated, record.name)
            result = updated
        return result

    def validate_target_space(self, *, track_names: Sequence[str], output_space: str) -> None:
        """Assert this pipeline produces the target view a model expects."""
        if tuple(track_names) != self.track_names:
            msg = f"pipeline tracks {self.track_names} do not match expected {tuple(track_names)}"
            logger.error(msg)
            raise ValueError(msg)
        if output_space != self.output_space:
            msg = f"pipeline output space {self.output_space!r} does not match expected {output_space!r}"
            logger.error(msg)
            raise ValueError(msg)

    def forward_chunk(self, chunk: TargetChunk) -> TargetChunk:
        """Transform valid bins and preserve invalid source fill values."""
        self._validate_values(chunk.values)
        if chunk.valid_mask is None:
            return TargetChunk(self.forward(chunk.values))

        # The gather below flattens (B, output_bins), which only preserves results
        # for stages whose output depends on nothing but each element and its track.
        unsafe = [record.name for record in self._records if record.application not in _LAZY_SAFE_APPLICATIONS]
        if unsafe:
            msg = f"masked forward_chunk supports only pointwise/per-track stages; materialize instead for {unsafe}"
            logger.error(msg)
            raise ValueError(msg)

        flat_values = chunk.values.reshape(-1, chunk.values.shape[-1])
        flat_mask = chunk.valid_mask.reshape(-1)
        if not bool(flat_mask.any()):
            return TargetChunk(chunk.values.clone(), chunk.valid_mask)

        valid_values = flat_values[flat_mask].unsqueeze(0)
        transformed = self.forward(valid_values).squeeze(0)
        output = flat_values.clone()
        output[flat_mask] = transformed
        return TargetChunk(output.reshape_as(chunk.values), chunk.valid_mask)
