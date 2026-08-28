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
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Annotated,
    Literal,
    Protocol,
    TypedDict,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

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
    "TargetStageData",
    "TargetStageRecord",
    "TargetTransform",
    "records_fingerprint",
]

logger = setup_logger(__name__)

TARGET_PROCESSING_SCHEMA_VERSION = 1

type InverseKind = Literal["exact", "approximate", "lossy", "unavailable"]
#: How a stage reads its input. ``pointwise`` and ``per_track`` are elementwise over
#: ``(B, output_bins)`` (``per_track`` adds track-indexed state), so masking never lets an
#: invalid bin affect a valid one; ``neighborhood`` and ``global`` read other bins or the batch
#: and must be materialized. ``forward_chunk`` accepts only the first two.
type ApplicationKind = Literal["pointwise", "per_track", "neighborhood", "global"]

_LAZY_SAFE_APPLICATIONS = frozenset({"pointwise", "per_track"})


@dataclass(frozen=True)
class _TargetStageField:
    fingerprint: bool = True


_IDENTITY_FIELD = _TargetStageField()
_PROVENANCE_FIELD = _TargetStageField(fingerprint=False)


class TargetStageData(TypedDict):
    """Canonical serialized schema for a target-processing stage."""

    schema_version: Annotated[int, _IDENTITY_FIELD]
    name: Annotated[str, _IDENTITY_FIELD]
    implementation_version: Annotated[str, _IDENTITY_FIELD]
    input_space: Annotated[str, _IDENTITY_FIELD]
    output_space: Annotated[str, _IDENTITY_FIELD]
    inverse_kind: Annotated[InverseKind, _IDENTITY_FIELD]
    application: Annotated[ApplicationKind, _IDENTITY_FIELD]
    fit_scope: Annotated[str, _IDENTITY_FIELD]
    track_names: Annotated[list[str], _IDENTITY_FIELD]
    generator: Annotated[str, _PROVENANCE_FIELD]
    regrex_version: Annotated[str, _PROVENANCE_FIELD]
    parameters: Annotated[dict[str, object], _IDENTITY_FIELD]


def _target_stage_field(annotation: object) -> _TargetStageField:
    """Return target-stage metadata attached to an annotated schema field."""
    if get_origin(annotation) is Annotated:
        for metadata in get_args(annotation)[1:]:
            if isinstance(metadata, _TargetStageField):
                return metadata

    msg = f"TargetStageData annotation {annotation!r} is missing _TargetStageField metadata"
    logger.error(msg)
    raise TypeError(msg)


_TARGET_STAGE_FIELDS: frozenset[str] = frozenset(TargetStageData.__required_keys__)
_TARGET_STAGE_IDENTITY_FIELDS: tuple[str, ...] = tuple(
    name
    for name, annotation in get_type_hints(TargetStageData, include_extras=True).items()
    if _target_stage_field(annotation).fingerprint
)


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


@dataclass(frozen=True, slots=True, init=False)
class TargetStageRecord:
    """Immutable validated wrapper around serialized target-stage data."""

    _data: Mapping[str, object]

    def __init__(self, data: TargetStageData) -> None:
        validated = self._validate(data)
        object.__setattr__(self, "_data", cast("Mapping[str, object]", _freeze_json(validated)))

    @staticmethod
    def _validate(value: Mapping[str, object]) -> TargetStageData:
        """Validate and normalize serialized target-stage data."""
        keys = set(value)
        missing = sorted(_TARGET_STAGE_FIELDS - keys)
        if missing:
            msg = f"target stage record is missing {missing}"
            logger.error(msg)
            raise KeyError(msg)

        unexpected = sorted(keys - _TARGET_STAGE_FIELDS, key=repr)
        if unexpected:
            msg = f"target stage record has unexpected fields {unexpected}"
            logger.error(msg)
            raise KeyError(msg)

        schema_version = value["schema_version"]
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            msg = f"target stage record schema_version must be an int, got {type(schema_version).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        if schema_version != TARGET_PROCESSING_SCHEMA_VERSION:
            msg = (
                f"unsupported target-processing schema_version={schema_version}; "
                f"expected {TARGET_PROCESSING_SCHEMA_VERSION}"
            )
            logger.error(msg)
            raise ValueError(msg)

        def require_string(key: str) -> str:
            item = value[key]
            if not isinstance(item, str):
                msg = f"target stage record {key!r} must be a string, got {type(item).__name__}"
                logger.error(msg)
                raise TypeError(msg)
            if not item:
                msg = f"target stage record {key!r} must not be empty"
                logger.error(msg)
                raise ValueError(msg)
            return item

        name = require_string("name")
        implementation_version = require_string("implementation_version")
        input_space = require_string("input_space")
        output_space = require_string("output_space")
        inverse_kind_value = require_string("inverse_kind")
        application_value = require_string("application")
        fit_scope = require_string("fit_scope")
        generator = require_string("generator")
        regrex_version = require_string("regrex_version")

        if inverse_kind_value not in {"exact", "approximate", "lossy", "unavailable"}:
            msg = f"unsupported inverse_kind {inverse_kind_value!r}"
            logger.error(msg)
            raise ValueError(msg)
        if application_value not in {"pointwise", "per_track", "neighborhood", "global"}:
            msg = f"unsupported application {application_value!r}"
            logger.error(msg)
            raise ValueError(msg)

        track_names = value["track_names"]
        if not isinstance(track_names, Sequence) or isinstance(track_names, str | bytes | bytearray):
            msg = "target stage record track_names must be a sequence"
            logger.error(msg)
            raise TypeError(msg)
        if not all(isinstance(track_name, str) for track_name in track_names):
            msg = "target stage record track_names must contain only strings"
            logger.error(msg)
            raise TypeError(msg)
        if not track_names:
            msg = "TargetStageRecord.track_names must contain at least one track"
            logger.error(msg)
            raise ValueError(msg)
        if any(not track_name for track_name in track_names):
            msg = "TargetStageRecord.track_names must not contain empty names"
            logger.error(msg)
            raise ValueError(msg)
        if len(set(track_names)) != len(track_names):
            msg = "TargetStageRecord.track_names must be unique and ordered"
            logger.error(msg)
            raise ValueError(msg)

        parameters = value["parameters"]
        if not isinstance(parameters, Mapping):
            msg = "TargetStageRecord.parameters must be a mapping"
            logger.error(msg)
            raise TypeError(msg)
        normalized_parameters = cast("dict[str, object]", _normalize_json(parameters))

        return {
            "schema_version": schema_version,
            "name": name,
            "implementation_version": implementation_version,
            "input_space": input_space,
            "output_space": output_space,
            "inverse_kind": cast("InverseKind", inverse_kind_value),
            "application": cast("ApplicationKind", application_value),
            "fit_scope": fit_scope,
            "track_names": list(cast("Sequence[str]", track_names)),
            "generator": generator,
            "regrex_version": regrex_version,
            "parameters": normalized_parameters,
        }

    @property
    def schema_version(self) -> int:
        return cast("int", self._data["schema_version"])

    @property
    def name(self) -> str:
        return cast("str", self._data["name"])

    @property
    def implementation_version(self) -> str:
        return cast("str", self._data["implementation_version"])

    @property
    def input_space(self) -> str:
        return cast("str", self._data["input_space"])

    @property
    def output_space(self) -> str:
        return cast("str", self._data["output_space"])

    @property
    def inverse_kind(self) -> InverseKind:
        return cast("InverseKind", self._data["inverse_kind"])

    @property
    def application(self) -> ApplicationKind:
        return cast("ApplicationKind", self._data["application"])

    @property
    def fit_scope(self) -> str:
        return cast("str", self._data["fit_scope"])

    @property
    def track_names(self) -> tuple[str, ...]:
        return cast("tuple[str, ...]", self._data["track_names"])

    @property
    def generator(self) -> str:
        return cast("str", self._data["generator"])

    @property
    def regrex_version(self) -> str:
        return cast("str", self._data["regrex_version"])

    @property
    def parameters(self) -> Mapping[str, object]:
        return cast("Mapping[str, object]", self._data["parameters"])

    def to_dict(self) -> TargetStageData:
        """Return a JSON-compatible representation."""
        return cast("TargetStageData", _thaw_json(self._data))

    def identity(self) -> dict[str, object]:
        """Fingerprint-relevant fields: what the stage does, excluding provenance."""
        serialized: Mapping[str, object] = self.to_dict()
        return {name: serialized[name] for name in _TARGET_STAGE_IDENTITY_FIELDS}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetStageRecord:
        """Restore a stage record, rejecting malformed serialized types instead of coercing them."""
        validated = cls._validate(value)
        record = object.__new__(cls)
        object.__setattr__(record, "_data", cast("Mapping[str, object]", _freeze_json(validated)))
        return record


def records_fingerprint(records: Sequence[TargetStageRecord]) -> str:
    """Stable SHA-256 fingerprint of an ordered stage-record sequence.

    Shared by :attr:`TargetPipeline.fingerprint` and the storage layer so a fingerprint
    read back from a store can be recomputed from its own records without rebuilding the
    transforms, and both sides can never drift apart.

    Args:
        records: Stage records in application order.

    Returns:
        Hex SHA-256 digest of the canonical JSON of the ordered stage identities.
    """
    identity = {
        "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
        "stages": [record.identity() for record in records],
    }
    return hashlib.sha256(_canonical_json(identity).encode()).hexdigest()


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
        return records_fingerprint(self._records)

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

        unsafe = [record.name for record in self._records if record.application not in _LAZY_SAFE_APPLICATIONS]
        if unsafe:
            msg = f"masked forward_chunk supports only pointwise/per-track stages; materialize instead for {unsafe}"
            logger.error(msg)
            raise ValueError(msg)

        # Gather only valid bins so invalid source fill never reaches a stage's domain (a neutral
        # fill could still be rejected, or become so mid-pipeline). An all-invalid mask gathers an
        # empty tensor and scatters nothing, so no scalar mask check is needed.
        flat_values = chunk.values.reshape(-1, chunk.values.shape[-1])
        flat_mask = chunk.valid_mask.reshape(-1)
        transformed = self.forward(flat_values[flat_mask].unsqueeze(0)).squeeze(0)
        output = flat_values.clone()
        output[flat_mask] = transformed
        return TargetChunk(output.reshape_as(chunk.values), chunk.valid_mask)
