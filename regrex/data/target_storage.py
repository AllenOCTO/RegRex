"""Selection of source and published derived target arrays.

Chunked materialization of pipelines into new Zarr arrays is a separate, deferred
concern; this module only publishes-record identity and resolves an array by name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypedDict, cast

import zarr

from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.utils.logger import setup_logger

__all__ = [
    "TARGET_MATERIALIZATIONS_ATTR",
    "TARGET_PIPELINE_FINGERPRINT_ATTR",
    "TargetMaterializationData",
    "TargetMaterializationRecord",
    "get_materialization_registry",
    "resolve_target_array",
    "verify_materialization",
]

logger = setup_logger(__name__)

TARGET_PIPELINE_FINGERPRINT_ATTR = "target_processing_fingerprint"
TARGET_MATERIALIZATIONS_ATTR = "target_materializations"
#: Track order the dataset labels tracks with; a derived array must match it or be rejected.
CELLTYPE_NAMES_ATTR = "celltype_names"


class TargetMaterializationData(TypedDict):
    """Canonical serialized schema for a published target materialization."""

    schema_version: int
    array_name: str
    source_array: str
    source_sha256: str
    input_space: str
    output_space: str
    pipeline_fingerprint: str
    materialization_fingerprint: str
    track_names: list[str]
    shape: list[int]
    dtype: str


_TARGET_MATERIALIZATION_FIELDS: frozenset[str] = frozenset(TargetMaterializationData.__required_keys__)


def _freeze_materialization_data(value: TargetMaterializationData) -> Mapping[str, object]:
    """Freeze the mutable sequences in validated materialization data."""
    return MappingProxyType(
        {
            **value,
            "track_names": tuple(value["track_names"]),
            "shape": tuple(value["shape"]),
        }
    )


def _thaw_materialization_data(value: Mapping[str, object]) -> dict[str, object]:
    """Return detached JSON-compatible containers for frozen materialization data."""
    return {
        **value,
        "track_names": list(cast("tuple[str, ...]", value["track_names"])),
        "shape": list(cast("tuple[int, int, int]", value["shape"])),
    }


@dataclass(frozen=True, slots=True, init=False, eq=False)
class TargetMaterializationRecord:
    """Validated immutable view of a published materialization record."""

    _data: Mapping[str, object]
    __hash__ = None

    def __init__(self, data: TargetMaterializationData) -> None:
        validated = self._validate(data)
        object.__setattr__(self, "_data", _freeze_materialization_data(validated))

    @staticmethod
    def _validate(value: Mapping[str, object]) -> TargetMaterializationData:
        """Validate and normalize serialized target-materialization data."""
        keys = set(value)
        missing = sorted(_TARGET_MATERIALIZATION_FIELDS - keys)
        if missing:
            msg = f"target materialization record is missing {missing}"
            logger.error(msg)
            raise KeyError(msg)

        unexpected = sorted(keys - _TARGET_MATERIALIZATION_FIELDS, key=repr)
        if unexpected:
            msg = f"target materialization record contains unexpected fields {unexpected}"
            logger.error(msg)
            raise KeyError(msg)

        schema_version = value["schema_version"]
        if not isinstance(schema_version, int) or isinstance(schema_version, bool):
            msg = f"materialization schema_version must be an int, got {type(schema_version).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        if schema_version != TARGET_PROCESSING_SCHEMA_VERSION:
            msg = (
                f"unsupported target materialization schema_version={schema_version}; "
                f"expected {TARGET_PROCESSING_SCHEMA_VERSION}"
            )
            logger.error(msg)
            raise ValueError(msg)

        def require_string(key: str) -> str:
            item = value[key]
            if not isinstance(item, str):
                msg = f"materialization record {key!r} must be a string, got {type(item).__name__}"
                logger.error(msg)
                raise TypeError(msg)
            if not item:
                msg = f"materialization record {key!r} must not be empty"
                logger.error(msg)
                raise ValueError(msg)
            return item

        array_name = require_string("array_name")
        source_array = require_string("source_array")
        source_sha256 = require_string("source_sha256")
        input_space = require_string("input_space")
        output_space = require_string("output_space")
        pipeline_fingerprint = require_string("pipeline_fingerprint")
        materialization_fingerprint = require_string("materialization_fingerprint")
        dtype = require_string("dtype")

        track_names = value["track_names"]
        if not isinstance(track_names, Sequence) or isinstance(track_names, str | bytes | bytearray):
            msg = "materialization track_names must be a sequence"
            logger.error(msg)
            raise TypeError(msg)
        if not all(isinstance(name, str) for name in track_names):
            msg = "materialization track_names must contain only strings"
            logger.error(msg)
            raise TypeError(msg)
        if not track_names:
            msg = "materialization track_names must contain at least one track"
            logger.error(msg)
            raise ValueError(msg)
        if any(not name for name in track_names):
            msg = "materialization track_names must not contain empty names"
            logger.error(msg)
            raise ValueError(msg)
        if len(set(track_names)) != len(track_names):
            msg = "materialization track_names must be non-empty and unique"
            logger.error(msg)
            raise ValueError(msg)

        shape = value["shape"]
        if not isinstance(shape, Sequence) or isinstance(shape, str | bytes | bytearray):
            msg = "materialization shape must be a sequence"
            logger.error(msg)
            raise TypeError(msg)
        if not all(isinstance(axis, int) and not isinstance(axis, bool) for axis in shape):
            msg = "materialization shape must contain only ints"
            logger.error(msg)
            raise TypeError(msg)
        if len(shape) != 3 or any(axis < 1 for axis in shape):
            msg = f"materialization shape must be positive (N, output_bins, C), got {tuple(shape)}"
            logger.error(msg)
            raise ValueError(msg)
        if shape[-1] != len(track_names):
            msg = f"materialization shape has C={shape[-1]}, but {len(track_names)} track names were recorded"
            logger.error(msg)
            raise ValueError(msg)

        return {
            "schema_version": schema_version,
            "array_name": array_name,
            "source_array": source_array,
            "source_sha256": source_sha256,
            "input_space": input_space,
            "output_space": output_space,
            "pipeline_fingerprint": pipeline_fingerprint,
            "materialization_fingerprint": materialization_fingerprint,
            "track_names": list(cast("Sequence[str]", track_names)),
            "shape": list(cast("Sequence[int]", shape)),
            "dtype": dtype,
        }

    @property
    def schema_version(self) -> int:
        return cast("int", self._data["schema_version"])

    @property
    def array_name(self) -> str:
        return cast("str", self._data["array_name"])

    @property
    def source_array(self) -> str:
        return cast("str", self._data["source_array"])

    @property
    def source_sha256(self) -> str:
        return cast("str", self._data["source_sha256"])

    @property
    def input_space(self) -> str:
        return cast("str", self._data["input_space"])

    @property
    def output_space(self) -> str:
        return cast("str", self._data["output_space"])

    @property
    def pipeline_fingerprint(self) -> str:
        return cast("str", self._data["pipeline_fingerprint"])

    @property
    def materialization_fingerprint(self) -> str:
        return cast("str", self._data["materialization_fingerprint"])

    @property
    def track_names(self) -> tuple[str, ...]:
        return cast("tuple[str, ...]", self._data["track_names"])

    @property
    def shape(self) -> tuple[int, int, int]:
        return cast("tuple[int, int, int]", self._data["shape"])

    @property
    def dtype(self) -> str:
        return cast("str", self._data["dtype"])

    def to_dict(self) -> TargetMaterializationData:
        """Return a detached JSON-compatible registry record."""
        return cast("TargetMaterializationData", _thaw_materialization_data(self._data))

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TargetMaterializationRecord:
        """Restore a registry record, rejecting malformed serialized types instead of coercing them."""
        validated = cls._validate(value)
        record = object.__new__(cls)
        object.__setattr__(record, "_data", _freeze_materialization_data(validated))
        return record

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TargetMaterializationRecord):
            return NotImplemented
        return self._data == other._data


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


def _read_track_names(holder: zarr.Group | zarr.Array) -> tuple[str, ...] | None:
    """Ordered track names recorded on a zarr group or array, or None when absent."""
    raw = holder.attrs.get(CELLTYPE_NAMES_ATTR)
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        msg = f"{CELLTYPE_NAMES_ATTR} must be a sequence of track names"
        logger.error(msg)
        raise ValueError(msg)
    return tuple(str(name) for name in raw)


def _validate_track_order(
    group: zarr.Group,
    target: zarr.Array,
    array_name: str,
    record: TargetMaterializationRecord,
    *,
    dataset_track_names: Sequence[str] | None = None,
) -> None:
    """Reject a derived array whose track order disagrees with the dataset's authoritative labels.

    The dataset's authoritative track order is the tracks annotation's ``track_id``
    (``dataset_track_names``, resolved by the caller). A derived array published in a different
    track order would be silently mislabeled. The record only guarantees
    ``shape[-1] == len(track_names)``, not the order, so it is additionally checked here against
    every per-array ``celltype_names`` attr present (group, source array, and the selected array)
    -- not just the first found -- since those disagreeing among themselves is itself an
    inconsistency to reject. That comparison is target-processing's own concern for internal
    consistency of a derived array's recorded attrs; it does not replace the tracks annotation as
    the dataset's label source.
    """
    source = group["target"] if "target" in group else None
    checks = [
        ("group celltype_names", _read_track_names(group)),
        ("source array celltype_names", _read_track_names(source) if isinstance(source, zarr.Array) else None),
        (f"array {array_name!r} celltype_names", _read_track_names(target)),
    ]
    if dataset_track_names is not None:
        checks.append(("tracks annotation track_id", tuple(dataset_track_names)))
    for label, names in checks:
        if names is not None and names != record.track_names:
            msg = (
                f"target array {array_name!r} track order {record.track_names} disagrees with "
                f"{label} {names}; the dataset would mislabel tracks"
            )
            logger.error(msg)
            raise ValueError(msg)


def resolve_target_array(
    group: zarr.Group,
    array_name: str = "target",
    *,
    expected_pipeline_fingerprint: str | None = None,
    track_names: Sequence[str] | None = None,
) -> zarr.Array:
    """Resolve a source or published derived target array.

    The canonical source array named "target" remains backwards compatible.
    Any other array must have a completed record in the materialization registry.

    Args:
        group: The species group.
        array_name: Source or published derived target array to resolve.
        expected_pipeline_fingerprint: When resolving a derived array, the pipeline fingerprint
            it must carry.
        track_names: The dataset's authoritative track order (the tracks annotation's
            ``track_id``), checked against a derived array's recorded track order.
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
    _validate_track_order(group, target, array_name, record, dataset_track_names=track_names)
    if expected_pipeline_fingerprint is not None and record.pipeline_fingerprint != expected_pipeline_fingerprint:
        msg = (
            f"target array {array_name!r} has pipeline fingerprint {record.pipeline_fingerprint}, "
            f"expected {expected_pipeline_fingerprint}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return target


def verify_materialization(group: zarr.Group, name: str, *, track_names: Sequence[str] | None = None) -> None:
    """Check target array ``name`` against its materialization record, when it has one.

    ``target`` and arrays without a record pass unchanged: a ``target__*`` array may be a
    supplied named target whose kind is declared in the target metadata and which never had a
    pipeline. Only pipeline-derived arrays can disagree with the tracks annotation's order, and
    those carry a record, which is checked here (fingerprint, shape, dtype and ``track_names``).

    Args:
        group: The species group.
        name: Stored target array name.
        track_names: The dataset's track order (the tracks annotation's ``track_id``), compared
            with a record's ``track_names``.

    Raises:
        ValueError: The record disagrees with the array or with ``track_names``.
    """
    if name == "target" or name not in get_materialization_registry(group):
        return
    resolve_target_array(group, name, track_names=track_names)
