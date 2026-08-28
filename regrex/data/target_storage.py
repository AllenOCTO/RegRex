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
from zarr.core.common import JSON

from regrex.data.target_processing import (
    TARGET_PROCESSING_SCHEMA_VERSION,
    TargetPipeline,
    TargetStageRecord,
    records_fingerprint,
)
from regrex.data.target_transforms import SQUASHED_SCALE_ZARR_ATTRS, SQUASHED_SPACE
from regrex.utils.logger import setup_logger

__all__ = [
    "TARGET_MATERIALIZATIONS_ATTR",
    "TARGET_PIPELINE_FINGERPRINT_ATTR",
    "TARGET_PROCESSING_GROUP",
    "TARGET_PROCESSING_STAGES_ATTR",
    "TargetMaterializationData",
    "TargetMaterializationRecord",
    "get_materialization_registry",
    "load_fitted_pipeline_records",
    "persist_fitted_pipeline",
    "persisted_pipeline_species",
    "resolve_target_array",
    "stored_target_output_space",
    "validate_runtime_pipeline_space",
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

#: Subgroup holding persisted data-fitted pipeline provenance. Externally
#: parameterized stages (e.g. Borzoi's soft-clip) reconstruct from config and are
#: never written here; only fitted state that cannot be re-derived is persisted.
TARGET_PROCESSING_GROUP = "target_processing"
TARGET_PROCESSING_STAGES_ATTR = "stages"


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
) -> None:
    """Reject a derived array whose track order disagrees with the dataset's authoritative labels.

    The dataset labels tracks by ``celltype_names``, so a derived array published in a different
    track order would be silently mislabeled. The record only guarantees
    ``shape[-1] == len(track_names)``, not the order, so it is checked here against every source of
    track metadata present (group, source array, and the selected array) -- not just the first
    found -- since those sources disagreeing is itself an inconsistency to reject.
    """
    source = group["target"] if "target" in group else None
    checks = (
        ("group celltype_names", _read_track_names(group)),
        ("source array celltype_names", _read_track_names(source) if isinstance(source, zarr.Array) else None),
        (f"array {array_name!r} celltype_names", _read_track_names(target)),
    )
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
    _validate_track_order(group, target, array_name, record)
    if expected_pipeline_fingerprint is not None and record.pipeline_fingerprint != expected_pipeline_fingerprint:
        msg = (
            f"target array {array_name!r} has pipeline fingerprint {record.pipeline_fingerprint}, "
            f"expected {expected_pipeline_fingerprint}"
        )
        logger.error(msg)
        raise ValueError(msg)
    return target


def stored_target_output_space(group: zarr.Group, array_name: str) -> str | None:
    """Return the recorded output space of a stored target array, or ``None`` when unrecorded.

    A published derived array carries an authoritative space in the materialization registry.
    The legacy source array ``"target"`` has no registry record, but a store written from
    published Borzoi TFRecords by :mod:`regrex.data.tfr_to_zarr` records the per-track
    soft-clip parameters it *already applied* on the array attrs. Those attrs are therefore
    authoritative evidence that the stored values are squashed, not raw coverage, and must be
    honoured -- otherwise a ``coverage -> squashed`` runtime pipeline would be accepted and
    would squash the targets a second time.

    A ``"target"`` array with no such attrs is genuinely unknown: it may hold raw coverage, or
    squashed values written before the parameters were persisted. That is reported as ``None``
    so callers surface the ambiguity instead of guessing a space.

    Args:
        group: Species group holding the target arrays and the materialization registry.
        array_name: Name of the selected target array.

    Returns:
        The recorded output space, or ``None`` when the store does not record one.
    """
    if array_name == "target":
        return _legacy_source_output_space(group, array_name)
    record = get_materialization_registry(group).get(array_name)
    return None if record is None else record.output_space


def _legacy_source_output_space(group: zarr.Group, array_name: str) -> str | None:
    """Infer the space of the registry-less source array from its recorded transform attrs.

    Partial attrs are treated as squashed evidence too: they can only have been written by the
    transform-recording build path, and inferring "raw coverage" from an incomplete record is
    exactly the guess that would double-process the targets.
    """
    target = group[array_name]
    attrs = target.attrs
    present = [key for key in SQUASHED_SCALE_ZARR_ATTRS if key in attrs]
    if not present:
        return None
    if len(present) != len(SQUASHED_SCALE_ZARR_ATTRS):
        logger.warning(
            "target array %r records only %s of the soft-clip attrs %s; treating its targets as "
            "%r because only the squashed-scale build path writes these attrs, but the store's "
            "transform metadata is incomplete and should be rebuilt.",
            array_name,
            present,
            list(SQUASHED_SCALE_ZARR_ATTRS),
            SQUASHED_SPACE,
        )
    return SQUASHED_SPACE


def validate_runtime_pipeline_space(
    pipeline: TargetPipeline,
    stored_output_space: str | None,
    *,
    context: str,
) -> None:
    """Check a runtime pipeline can consume the stored targets it will be applied to.

    Args:
        pipeline: Runtime pipeline that will transform the stored targets.
        stored_output_space: Space of the stored targets, or ``None`` when the store
            records none (see :func:`stored_target_output_space`).
        context: Human-readable identification of the store/species/array, used in messages.

    Raises:
        ValueError: If the stored space is already the pipeline's output space
            (applying it would double-process the targets), or if it is some other
            space the pipeline does not consume.
    """
    if stored_output_space is None:
        # An unknown legacy space is not guessed: the pipeline is applied as configured and the
        # ambiguity is surfaced, because silently assuming "raw" could double-process the targets.
        logger.warning(
            "%s records no target output space; applying the runtime pipeline %s -> %s without "
            "verifying the stored space. Publish a derived target array (or rebuild the store) to "
            "make this checkable.",
            context,
            pipeline.input_space,
            pipeline.output_space,
        )
        return
    if stored_output_space == pipeline.input_space:
        return
    if stored_output_space == pipeline.output_space:
        msg = (
            f"{context} already stores targets in {stored_output_space!r}, which is the runtime "
            f"pipeline's output space; applying it would process them twice"
        )
        logger.error(msg)
        raise ValueError(msg)
    msg = (
        f"{context} stores targets in {stored_output_space!r}, but the runtime pipeline consumes "
        f"{pipeline.input_space!r}"
    )
    logger.error(msg)
    raise ValueError(msg)


def persist_fitted_pipeline(root: zarr.Group, pipeline: TargetPipeline, species: str) -> bool:
    """Persist one species' pipeline stage records and fingerprint when it is data-fitted.

    Externally parameterized pipelines (every stage ``fit_scope == "external"``, e.g.
    Borzoi's soft-clip) are reconstructed from config, so persisting them would store
    state that adds no identity the config lacks. Such pipelines are skipped.

    Runtime pipelines are resolved per species, so records are namespaced under
    ``target_processing/<species>/``; persisting a second species no longer overwrites
    the first. The fingerprint is written *after* the stages and acts as the publish
    marker: an interrupted write leaves stages without a fingerprint, which
    :func:`load_fitted_pipeline_records` rejects rather than reading as complete.

    Args:
        root: Zarr group the ``target_processing/`` subgroup is written under.
        pipeline: Pipeline whose ordered records are persisted.
        species: Species the pipeline applies to; namespaces the persisted records.

    Returns:
        ``True`` if records were written; ``False`` if the pipeline is fully external.

    Raises:
        ValueError: If ``species`` is empty.
    """
    if not species:
        msg = "species must be a non-empty name to persist a fitted target pipeline"
        logger.error(msg)
        raise ValueError(msg)
    if all(record.fit_scope == "external" for record in pipeline.records):
        return False
    group = root.require_group(TARGET_PROCESSING_GROUP).require_group(species)
    # record.to_dict() is validated JSON, but its dict[str, object] type is opaque to the
    # zarr attrs setter's JSON annotation; the cast asserts what __post_init__ guarantees.
    group.attrs[TARGET_PROCESSING_STAGES_ATTR] = cast("list[JSON]", [record.to_dict() for record in pipeline.records])
    group.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = pipeline.fingerprint
    return True


def persisted_pipeline_species(root: zarr.Group) -> list[str]:
    """Species names that carry persisted fitted-pipeline records, in sorted order.

    Legacy stores written before per-species namespacing hold their records directly on
    the ``target_processing/`` group and name no species, so they yield an empty list.
    """
    if TARGET_PROCESSING_GROUP not in root:
        return []
    group = _target_processing_group(root)
    return sorted(str(name) for name, _ in group.groups())


def _target_processing_group(root: zarr.Group) -> zarr.Group:
    """Return the ``target_processing/`` subgroup, rejecting a non-group at that path."""
    group = root[TARGET_PROCESSING_GROUP]
    if not isinstance(group, zarr.Group):
        msg = f"{TARGET_PROCESSING_GROUP!r} is not a Zarr group"
        logger.error(msg)
        raise ValueError(msg)
    return group


def _species_group_names(root: zarr.Group) -> list[str]:
    """Top-level groups that look like species groups, in sorted order.

    Mirrors the dataset loader's criterion (a species group holds both ``seq`` and
    ``target``), so provenance groups such as ``target_processing/`` are not counted.
    """
    return sorted(str(name) for name, group in root.groups() if "seq" in group and "target" in group)


def _check_legacy_records_belong_to(root: zarr.Group, species: str) -> None:
    """Reject unnamespaced legacy records the store cannot unambiguously attribute.

    Fitted parameters are per species, so reading one species' records as another's would
    silently transform targets with the wrong state. The legacy layout names no species,
    so it is only trusted when the store holds exactly one species group and it is the
    requested one.

    Raises:
        ValueError: The store has no identifiable species group, more than one, or one
            that is not ``species``.
    """
    names = _species_group_names(root)
    if names == [species]:
        return
    found = f"species groups {names}" if names else "no identifiable species group"
    msg = (
        f"Store holds unnamespaced target-processing records but {found}, so they cannot be "
        f"attributed to species {species!r}; applying another species' fitted parameters would "
        f"silently transform targets with the wrong state. Re-persist the pipeline per species "
        f"under {TARGET_PROCESSING_GROUP}/<species>/."
    )
    logger.error(msg)
    raise ValueError(msg)


def load_fitted_pipeline_records(root: zarr.Group, species: str) -> tuple[list[TargetStageRecord], str] | None:
    """Load one species' persisted data-fitted stage records and pipeline fingerprint.

    The returned fingerprint is recomputed from the loaded records and checked against
    the separately stored one, so a torn or interrupted write that pairs stages with a
    stale fingerprint is rejected instead of being trusted.

    Args:
        root: Zarr group holding the ``target_processing/`` subgroup.
        species: Species whose records to read.

    Returns:
        ``(records, fingerprint)`` in application order, or ``None`` if no fitted
        pipeline was persisted for this species (the fully external / no-op case).

    Raises:
        ValueError: If the subgroup is present but its stored provenance is malformed,
            incompletely written, disagrees with the fingerprint of its own records, or is
            an unnamespaced legacy slot the store cannot attribute to ``species``.
    """
    if TARGET_PROCESSING_GROUP not in root:
        return None
    group = _target_processing_group(root)

    if species in group:
        source = group[species]
        if not isinstance(source, zarr.Group):
            msg = f"{TARGET_PROCESSING_GROUP}/{species!r} is not a Zarr group"
            logger.error(msg)
            raise ValueError(msg)
        context = f"{TARGET_PROCESSING_GROUP}/{species}"
    elif TARGET_PROCESSING_STAGES_ATTR in group.attrs:
        # Legacy layout: a single unnamespaced slot written before pipelines were resolved
        # per species. It names no species, so it may only be read when the store leaves no
        # doubt about whose fitted parameters those are.
        _check_legacy_records_belong_to(root, species)
        logger.warning(
            "Store holds unnamespaced target-processing records; reading them as species %r, "
            "the store's only species. Re-persist to namespace them per species.",
            species,
        )
        source = group
        context = TARGET_PROCESSING_GROUP
    else:
        return None

    stages = source.attrs.get(TARGET_PROCESSING_STAGES_ATTR)
    fingerprint = source.attrs.get(TARGET_PIPELINE_FINGERPRINT_ATTR)
    if not isinstance(stages, Sequence) or isinstance(stages, str | bytes):
        msg = f"{context}: {TARGET_PROCESSING_STAGES_ATTR} must be a sequence of stage records"
        logger.error(msg)
        raise ValueError(msg)
    if not isinstance(fingerprint, str) or not fingerprint:
        msg = (
            f"{context}: {TARGET_PIPELINE_FINGERPRINT_ATTR} must be a non-empty string; "
            "the fingerprint is written last, so this looks like an interrupted write"
        )
        logger.error(msg)
        raise ValueError(msg)

    records: list[TargetStageRecord] = []
    for stage in stages:
        if not isinstance(stage, Mapping):
            msg = "persisted target-processing stage must be a mapping"
            logger.error(msg)
            raise ValueError(msg)
        records.append(TargetStageRecord.from_dict(cast("Mapping[str, object]", stage)))

    recomputed = records_fingerprint(records)
    if recomputed != fingerprint:
        msg = (
            f"{context}: stored target pipeline fingerprint {fingerprint} does not match "
            f"{recomputed} recomputed from its own stage records; the persisted provenance is "
            "inconsistent (a torn or partially updated write)"
        )
        logger.error(msg)
        raise ValueError(msg)
    return records, fingerprint
