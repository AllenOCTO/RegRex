"""Selection of source and published derived target arrays, and their declared metadata.

Chunked materialization of pipelines into new Zarr arrays is a separate, deferred
concern; this module only publishes-record identity and resolves an array by name.

Each species group may also declare the scientific ``kind`` (and categorical
``class_order``) of its target arrays in one group attr, :data:`TARGET_METADATA_ATTR`.
Declarations use the :class:`TargetMetadata` schema shared with in-memory Data. An array
without an entry is undeclared; nothing is inferred from values, names or a source array.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NoReturn, TypedDict, cast, get_args, get_type_hints

import zarr
from zarr.core.common import JSON

from regrex.data.storage.dataset_store import open_store, species_group
from regrex.data.storage.store_arrays import (
    is_target_array_name,
    target_array,
    target_array_names,
)
from regrex.data.targets.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.utils.logger import setup_logger

__all__ = [
    "TARGET_MATERIALIZATIONS_ATTR",
    "TARGET_METADATA_ATTR",
    "TARGET_PIPELINE_FINGERPRINT_ATTR",
    "TargetMaterializationData",
    "TargetMaterializationRecord",
    "TargetMetadata",
    "describe_targets",
    "is_target_array_name",
    "get_materialization_registry",
    "publish_target_metadata",
    "read_target_metadata",
    "resolve_target_array",
    "target_array_names",
    "validate_target_metadata",
    "verify_materialization",
]

logger = setup_logger(__name__)

TARGET_PIPELINE_FINGERPRINT_ATTR = "target_processing_fingerprint"
TARGET_MATERIALIZATIONS_ATTR = "target_materializations"
#: Track order the dataset labels tracks with; a derived array must match it or be rejected.
CELLTYPE_NAMES_ATTR = "celltype_names"
#: Species-group attr mapping each target array name to its declared :class:`TargetMetadata`.
TARGET_METADATA_ATTR = "regrex_target_metadata"


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


class _RequiredTargetMetadata(TypedDict):
    kind: Literal["counts", "continuous", "binary", "categorical"]


class TargetMetadata(_RequiredTargetMetadata, total=False):
    """Required scientific kind and optional categorical class order for a target array."""

    class_order: Sequence[str]


_TARGET_METADATA_HINTS = get_type_hints(TargetMetadata)
TARGET_KINDS: tuple[str, ...] = get_args(_TARGET_METADATA_HINTS["kind"])
_TARGET_METADATA_KEYS = frozenset(_TARGET_METADATA_HINTS)


def validate_target_metadata(name: str, entry: object, *, label: str) -> Mapping[str, object]:
    """Validate declared metadata for one target array and return a frozen, owned copy.

    Shared by in-memory and stored Data so both follow one schema. ``class_order`` becomes a
    tuple; the result holds ``kind`` and, for categorical targets only, ``class_order``.

    Raises:
        TypeError: ``entry`` is not a mapping or ``class_order`` is not a sequence of names.
        ValueError: Unknown keys, an unknown kind, or a missing, misplaced, empty or repeated
            class order.
    """
    if not isinstance(entry, Mapping):
        _fail(TypeError, f"{label}: target_metadata[{name!r}] must be a mapping such as {{'kind': 'continuous'}}.")
    unknown = sorted(str(key) for key in entry if key not in _TARGET_METADATA_KEYS)
    if unknown:
        _fail(ValueError, f"{label}: target_metadata[{name!r}] has unknown key(s) {unknown}; use kind and class_order.")
    kind = entry.get("kind")
    if kind not in TARGET_KINDS:
        _fail(
            ValueError,
            f"{label}: target_metadata[{name!r}] needs kind in {list(TARGET_KINDS)}; got {kind!r}. "
            "Kind is declared, never inferred from values.",
        )
    if kind != "categorical":
        if "class_order" in entry:
            _fail(ValueError, f"{label}: class_order applies only to categorical targets; {name!r} is {kind!r}.")
        return MappingProxyType({"kind": kind})
    order = entry.get("class_order")
    if order is None:
        _fail(
            ValueError,
            f"{label}: categorical target {name!r} requires class_order, the declared class names in order.",
        )
    if isinstance(order, str | bytes) or not isinstance(order, Sequence):
        _fail(TypeError, f"{label}: class_order for {name!r} must be a sequence of class names; got {order!r}.")
    classes = tuple(order)
    if not classes or not all(isinstance(value, str) and value.strip() for value in classes):
        _fail(ValueError, f"{label}: class_order for {name!r} must list non-empty class-name strings; got {order!r}.")
    if len(set(classes)) != len(classes):
        _fail(ValueError, f"{label}: class_order for {name!r} repeats a class name: {list(classes)}.")
    return MappingProxyType({"kind": kind, "class_order": classes})


def read_target_metadata(group: zarr.Group, *, label: str) -> Mapping[str, Mapping[str, object]]:
    """Read and validate a species group's declared target metadata, without reading values.

    An absent attr declares nothing, so every target array is undeclared. A present attr, including
    JSON ``null``, must be a valid mapping.

    Args:
        group: The species group.
        label: Store and species context for error messages.

    Returns:
        A frozen mapping from declared array name to its validated metadata.

    Raises:
        TypeError: The attr or an entry has the wrong type.
        ValueError: An entry is invalid or names a target array the group does not hold.
    """
    if TARGET_METADATA_ATTR not in group.attrs:
        return MappingProxyType({})
    raw = group.attrs[TARGET_METADATA_ATTR]
    where = f"{label} {TARGET_METADATA_ATTR}"
    if not isinstance(raw, Mapping):
        _fail(TypeError, f"{where} must map target array names to metadata; got {type(raw).__name__}.")
    arrays = target_array_names(group)
    stale = sorted(str(name) for name in raw if name not in arrays)
    if stale:
        _fail(
            ValueError,
            f"{where} declares {stale}, which are not target arrays of this group (arrays: {list(arrays)}); "
            "remove the stale entries.",
        )
    return MappingProxyType({name: validate_target_metadata(name, raw[name], label=where) for name in sorted(raw)})


def _serialized(entry: Mapping[str, object]) -> dict[str, JSON]:
    """JSON attr form of validated metadata: ``kind`` and, when present, ``class_order`` as a list."""
    serialized: dict[str, JSON] = {"kind": cast(str, entry["kind"])}
    if "class_order" in entry:
        serialized["class_order"] = list(cast("tuple[str, ...]", entry["class_order"]))
    return serialized


def publish_target_metadata(
    store_path: str | Path,
    species: str,
    entries: Mapping[str, TargetMetadata],
    *,
    replace: bool = False,
) -> Mapping[str, Mapping[str, object]]:
    """Declare the kind (and categorical class order) of target arrays in one species group.

    Validates every entry, merges it into the existing declarations and writes the group attr
    once, a single metadata-object replacement. Declarations are never inherited: a derived
    ``target__*`` array needs its own entry. Run as the only writer while no process reads the
    store.

    Args:
        store_path: Dataset store.
        species: Species group.
        entries: Metadata keyed by existing target array name.
        replace: Allow changing an entry that is already declared differently.

    Returns:
        The complete declarations now stored for ``species``.

    Raises:
        UnsupportedDatasetError: The store does not use the supported schema or layout.
        KeyError: ``species`` is not a group of the store.
        TypeError: ``entries`` or an entry has the wrong type.
        ValueError: An entry is invalid, names a missing target array, would change an existing
            declaration without ``replace=True``, or the existing declarations are invalid.
    """
    root = open_store(store_path, mode="a")
    group = species_group(root, species)
    label = f"{store_path} [{species}]"
    if not isinstance(entries, Mapping) or not entries:
        _fail(TypeError, f"{label}: entries must be a non-empty mapping of target array name to metadata.")
    existing = read_target_metadata(group, label=label)
    arrays = target_array_names(group)
    unknown = sorted(str(name) for name in entries if name not in arrays)
    if unknown:
        _fail(ValueError, f"{label}: {unknown} are not target arrays of this group; arrays: {list(arrays)}.")
    declared = {name: validate_target_metadata(name, entries[name], label=label) for name in sorted(entries)}
    changed = sorted(name for name, entry in declared.items() if name in existing and existing[name] != entry)
    if changed and not replace:
        _fail(
            ValueError,
            f"{label}: {changed} already declare different metadata; pass replace=True to change them. "
            "The store is unchanged.",
        )
    merged = {**existing, **declared}
    if merged == existing:
        return MappingProxyType(dict(sorted(merged.items())))
    from regrex.data.storage.validation import invalidate_validation

    invalidate_validation(root)
    group.attrs[TARGET_METADATA_ATTR] = {name: _serialized(entry) for name, entry in sorted(merged.items())}
    logger.info("Declared target metadata for %s in %s: %s", species, store_path, sorted(declared))
    return MappingProxyType(dict(sorted(merged.items())))


def class_order_mismatch(class_order: Sequence[str], track_ids: Sequence[str]) -> str | None:
    """Say why ``class_order`` is not the track axis ``track_ids``; ``None`` when they are equal, in order.

    A categorical target holds one-hot rows over its track axis, so its declared class order
    must name the tracks in order. Nothing is reordered or inferred from labels or dimensions.
    """
    if list(class_order) == list(track_ids):
        return None
    return f"class_order {list(class_order)} differs from the selected track IDs {list(track_ids)}"


def check_class_axis(group: zarr.Group, array_name: str, track_ids: Sequence[str], *, label: str) -> tuple[str, ...]:
    """Check that a loaded categorical target's track axis is its declared class order; return the order.

    Reads declared metadata and the array's shape, never values. ``array_name`` must be declared
    ``categorical``; its ``class_order`` must equal ``track_ids`` (the order the loader emits
    tracks: the tracks annotation's ``track_id``) and the array's track axis must have that width.
    One-hot row values are checked separately as they load. Only the declared order is checked:
    no stored record shows whether the classes themselves were relabelled consistently.

    Raises:
        ValueError: The array is not declared categorical, or its class order or track width
            differs from ``track_ids``.
        KeyError: ``array_name`` is not a stored target array.
    """
    entry = read_target_metadata(group, label=label).get(array_name)
    kind = None if entry is None else entry["kind"]
    if entry is None or kind != "categorical":
        _fail(
            ValueError,
            f"{label}: target array {array_name!r} is declared {kind!r}, not categorical with a class_order; "
            "declare it with publish_target_metadata before training a classifier on it.",
        )
    order = cast("tuple[str, ...]", entry["class_order"])
    problem = class_order_mismatch(order, track_ids)
    if problem is not None:
        _fail(ValueError, f"{label}: {array_name!r} {problem}. Each one-hot column must be the class of that track.")
    width = int(target_array(group, array_name, label=label).shape[-1])
    if width != len(order):
        _fail(ValueError, f"{label}: {array_name!r} has {width} tracks but class_order names {len(order)} classes.")
    return order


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


def describe_targets(
    group: zarr.Group,
    *,
    species: str,
    store_path: str,
    target_arrays: Sequence[str],
    declared: Mapping[str, Mapping[str, object]],
    num_tracks: int,
    require_declared: bool,
) -> dict[str, dict[str, object]]:
    """Describe each of ``target_arrays`` from metadata only, never reading values.

    Each entry holds the declared ``kind`` (``None`` when undeclared), the array's own
    ``output_bins``, the caller's selected ``num_tracks`` (C), any further declared keys such as
    ``class_order`` and, for a derived array with a materialization record, ``processing``
    (``source_array``, ``input_space``, ``output_space``, ``pipeline_fingerprint``).

    Args:
        group: The species group.
        species: Species name, for messages.
        store_path: Store location, for messages.
        target_arrays: Stored target array names to describe.
        declared: Validated declared metadata per array (:func:`read_target_metadata`).
        num_tracks: Selected track count to report; the track axis is not read.
        require_declared: Fail instead of reporting ``kind: None`` for undeclared arrays.

    Raises:
        ValueError: ``require_declared`` and an array has no declared kind; the message names
            the arrays and the :func:`publish_target_metadata` call that declares them.
        KeyError: A name in ``target_arrays`` is not a stored target array.
    """
    label = f"[{species}]"
    undeclared = [name for name in target_arrays if name not in declared]
    if require_declared and undeclared:
        example = {name: {"kind": "<counts|continuous|binary|categorical>"} for name in undeclared}
        _fail(
            ValueError,
            f"{label} target kind is undeclared for {undeclared} in {store_path}; declare it with "
            f"regrex.data.storage.target_storage.publish_target_metadata(store, {species!r}, {example}) "
            "as the only writer while nothing reads the store. Kind is never inferred.",
        )
    registry = get_materialization_registry(group)
    entries: dict[str, dict[str, object]] = {}
    for name in target_arrays:
        metadata = declared.get(name, {})
        entry: dict[str, object] = {
            "kind": metadata.get("kind"),
            "output_bins": int(target_array(group, name, label=label).shape[1]),
            "num_tracks": num_tracks,
        }
        record = registry.get(name) if name != "target" else None
        if record is not None:
            # Checks the record against the array's fingerprint, shape, dtype and track attrs.
            resolve_target_array(group, name)
            entry["processing"] = {
                "source_array": record.source_array,
                "input_space": record.input_space,
                "output_space": record.output_space,
                "pipeline_fingerprint": record.pipeline_fingerprint,
            }
        entry.update({key: value for key, value in metadata.items() if key != "kind"})
        entries[name] = entry
    return entries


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
