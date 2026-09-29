"""Tests for target-array selection and materialization records."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from regrex.data.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationData,
    TargetMaterializationRecord,
    get_materialization_registry,
    resolve_target_array,
    verify_materialization,
)


def _record(fingerprint: str = "fp123") -> TargetMaterializationRecord:
    data: TargetMaterializationData = {
        "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
        "array_name": "target_affine",
        "source_array": "target",
        "source_sha256": "abc",
        "input_space": "source",
        "output_space": "affine",
        "pipeline_fingerprint": fingerprint,
        "materialization_fingerprint": "mat123",
        "track_names": ["track_a", "track_b"],
        "shape": [3, 2, 2],
        "dtype": "float32",
    }
    return TargetMaterializationRecord(data)


def _group(tmp_path) -> zarr.Group:
    group = zarr.open_group(str(tmp_path / "targets.zarr"), mode="w")
    group.create_array("target", data=np.arange(12, dtype=np.float32).reshape(3, 2, 2), chunks=(2, 2, 2))
    return group


def test_source_target_resolves_and_rejects_unexpected_pipeline(tmp_path) -> None:
    group = _group(tmp_path)
    assert resolve_target_array(group).path == "target"
    with pytest.raises(ValueError, match="no pipeline"):
        resolve_target_array(group, "target", expected_pipeline_fingerprint="fp123")


def test_unpublished_derived_array_is_not_loadable(tmp_path) -> None:
    group = _group(tmp_path)
    group.create_array("target_unpublished", data=np.zeros((3, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="not a published materialization"):
        resolve_target_array(group, "target_unpublished")


def test_registered_array_resolves_and_enforces_fingerprints(tmp_path) -> None:
    group = _group(tmp_path)
    record = _record()
    derived = group.create_array("target_affine", data=np.zeros((3, 2, 2), dtype=np.float32))
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record.pipeline_fingerprint
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target_affine": record.to_dict()}

    assert get_materialization_registry(group) == {"target_affine": record}
    resolved = resolve_target_array(group, "target_affine", expected_pipeline_fingerprint="fp123")
    assert resolved.path == "target_affine"
    with pytest.raises(ValueError, match="expected"):
        resolve_target_array(group, "target_affine", expected_pipeline_fingerprint="other")

    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = "stale"
    with pytest.raises(ValueError, match="disagrees"):
        resolve_target_array(group, "target_affine")


def test_record_round_trip_and_shape_validation() -> None:
    record = _record()
    restored = TargetMaterializationRecord.from_dict(record.to_dict())

    assert restored == record
    assert restored.to_dict() == record.to_dict()
    with pytest.raises(ValueError, match="C="):
        TargetMaterializationRecord.from_dict({**record.to_dict(), "shape": [3, 2, 5]})


def test_record_rejects_missing_schema_field() -> None:
    serialized = _record().to_dict()
    serialized.pop("array_name")

    with pytest.raises(KeyError, match="array_name"):
        TargetMaterializationRecord.from_dict(serialized)


def test_record_rejects_unexpected_schema_field() -> None:
    serialized: dict[str, object] = dict(_record().to_dict())
    serialized["unexpected"] = True

    with pytest.raises(KeyError, match="unexpected"):
        TargetMaterializationRecord.from_dict(serialized)


def test_record_does_not_retain_mutable_constructor_data() -> None:
    data: TargetMaterializationData = {
        "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
        "array_name": "target_affine",
        "source_array": "target",
        "source_sha256": "abc",
        "input_space": "source",
        "output_space": "affine",
        "pipeline_fingerprint": "fp123",
        "materialization_fingerprint": "mat123",
        "track_names": ["track_a", "track_b"],
        "shape": [3, 2, 2],
        "dtype": "float32",
    }
    record = TargetMaterializationRecord(data)

    data["track_names"].append("track_c")
    data["shape"][-1] = 3

    assert record.track_names == ("track_a", "track_b")
    assert record.shape == (3, 2, 2)


def test_record_to_dict_returns_detached_lists() -> None:
    record = _record()
    serialized = record.to_dict()

    serialized["track_names"].append("track_c")
    serialized["shape"][-1] = 3

    assert record.track_names == ("track_a", "track_b")
    assert record.shape == (3, 2, 2)


def test_record_rejects_empty_track_name() -> None:
    serialized = _record().to_dict()
    serialized["track_names"] = ["track_a", ""]

    with pytest.raises(ValueError, match="track_names"):
        TargetMaterializationRecord.from_dict(serialized)


def test_record_exposes_immutable_runtime_sequences() -> None:
    record = _record()

    assert record.track_names == ("track_a", "track_b")
    assert isinstance(record.track_names, tuple)
    assert record.shape == (3, 2, 2)
    assert isinstance(record.shape, tuple)


@pytest.mark.parametrize(
    ("key", "bad_value", "match"),
    [
        ("schema_version", "1", "schema_version must be an int"),
        ("array_name", 5, "must be a string"),
        ("track_names", ["track_a", 2], "must contain only strings"),
        ("shape", [3, 2, "2"], "shape must contain only ints"),
        ("shape", [3, 2, True], "shape must contain only ints"),
    ],
)
def test_record_from_dict_rejects_malformed_types(key: str, bad_value: object, match: str) -> None:
    serialized = dict(_record().to_dict())
    serialized[key] = bad_value  # type: ignore[literal-required]
    with pytest.raises(TypeError, match=match):
        TargetMaterializationRecord.from_dict(serialized)


def test_malformed_registry_raises(tmp_path) -> None:
    group = _group(tmp_path)
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = "malformed"
    with pytest.raises(ValueError, match="must be a mapping"):
        get_materialization_registry(group)


def test_resolve_rejects_shape_or_dtype_mismatch(tmp_path) -> None:
    # A registered array whose dimensions drift from the published record must not pass
    # selection and hand incompatible targets downstream, even when the fingerprint agrees.
    group = _group(tmp_path)
    record = _record()
    derived = group.create_array("target_affine", data=np.zeros((3, 2, 2), dtype=np.float64))
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record.pipeline_fingerprint
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target_affine": record.to_dict()}

    with pytest.raises(ValueError, match="dtype"):
        resolve_target_array(group, "target_affine")


def _publish_derived(group, record) -> zarr.Array:
    derived = group.create_array("target_affine", data=np.zeros((3, 2, 2), dtype=np.float32))
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record.pipeline_fingerprint
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target_affine": record.to_dict()}
    return derived


def test_resolve_rejects_track_order_mismatch(tmp_path) -> None:
    # The dataset labels tracks by the group's celltype_names; a derived array whose recorded track
    # order differs would be silently mislabeled, so selection must reject it (shape/dtype agree).
    group = _group(tmp_path)
    record = _record()  # track_names = ("track_a", "track_b")
    _publish_derived(group, record)

    group.attrs["celltype_names"] = ["track_b", "track_a"]
    with pytest.raises(ValueError, match="track order"):
        resolve_target_array(group, "target_affine")

    group.attrs["celltype_names"] = ["track_a", "track_b"]
    assert resolve_target_array(group, "target_affine").path == "target_affine"


def test_resolve_rejects_array_self_track_order_mismatch(tmp_path) -> None:
    # A derived array whose own celltype_names disagree with its record is equally unsafe.
    group = _group(tmp_path)
    record = _record()
    derived = _publish_derived(group, record)
    derived.attrs["celltype_names"] = ["track_b", "track_a"]

    with pytest.raises(ValueError, match="track order"):
        resolve_target_array(group, "target_affine")


def test_resolve_rejects_source_array_track_order_mismatch(tmp_path) -> None:
    # Every present metadata source is validated, not just the first: the source array disagreeing
    # is rejected even when the group's celltype_names match the record.
    group = _group(tmp_path)
    record = _record()
    _publish_derived(group, record)
    group.attrs["celltype_names"] = ["track_a", "track_b"]
    group["target"].attrs["celltype_names"] = ["track_b", "track_a"]

    with pytest.raises(ValueError, match="track order"):
        resolve_target_array(group, "target_affine")


def test_resolve_rejects_dataset_track_names_mismatch(tmp_path) -> None:
    # The dataset's authoritative track order (the tracks annotation's track_id, passed in as
    # track_names) is checked against the derived array's recorded order, independent of any
    # legacy celltype_names attrs.
    group = _group(tmp_path)
    record = _record()  # track_names = ("track_a", "track_b")
    _publish_derived(group, record)

    with pytest.raises(ValueError, match="track order"):
        resolve_target_array(group, "target_affine", track_names=["track_b", "track_a"])

    assert resolve_target_array(group, "target_affine", track_names=["track_a", "track_b"]).path == "target_affine"


def test_verify_materialization_checks_a_record_only_when_one_exists(tmp_path) -> None:
    group = _group(tmp_path)
    group.create_array("target__plain", data=np.zeros((3, 2, 2), dtype=np.float32))
    verify_materialization(group, "target", track_names=["track_a", "track_b"])
    # A named target without a record has no pipeline to check; it reads as supplied.
    verify_materialization(group, "target__plain", track_names=["track_b", "track_a"])

    record = _record().to_dict()
    record["array_name"] = "target__affine"
    derived = group.create_array("target__affine", data=np.zeros((3, 2, 2), dtype=np.float32))
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record["pipeline_fingerprint"]
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target__affine": record}
    verify_materialization(group, "target__affine", track_names=["track_a", "track_b"])
    with pytest.raises(ValueError, match="track order"):
        verify_materialization(group, "target__affine", track_names=["track_b", "track_a"])
