"""Tests for target-array selection and materialization records."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from regrex.data.storage.dataset_store import UnsupportedDatasetError
from regrex.data.storage.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_METADATA_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationData,
    TargetMaterializationRecord,
    describe_targets,
    get_materialization_registry,
    publish_target_metadata,
    read_target_metadata,
    resolve_target_array,
    verify_materialization,
)
from regrex.data.targets.target_processing import TARGET_PROCESSING_SCHEMA_VERSION
from tests.data.store_helpers import make_store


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


def _metadata_store(tmp_path) -> str:
    store = make_store(tmp_path / "metadata.zarr", species="human")
    zarr.open_group(store, mode="a")["human"].create_array("target__class", data=np.zeros((4, 2, 2), dtype=np.int8))
    return store


def _stored_attr(store: str) -> object:
    return zarr.open_group(store, mode="r")["human"].attrs.get(TARGET_METADATA_ATTR)


def test_absent_target_metadata_declares_nothing(tmp_path) -> None:
    group = zarr.open_group(_metadata_store(tmp_path), mode="r")["human"]

    assert dict(read_target_metadata(group, label="test")) == {}


def test_publish_merges_validated_declarations_in_one_attr_write(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _metadata_store(tmp_path)
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    writes: list[object] = []
    original = zarr.Group.update_attributes

    def spy(self: zarr.Group, new_attributes: dict[str, object]) -> zarr.Group:
        writes.append(dict(new_attributes))
        return original(self, new_attributes)

    monkeypatch.setattr(zarr.Group, "update_attributes", spy)
    declared = publish_target_metadata(
        store, "human", {"target__class": {"kind": "categorical", "class_order": ["low", "high"]}}
    )

    assert len(writes) == 1
    assert _stored_attr(store) == {
        "target": {"kind": "continuous"},
        "target__class": {"kind": "categorical", "class_order": ["low", "high"]},
    }
    group = zarr.open_group(store, mode="r")["human"]
    assert read_target_metadata(group, label="test") == declared
    assert declared["target__class"] == {"kind": "categorical", "class_order": ("low", "high")}


def test_redeclaring_a_different_kind_needs_replace_and_leaves_store_unchanged(tmp_path) -> None:
    store = _metadata_store(tmp_path)
    publish_target_metadata(store, "human", {"target": {"kind": "counts"}})
    before = _stored_attr(store)

    with pytest.raises(ValueError, match=r"\['target'\] already declare different metadata; pass replace=True"):
        publish_target_metadata(store, "human", {"target": {"kind": "continuous"}, "target__class": {"kind": "binary"}})
    assert _stored_attr(store) == before

    publish_target_metadata(store, "human", {"target": {"kind": "counts"}})  # same declaration: no change
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}}, replace=True)
    assert _stored_attr(store) == {"target": {"kind": "continuous"}}


@pytest.mark.parametrize(
    ("entries", "error", "match"),
    [
        ({"target__missing": {"kind": "counts"}}, ValueError, r"\['target__missing'\] are not target arrays"),
        ({"seq": {"kind": "counts"}}, ValueError, "not target arrays"),
        ({"target": {"kind": "categorical"}}, ValueError, "requires class_order"),
        ({"target": {"kind": "counts", "units": "reads"}}, ValueError, "unknown key"),
        ({}, TypeError, "non-empty mapping"),
    ],
)
def test_publish_rejects_invalid_entries_without_writing(tmp_path, entries: dict, error: type, match: str) -> None:
    store = _metadata_store(tmp_path)

    with pytest.raises(error, match=match):
        publish_target_metadata(store, "human", entries)
    assert _stored_attr(store) is None


def test_publish_checks_the_store_schema_and_species(tmp_path) -> None:
    store = _metadata_store(tmp_path)
    with pytest.raises(KeyError, match="no species group 'mouse'"):
        publish_target_metadata(store, "mouse", {"target": {"kind": "counts"}})
    del zarr.open_group(store, mode="a").attrs["regrex_dataset_schema_version"]
    with pytest.raises(UnsupportedDatasetError):
        publish_target_metadata(store, "human", {"target": {"kind": "counts"}})


@pytest.mark.parametrize(
    ("attr", "error", "match"),
    [
        ({"target__x": {"kind": "counts"}}, ValueError, r"declares \['target__x'\].*remove the stale entries"),
        ({"target": {"kind": "categorical"}}, ValueError, "requires class_order"),
        ({"target": {"kind": "counts", "unit": "reads"}}, ValueError, "unknown key"),
        ({"target": {"kind": "log"}}, ValueError, "needs kind in"),
        (["target"], TypeError, "must map target array names"),
        (None, TypeError, "must map target array names.*got NoneType"),
    ],
)
def test_read_rejects_invalid_or_stale_declarations(tmp_path, attr: object, error: type, match: str) -> None:
    group = zarr.open_group(_metadata_store(tmp_path), mode="a")["human"]
    group.attrs[TARGET_METADATA_ATTR] = attr

    with pytest.raises(error, match=match):
        read_target_metadata(group, label="test")


def test_publish_refuses_a_present_null_attr_and_preserves_it(tmp_path) -> None:
    store = _metadata_store(tmp_path)
    zarr.open_group(store, mode="a")["human"].attrs[TARGET_METADATA_ATTR] = None

    with pytest.raises(TypeError, match="got NoneType"):
        publish_target_metadata(store, "human", {"target": {"kind": "counts"}})
    attrs = zarr.open_group(store, mode="r")["human"].attrs
    assert TARGET_METADATA_ATTR in attrs and attrs[TARGET_METADATA_ATTR] is None


def test_describe_targets_reports_declared_metadata_and_recorded_processing(tmp_path) -> None:
    group = _group(tmp_path)
    derived = group.create_array("target__affine", data=np.zeros((3, 4, 2), dtype=np.float32))
    record = _record().to_dict()
    record.update({"array_name": "target__affine", "shape": [3, 4, 2]})
    derived.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = record["pipeline_fingerprint"]
    group.attrs[TARGET_MATERIALIZATIONS_ATTR] = {"target__affine": record}
    declared = {"target": {"kind": "categorical", "class_order": ("a", "b")}}
    describe = {
        "species": "human",
        "store_path": "targets.zarr",
        "target_arrays": ("target", "target__affine"),
        "declared": declared,
    }

    entries = describe_targets(group, num_tracks=1, require_declared=False, **describe)  # type: ignore[arg-type]

    assert entries == {
        "target": {"kind": "categorical", "output_bins": 2, "num_tracks": 1, "class_order": ("a", "b")},
        "target__affine": {
            "kind": None,
            "output_bins": 4,
            "num_tracks": 1,
            "processing": {
                "source_array": "target",
                "input_space": "source",
                "output_space": "affine",
                "pipeline_fingerprint": "fp123",
            },
        },
    }
    with pytest.raises(ValueError, match=r"\[human\] target kind is undeclared for \['target__affine'\] in targets"):
        describe_targets(group, num_tracks=1, require_declared=True, **describe)  # type: ignore[arg-type]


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
