"""Tests for target-array selection and materialization records."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.target_processing import TARGET_PROCESSING_SCHEMA_VERSION, TargetPipeline
from regrex.data.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationData,
    TargetMaterializationRecord,
    get_materialization_registry,
    resolve_target_array,
    stored_target_output_space,
    validate_runtime_pipeline_space,
)
from regrex.data.target_transforms import (
    SQUASHED_SCALE_ZARR_ATTRS,
    SQUASHED_SPACE,
    BorzoiSquashedScale,
    SoftClipParams,
)


def _soft_clip_params(track_names: tuple[str, ...] = ("track_a", "track_b")) -> SoftClipParams:
    return SoftClipParams.from_targets_df(
        pd.DataFrame(
            [
                {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128, "identifier": track}
                for track in track_names
            ]
        )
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


class TestStoredTargetOutputSpace:
    """The source array carries no registry record, so its transform attrs are the only evidence."""

    def test_bare_source_array_space_is_unknown(self, tmp_path) -> None:
        """A legacy 'target' with no transform attrs must not be guessed as coverage."""
        assert stored_target_output_space(_group(tmp_path), "target") is None

    def test_recorded_soft_clip_attrs_mean_squashed(self, tmp_path) -> None:
        """tfr_to_zarr records the params it already applied, so the values are squashed."""
        group = _group(tmp_path)
        for key in SQUASHED_SCALE_ZARR_ATTRS:
            group["target"].attrs[key] = ["mean", "mean"] if key.endswith("sum_stat") else [1.0, 1.0]

        assert stored_target_output_space(group, "target") == SQUASHED_SPACE

    def test_incomplete_soft_clip_attrs_still_mean_squashed(self, tmp_path, caplog) -> None:
        """Only the squashing build path writes these attrs; a partial record is not 'coverage'."""
        group = _group(tmp_path)
        group["target"].attrs[SQUASHED_SCALE_ZARR_ATTRS[1]] = [1.0, 1.0]

        with caplog.at_level("WARNING"):
            space = stored_target_output_space(group, "target")

        assert space == SQUASHED_SPACE
        assert "transform metadata is incomplete" in caplog.text

    def test_published_array_uses_its_registry_record(self, tmp_path) -> None:
        group = _group(tmp_path)
        record = _record()
        _publish_derived(group, record)

        assert stored_target_output_space(group, "target_affine") == record.output_space


class TestValidateRuntimePipelineSpace:
    def test_squashed_store_rejects_a_coverage_to_squashed_pipeline(self) -> None:
        """The blocking case: re-squashing already-squashed TFRecord-derived targets."""
        pipeline = TargetPipeline([BorzoiSquashedScale(_soft_clip_params())])

        with pytest.raises(ValueError, match="would process them twice"):
            validate_runtime_pipeline_space(pipeline, SQUASHED_SPACE, context="ctx")

    def test_coverage_store_accepts_a_coverage_to_squashed_pipeline(self) -> None:
        pipeline = TargetPipeline([BorzoiSquashedScale(_soft_clip_params())])
        validate_runtime_pipeline_space(pipeline, "coverage", context="ctx")

    def test_unknown_space_warns_and_proceeds(self, caplog) -> None:
        pipeline = TargetPipeline([BorzoiSquashedScale(_soft_clip_params())])

        with caplog.at_level("WARNING"):
            validate_runtime_pipeline_space(pipeline, None, context="ctx")

        assert "records no target output space" in caplog.text
