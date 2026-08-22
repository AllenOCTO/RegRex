"""Tests for target-array selection and materialization records."""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from regrex.data.target_storage import (
    TARGET_MATERIALIZATIONS_ATTR,
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TargetMaterializationRecord,
    get_materialization_registry,
    resolve_target_array,
)


def _record(fingerprint: str = "fp123") -> TargetMaterializationRecord:
    return TargetMaterializationRecord(
        array_name="target_affine",
        source_array="target",
        source_sha256="abc",
        input_space="source",
        output_space="affine",
        pipeline_fingerprint=fingerprint,
        materialization_fingerprint="mat123",
        track_names=("track_a", "track_b"),
        shape=(3, 2, 2),
        dtype="float32",
    )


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
    assert TargetMaterializationRecord.from_dict(record.to_dict()) == record
    with pytest.raises(ValueError, match="C="):
        TargetMaterializationRecord.from_dict({**record.to_dict(), "shape": [3, 2, 5]})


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
