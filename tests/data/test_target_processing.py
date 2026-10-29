"""Tests for generic target-processing contracts."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from regrex.data.targets.target_processing import (
    TARGET_PROCESSING_SCHEMA_VERSION,
    ApplicationKind,
    InverseKind,
    TargetChunk,
    TargetPipeline,
    TargetStageData,
    TargetStageRecord,
)


@dataclass(frozen=True)
class AffineTransform:
    """Small fitted transform used to exercise pipeline behavior."""

    record: TargetStageRecord
    scale: float = 1.0
    offset: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.offset

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset) / self.scale


@dataclass(frozen=True)
class ShapeChangingTransform:
    record: TargetStageRecord

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., :1]

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass(frozen=True)
class BatchDependentTransform:
    """Shape-preserving but coupled across the (B, output_bins) axes it is fed."""

    record: TargetStageRecord

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=1, keepdim=True)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass(frozen=True)
class PerTrackScale:
    """Scales each track by track-indexed state; elementwise over (B, output_bins)."""

    record: TargetStageRecord
    factors: torch.Tensor  # (C,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factors

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.factors


@dataclass(frozen=True)
class DomainGuardedTransform:
    """Pointwise transform whose forward rejects negatives, like the Borzoi soft-clip's domain guard."""

    record: TargetStageRecord

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if bool((x < 0).any()):
            msg = "negative values are not valid in this target space"
            raise ValueError(msg)
        return x * 2.0

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x / 2.0


def make_record(
    *,
    name: str = "scale",
    input_space: str = "source",
    output_space: str = "scaled",
    tracks: tuple[str, ...] = ("a", "b"),
    inverse_kind: InverseKind = "exact",
    application: ApplicationKind = "pointwise",
    generator: str = "tests.data.test_target_processing:make_record",
    regrex_version: str = "0.0.0-test",
    parameters: dict[str, object] | None = None,
) -> TargetStageRecord:
    data: TargetStageData = {
        "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
        "name": name,
        "implementation_version": "1",
        "input_space": input_space,
        "output_space": output_space,
        "inverse_kind": inverse_kind,
        "application": application,
        "fit_scope": "all",
        "track_names": list(tracks),
        "generator": generator,
        "regrex_version": regrex_version,
        "parameters": {} if parameters is None else parameters,
    }
    return TargetStageRecord(data)


def test_stage_record_round_trip_and_freezes_parameters() -> None:
    parameters: dict[str, object] = {"weights": [1.0, 2.0], "config": {"z": 2, "a": 1}}
    record = make_record(parameters=parameters)

    parameters["weights"] = [99.0]
    restored = TargetStageRecord.from_dict(record.to_dict())

    assert restored == record
    assert restored.to_dict() == record.to_dict()
    assert record.to_dict()["parameters"] == {"config": {"a": 1, "z": 2}, "weights": [1.0, 2.0]}


def test_stage_record_rejects_missing_schema_field() -> None:
    serialized = make_record().to_dict()
    serialized.pop("name")

    with pytest.raises(KeyError, match="name"):
        TargetStageRecord.from_dict(serialized)


def test_stage_record_rejects_unknown_schema_field() -> None:
    serialized: dict[str, object] = dict(make_record().to_dict())
    serialized["unknown"] = True

    with pytest.raises(KeyError, match="unknown"):
        TargetStageRecord.from_dict(serialized)


def test_stage_record_to_dict_returns_detached_data() -> None:
    record = make_record(parameters={"weights": [1.0, 2.0]})
    serialized = record.to_dict()

    serialized["track_names"].append("new")
    serialized["parameters"]["weights"] = [99.0]

    assert record.track_names == ("a", "b")
    assert record.to_dict()["parameters"] == {"weights": [1.0, 2.0]}


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), object()])
def test_stage_record_rejects_non_json_state(bad_value: object) -> None:
    error = ValueError if isinstance(bad_value, float) else TypeError
    with pytest.raises(error):
        make_record(parameters={"bad": bad_value})


def test_pipeline_applies_order_and_inverse_in_reverse() -> None:
    scale = AffineTransform(make_record(), scale=2.0)
    shift = AffineTransform(
        make_record(name="shift", input_space="scaled", output_space="shifted"),
        offset=3.0,
    )
    pipeline = TargetPipeline([scale, shift])
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    transformed = pipeline.forward(x)
    restored = pipeline.inverse(transformed)

    torch.testing.assert_close(transformed, x * 2.0 + 3.0)
    torch.testing.assert_close(restored, x)
    assert pipeline.input_space == "source"
    assert pipeline.output_space == "shifted"


def test_pipeline_fingerprint_is_stable_and_order_sensitive() -> None:
    first = AffineTransform(make_record(output_space="source", parameters={"b": 2, "a": 1}), scale=2.0)
    equivalent = AffineTransform(make_record(output_space="source", parameters={"a": 1, "b": 2}), scale=2.0)
    second = AffineTransform(
        make_record(name="shift", input_space="source", output_space="source"),
        offset=1.0,
    )

    assert TargetPipeline([first]).fingerprint == TargetPipeline([equivalent]).fingerprint
    assert TargetPipeline([first, second]).fingerprint != TargetPipeline([second, first]).fingerprint


def test_provenance_is_recorded_but_excluded_from_fingerprint() -> None:
    base = AffineTransform(make_record())
    other_provenance = AffineTransform(make_record(generator="other.module:Fitter", regrex_version="9.9.9"))
    other_identity = AffineTransform(make_record(name="other"))

    # generator/regrex_version round-trip in to_dict but do not change identity.
    restored = TargetStageRecord.from_dict(base.record.to_dict())
    assert (restored.generator, restored.regrex_version) == (base.record.generator, base.record.regrex_version)
    assert base.record.identity() == other_provenance.record.identity()
    assert TargetPipeline([base]).fingerprint == TargetPipeline([other_provenance]).fingerprint
    assert "generator" not in base.record.identity()
    assert "regrex_version" not in base.record.identity()
    assert base.record.identity() != other_identity.record.identity()
    assert TargetPipeline([base]).fingerprint != TargetPipeline([other_identity]).fingerprint


def test_pipeline_rejects_incompatible_spaces() -> None:
    first = AffineTransform(make_record())
    wrong_input = AffineTransform(make_record(name="shift", input_space="other", output_space="shifted"))

    with pytest.raises(ValueError, match="stage order"):
        TargetPipeline([first, wrong_input])


def test_pipeline_rejects_track_reordering() -> None:
    first = AffineTransform(make_record())
    reordered = AffineTransform(
        make_record(name="shift", input_space="scaled", output_space="shifted", tracks=("b", "a"))
    )

    with pytest.raises(ValueError, match="track order"):
        TargetPipeline([first, reordered])


def test_pipeline_rejects_wrong_input_shape_and_stage_output_shape() -> None:
    pipeline = TargetPipeline([AffineTransform(make_record())])
    with pytest.raises(ValueError, match="expects"):
        pipeline.forward(torch.ones(2, 2))
    with pytest.raises(ValueError, match="input has C=1"):
        pipeline.forward(torch.ones(1, 2, 1))

    shape_changing = TargetPipeline([ShapeChangingTransform(make_record())])
    with pytest.raises(ValueError, match="changed shape"):
        shape_changing.forward(torch.ones(1, 2, 2))


def test_pipeline_rejects_unavailable_inverse() -> None:
    transform = AffineTransform(make_record(inverse_kind="unavailable"))

    with pytest.raises(NotImplementedError, match="has no inverse"):
        TargetPipeline([transform]).inverse(torch.ones(1, 2, 2))


def test_forward_chunk_preserves_invalid_bins() -> None:
    pipeline = TargetPipeline([AffineTransform(make_record(), scale=2.0, offset=1.0)])
    values = torch.tensor([[[1.0, 2.0], [99.0, 98.0], [3.0, 4.0]]])
    valid_mask = torch.tensor([[True, False, True]])

    transformed = pipeline.forward_chunk(TargetChunk(values, valid_mask))

    expected = torch.tensor([[[3.0, 5.0], [99.0, 98.0], [7.0, 9.0]]])
    torch.testing.assert_close(transformed.values, expected)
    assert transformed.valid_mask is valid_mask


def test_forward_chunk_rejects_non_pointwise_stage_when_masked() -> None:
    # The masked gather would flatten (B, output_bins) and silently corrupt a
    # batch/neighborhood-coupled stage, so it must be refused rather than applied.
    record = make_record(application="global")
    pipeline = TargetPipeline([BatchDependentTransform(record)])
    values = torch.arange(12.0).reshape(2, 3, 2)
    mask = torch.ones(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="materialize"):
        pipeline.forward_chunk(TargetChunk(values, mask))

    # Without a mask the full-tensor path preserves layout, so it is allowed.
    torch.testing.assert_close(pipeline.forward_chunk(TargetChunk(values)).values, pipeline.forward(values))


def test_stage_record_rejects_unknown_application() -> None:
    with pytest.raises(ValueError, match="application"):
        make_record(application="elementwise")


def test_validate_target_space_checks_tracks_and_output_space() -> None:
    pipeline = TargetPipeline([AffineTransform(make_record())])
    pipeline.validate_target_space(track_names=("a", "b"), output_space="scaled")
    with pytest.raises(ValueError, match="tracks"):
        pipeline.validate_target_space(track_names=("a",), output_space="scaled")
    with pytest.raises(ValueError, match="output space"):
        pipeline.validate_target_space(track_names=("a", "b"), output_space="coverage")


def test_target_chunk_validates_mask_shape_and_dtype() -> None:
    values = torch.ones(1, 2, 3)

    with pytest.raises(TypeError, match="must be boolean"):
        TargetChunk(values, torch.ones(1, 2))
    with pytest.raises(ValueError, match="must match"):
        TargetChunk(values, torch.ones(1, 3, dtype=torch.bool))
    # A device mismatch (here CPU values vs a meta-device mask) must fail loudly, not later
    # inside forward_chunk's indexing. "meta" keeps this runnable without a GPU.
    with pytest.raises(ValueError, match="device"):
        TargetChunk(values, torch.zeros(1, 2, dtype=torch.bool, device="meta"))


def test_forward_chunk_applies_per_track_state_under_mask() -> None:
    # per_track stages carry track-indexed state but stay elementwise over (B, output_bins), so
    # masking must scale each valid bin by its own track factor and leave invalid bins untouched.
    factors = torch.tensor([10.0, 100.0])
    pipeline = TargetPipeline([PerTrackScale(make_record(application="per_track"), factors)])
    values = torch.tensor([[[1.0, 2.0], [99.0, 98.0], [3.0, 4.0]]])
    mask = torch.tensor([[True, False, True]])

    out = pipeline.forward_chunk(TargetChunk(values, mask)).values

    expected = torch.tensor([[[10.0, 200.0], [99.0, 98.0], [30.0, 400.0]]])
    torch.testing.assert_close(out, expected)


def test_forward_chunk_handles_all_invalid_chunk() -> None:
    # An all-invalid chunk must return the source untouched, on-device, with no scalar mask check.
    pipeline = TargetPipeline([AffineTransform(make_record(), scale=2.0, offset=1.0)])
    values = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    mask = torch.zeros(1, 2, dtype=torch.bool)

    out = pipeline.forward_chunk(TargetChunk(values, mask))

    torch.testing.assert_close(out.values, values)
    assert out.valid_mask is mask


def test_forward_chunk_excludes_out_of_domain_invalid_bins() -> None:
    # Invalid bins can hold source fill outside a stage's domain (e.g. a negative); they must be
    # excluded from forward() so a masked chunk does not abort, and preserved in the output.
    pipeline = TargetPipeline([DomainGuardedTransform(make_record())])
    values = torch.tensor([[[1.0, 2.0], [-5.0, -9.0], [3.0, 4.0]]])
    mask = torch.tensor([[True, False, True]])

    out = pipeline.forward_chunk(TargetChunk(values, mask)).values

    expected = torch.tensor([[[2.0, 4.0], [-5.0, -9.0], [6.0, 8.0]]])
    torch.testing.assert_close(out, expected)


def test_stage_record_normalizes_track_names_to_tuple() -> None:
    # A mutable list of track names must be frozen to a tuple so it cannot alter the fingerprint.
    record = make_record()
    assert record.track_names == ("a", "b")
    assert isinstance(record.track_names, tuple)


def test_stage_record_rejects_non_mapping_parameters() -> None:
    with pytest.raises(TypeError, match="parameters must be a mapping"):
        make_record(parameters=[1, 2, 3])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("key", "bad_value", "match"),
    [
        ("schema_version", "1", "schema_version must be an int"),
        ("schema_version", True, "schema_version must be an int"),
        ("name", 5, "must be a string"),
        ("track_names", ["a", 2], "must contain only strings"),
    ],
)
def test_stage_record_from_dict_rejects_malformed_types(key: str, bad_value: object, match: str) -> None:
    serialized = dict(make_record().to_dict())
    serialized[key] = bad_value  # type: ignore[literal-required]
    with pytest.raises(TypeError, match=match):
        TargetStageRecord.from_dict(serialized)
