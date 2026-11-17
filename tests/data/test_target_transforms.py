"""Tests for Borzoi's per-track soft-clip ("squashed scale") target transform."""

import numpy as np
import pandas as pd
import pytest
import torch
from borzoi_pytorch.pytorch_borzoi_utils import undo_squashed_scale

from regrex.data.targets.target_processing import TargetStageRecord
from regrex.data.targets.target_transforms import (
    COMPUTE_DTYPE,
    SMOOTHED_RECIPE,
    BorzoiSquashedScale,
    SoftClipParams,
    TargetTransform,
    build_target_transform,
)
from regrex.interpretation.target_utils import load_target_metadata

# The distinct (sum_stat, clip_soft, scale, clip) groups in the published human targets.txt.
# borzoi-pytorch's undo_squashed_scale defaults (384, 0.01, 3/4) match only the fifth row, so
# a single hard-coded parameter set would mis-scale the other ~7500 tracks.
PARAM_GROUPS = [
    ("mean", 32.0, 2.0, 128.0),
    ("sum", 64.0, 1.0, 256.0),
    ("sum", 96.0, 0.01, 384.0),
    ("sum", 384.0, 1.0, 768.0),
    ("sum_sqrt", 384.0, 0.01, 768.0),
    ("sum_sqrt", 384.0, 0.3, 768.0),
]


def make_params(groups=PARAM_GROUPS) -> SoftClipParams:
    """Build params with one track per (sum_stat, clip_soft, scale, clip) group."""
    return SoftClipParams.from_targets_df(
        pd.DataFrame(
            {
                "identifier": [f"track{i}" for i in range(len(groups))],
                "sum_stat": [g[0] for g in groups],
                "clip_soft": [g[1] for g in groups],
                "scale": [g[2] for g in groups],
                "clip": [g[3] for g in groups],
            }
        )
    )


def coverage_below_hard_clip(params: SoftClipParams, n_bins: int = 16) -> torch.Tensor:
    """Raw coverage ``(1, n_bins, C)`` spanning 0 up to each track's invertible ceiling.

    The forward hard-clips at ``clip`` (in post-power, pre-scale units), so only coverage
    below that bound survives a round trip.
    """
    max_coverage = ((params.clip - params.clip_soft) ** 2 + params.clip_soft) ** (1.0 / params.power)
    fractions = torch.linspace(0.0, 1.0, n_bins, dtype=torch.float64).view(1, -1, 1)
    return (fractions * max_coverage.view(1, 1, -1)).to(torch.float64)


class TestRoundTrip:
    def test_round_trip_recovers_coverage_for_every_param_group(self):
        params = make_params()
        transform = BorzoiSquashedScale(params)
        coverage = coverage_below_hard_clip(params)

        recovered = transform.inverse(transform.forward(coverage))

        torch.testing.assert_close(recovered, coverage, rtol=1e-6, atol=1e-6)

    def test_round_trip_over_all_published_human_tracks(self):
        """Real per-track params, including the odd non-round sum_sqrt scales."""
        params = SoftClipParams.from_targets_df(load_target_metadata("human", source="borzoi"))
        transform = BorzoiSquashedScale(params)
        coverage = coverage_below_hard_clip(params, n_bins=4)

        recovered = transform.inverse(transform.forward(coverage))

        assert params.num_tracks == 7611
        torch.testing.assert_close(recovered, coverage, rtol=1e-5, atol=1e-5)

    def test_hard_clip_is_lossy_above_the_ceiling(self):
        """Coverage above ``clip`` saturates; documented, not a defect."""
        params = make_params([("sum", 64.0, 1.0, 256.0)])
        transform = BorzoiSquashedScale(params)
        # (clip - clip_soft)**2 + clip_soft is the largest invertible coverage value.
        ceiling = (256.0 - 64.0) ** 2 + 64.0
        above = torch.tensor([[[ceiling * 2]]], dtype=torch.float64)

        squashed = transform.forward(above)
        recovered = transform.inverse(squashed)

        torch.testing.assert_close(squashed, torch.tensor([[[256.0]]], dtype=torch.float64))
        torch.testing.assert_close(recovered, torch.tensor([[[ceiling]]], dtype=torch.float64))
        assert recovered.item() < above.item()


class TestBorzoiPytorchParity:
    def test_inverse_matches_undo_squashed_scale(self):
        """Parity with borzoi-pytorch on the single group its defaults describe."""
        params = make_params([("sum_sqrt", 384.0, 0.01, 768.0)])
        transform = BorzoiSquashedScale(params)
        x = torch.linspace(0.0, 7.68, 64, dtype=torch.float32).view(1, -1, 1)

        ours = transform.inverse(x)
        theirs = undo_squashed_scale(x, clip_soft=384, track_transform=3 / 4, track_scale=0.01, old_transform=True)

        torch.testing.assert_close(ours, theirs)

    def test_defaults_are_wrong_for_mean_tracks(self):
        """Motivates per-track params: the library defaults mis-scale ATAC/DNase/ChIP badly."""
        params = make_params([("mean", 32.0, 2.0, 128.0)])
        transform = BorzoiSquashedScale(params)
        x = torch.full((1, 4, 1), 100.0)

        ours = transform.inverse(x)
        defaults = undo_squashed_scale(x, clip_soft=384, track_transform=3 / 4, track_scale=0.01, old_transform=True)

        assert not torch.allclose(ours, defaults)


class TestPerTrackHeterogeneity:
    def test_power_applies_only_to_sum_sqrt_tracks(self):
        params = make_params([("mean", 32.0, 1.0, 128.0), ("sum_sqrt", 32.0, 1.0, 128.0)])
        transform = BorzoiSquashedScale(params)
        # Below clip_soft the forward reduces to ``scale * v ** power``, isolating the power.
        x = torch.full((1, 1, 2), 16.0, dtype=torch.float64)

        squashed = transform.forward(x)

        torch.testing.assert_close(squashed[0, 0, 0], torch.tensor(16.0, dtype=torch.float64))
        torch.testing.assert_close(squashed[0, 0, 1], torch.tensor(16.0**0.75, dtype=torch.float64))

    def test_tracks_are_transformed_independently(self):
        """One track's values must not influence another's -- catches axis mix-ups."""
        params = make_params()
        transform = BorzoiSquashedScale(params)
        coverage = coverage_below_hard_clip(params)

        full = transform.forward(coverage)
        per_track = torch.cat(
            [
                BorzoiSquashedScale(params.select([i])).forward(coverage[..., i : i + 1])
                for i in range(params.num_tracks)
            ],
            dim=-1,
        )

        torch.testing.assert_close(full, per_track)


class TestParamsLoading:
    def test_from_zarr_attrs_matches_from_targets_df(self):
        df = pd.DataFrame(
            {
                "identifier": ["a", "b"],
                "sum_stat": ["mean", "sum_sqrt"],
                "clip_soft": [32.0, 384.0],
                "scale": [2.0, 0.3],
                "clip": [128.0, 768.0],
            }
        )
        attrs = {
            "celltype_names": ["a", "b"],
            "track_clip": [128.0, 768.0],
            "track_clip_soft": [32.0, 384.0],
            "track_scale": [2.0, 0.3],
            "track_sum_stat": ["mean", "sum_sqrt"],
        }

        from_attrs = SoftClipParams.from_zarr_attrs(attrs)
        from_df = SoftClipParams.from_targets_df(df)

        assert from_attrs.track_names == from_df.track_names
        for field in ("clip", "clip_soft", "scale", "power"):
            torch.testing.assert_close(getattr(from_attrs, field), getattr(from_df, field))

    def test_from_zarr_attrs_raises_when_params_absent(self):
        """A store written without the params cannot be un-squashed; defaults would be wrong."""
        with pytest.raises(KeyError, match="track_clip_soft"):
            SoftClipParams.from_zarr_attrs({"celltype_names": ["a"], "track_clip": [128.0]})

    def test_inconsistent_attr_lengths_name_the_offending_attr(self):
        """A bare pandas 'All arrays must be of the same length' would not say which drifted."""
        attrs = {
            "celltype_names": ["a", "b"],
            "track_clip": [128.0, 768.0],
            "track_clip_soft": [32.0],
            "track_scale": [2.0, 0.3],
            "track_sum_stat": ["mean", "sum_sqrt"],
        }

        with pytest.raises(ValueError, match="inconsistent track counts") as excinfo:
            SoftClipParams.from_zarr_attrs(attrs)

        assert "track_clip_soft" in str(excinfo.value)
        assert "celltype_names has 2" in str(excinfo.value)

    def test_from_targets_df_raises_on_missing_column(self):
        df = pd.DataFrame({"identifier": ["a"], "sum_stat": ["mean"], "clip": [128.0], "scale": [2.0]})
        with pytest.raises(KeyError, match="clip_soft"):
            SoftClipParams.from_targets_df(df)

    def test_borzoi_targets_carry_clip_soft_but_enformer_targets_do_not(self):
        assert "clip_soft" in load_target_metadata("human", source="borzoi").columns
        assert "clip_soft" not in load_target_metadata("human", source="enformer").columns

    def test_unknown_source_raises(self):
        with pytest.raises(ValueError, match="Source must be one of"):
            load_target_metadata("human", source="alphagenome")


class TestSelect:
    def test_select_by_name_subsets_and_reorders(self):
        params = make_params()
        names = [params.track_names[3], params.track_names[0]]

        selected = params.select(names)

        assert selected.track_names == tuple(names)
        torch.testing.assert_close(selected.clip, params.clip[[3, 0]])
        torch.testing.assert_close(selected.power, params.power[[3, 0]])

    def test_select_by_index_matches_select_by_name(self):
        params = make_params()

        by_index = params.select([2, 5])
        by_name = params.select([params.track_names[2], params.track_names[5]])

        assert by_index.track_names == by_name.track_names
        torch.testing.assert_close(by_index.scale, by_name.scale)

    def test_select_accepts_numpy_indices(self):
        params = make_params()
        assert params.select(np.array([1, 0])).track_names == (params.track_names[1], params.track_names[0])

    @pytest.mark.parametrize(
        ("tracks", "error"),
        [
            (["nope"], KeyError),
            ([99], IndexError),
            (["track0", 1], TypeError),
            ([], ValueError),
        ],
    )
    def test_select_rejects_bad_input(self, tracks, error):
        with pytest.raises(error):
            make_params().select(tracks)


class TestValidation:
    def test_track_axis_mismatch_raises(self):
        transform = BorzoiSquashedScale(make_params())
        with pytest.raises(ValueError, match="track axis mismatch"):
            transform.forward(torch.zeros(1, 4, 3))

    def test_non_3d_input_raises(self):
        transform = BorzoiSquashedScale(make_params([("mean", 32.0, 2.0, 128.0)]))
        with pytest.raises(ValueError, match="3-D"):
            transform.forward(torch.zeros(4, 1))

    @pytest.mark.parametrize("direction", ["forward", "inverse"])
    def test_negative_values_raise_rather_than_producing_nan(self, direction):
        transform = BorzoiSquashedScale(make_params([("sum_sqrt", 384.0, 0.3, 768.0)]))
        x = torch.tensor([[[1.0], [-0.5]]])

        with pytest.raises(ValueError, match="negative values"):
            getattr(transform, direction)(x)

    def test_smoothed_recipe_is_not_implemented(self):
        with pytest.raises(NotImplementedError, match="transform_old|smoothed"):
            BorzoiSquashedScale(make_params(), recipe=SMOOTHED_RECIPE)

    def test_params_reject_ragged_fields(self):
        with pytest.raises(ValueError, match="match track_names"):
            SoftClipParams(
                clip=torch.ones(2),
                clip_soft=torch.ones(3),
                scale=torch.ones(2),
                power=torch.ones(2),
                sum_stat=("sum", "sum"),
                track_names=("a", "b"),
            )

    def test_params_reject_duplicate_track_names(self):
        with pytest.raises(ValueError, match="unique"):
            SoftClipParams(
                clip=torch.ones(2),
                clip_soft=torch.ones(2),
                scale=torch.ones(2),
                power=torch.ones(2),
                sum_stat=("sum", "sum"),
                track_names=("a", "a"),
            )

    def test_params_reject_power_contradicting_sum_stat(self):
        # sum_sqrt implies power 0.75; a directly-supplied 1.0 must be rejected, not silently used.
        with pytest.raises(ValueError, match="power contradicts sum_stat"):
            SoftClipParams(
                clip=torch.tensor([768.0]),
                clip_soft=torch.tensor([384.0]),
                scale=torch.tensor([0.3]),
                power=torch.tensor([1.0]),
                sum_stat=("sum_sqrt",),
                track_names=("t",),
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    def test_cuda_params_reject_power_contradicting_sum_stat(self):
        with pytest.raises(ValueError, match="power contradicts sum_stat.*track1"):
            SoftClipParams(
                clip=torch.tensor([128.0, 128.0], device="cuda"),
                clip_soft=torch.tensor([32.0, 32.0], device="cuda"),
                scale=torch.tensor([2.0, 2.0], device="cuda"),
                power=torch.tensor([1.0, 1.0], device="cuda"),
                sum_stat=("mean", "sum_sqrt"),
                track_names=("track0", "track1"),
            )

    def test_params_reject_unknown_sum_stat(self):
        with pytest.raises(ValueError, match="unknown sum_stat"):
            SoftClipParams(
                clip=torch.tensor([768.0]),
                clip_soft=torch.tensor([384.0]),
                scale=torch.tensor([0.3]),
                power=torch.tensor([1.0]),
                sum_stat=("bogus",),
                track_names=("t",),
            )


class TestDtype:
    def test_inverse_upcasts_reduced_precision_input(self):
        """bfloat16 carries ~3 significant digits; the inverse output spans ~1e7."""
        params = make_params([("sum_sqrt", 384.0, 0.01, 768.0)])
        transform = BorzoiSquashedScale(params)
        x = torch.full((1, 2, 1), 7.0, dtype=torch.bfloat16)

        out = transform.inverse(x)

        assert out.dtype == COMPUTE_DTYPE
        torch.testing.assert_close(out, transform.inverse(x.to(COMPUTE_DTYPE)))

    def test_forward_preserves_input_dtype(self):
        transform = BorzoiSquashedScale(make_params())
        coverage = coverage_below_hard_clip(make_params()).to(torch.float32)
        assert transform.forward(coverage).dtype == torch.float32

    def test_float64_is_not_downcast_by_the_inverse(self):
        transform = BorzoiSquashedScale(make_params())
        x = torch.zeros(1, 2, len(PARAM_GROUPS), dtype=torch.float64)
        assert transform.inverse(x).dtype == torch.float64


class TestCuda:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    @pytest.mark.parametrize("direction", ["forward", "inverse"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_matches_cpu(self, direction, dtype):
        params = make_params([("mean", 32.0, 2.0, 128.0), ("sum_sqrt", 32.0, 0.3, 128.0)])
        x = torch.tensor([[[1.0, 1.0], [16.0, 16.0], [400.0, 400.0]]], dtype=dtype)
        cpu_transform = BorzoiSquashedScale(params)
        gpu_transform = BorzoiSquashedScale(params)

        expected = getattr(cpu_transform, direction)(x)
        actual = getattr(gpu_transform, direction)(x.to("cuda"))

        assert actual.device.type == "cuda"
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


def test_satisfies_target_transform_protocol():
    assert isinstance(BorzoiSquashedScale(make_params()), TargetTransform)


class TestParamValidation:
    """Values that would corrupt targets must fail at construction, not at write time."""

    @pytest.mark.parametrize("bad_stat", ["sum_sqrt ", "SUM_SQRT", "max", ""])
    def test_unknown_sum_stat_raises(self, bad_stat):
        with pytest.raises(ValueError, match="unknown sum_stat"):
            make_params([(bad_stat, 32.0, 2.0, 128.0)])

    @pytest.mark.parametrize("scale", [0.0, -1.0])
    def test_non_positive_scale_raises(self, scale):
        """scale=0 writes all-zero targets and makes the inverse divide by zero."""
        with pytest.raises(ValueError, match="scale must be > 0"):
            make_params([("mean", 32.0, scale, 128.0)])

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_non_finite_params_raise(self, value):
        with pytest.raises(ValueError, match="must be finite"):
            make_params([("mean", value, 2.0, 128.0)])

    def test_clip_below_clip_soft_raises(self):
        with pytest.raises(ValueError, match="clip must be >= clip_soft"):
            make_params([("mean", 128.0, 2.0, 32.0)])

    def test_negative_clip_soft_raises(self):
        with pytest.raises(ValueError, match="clip_soft must be >= 0"):
            make_params([("mean", -1.0, 2.0, 128.0)])

    def test_published_human_targets_pass_validation(self):
        assert SoftClipParams.from_targets_df(load_target_metadata("human", source="borzoi")).num_tracks == 7611


class TestIntegerInput:
    """Integer coverage must not be silently zeroed by integer-truncated parameters."""

    @pytest.mark.parametrize("direction", ["forward", "inverse"])
    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    def test_integer_input_is_upcast_not_truncated(self, direction, dtype):
        params = make_params([("sum_sqrt", 384.0, 0.3, 768.0)])
        transform = BorzoiSquashedScale(params)
        x = torch.full((1, 2, 1), 10, dtype=dtype)

        out = getattr(transform, direction)(x)

        assert out.dtype == COMPUTE_DTYPE
        torch.testing.assert_close(out, getattr(transform, direction)(x.to(COMPUTE_DTYPE)))
        assert bool((out > 0).all())

    def test_integer_forward_matches_float_forward(self):
        params = make_params()
        transform = BorzoiSquashedScale(params)
        x = torch.arange(1, 1 + 2 * params.num_tracks, dtype=torch.int64).reshape(1, 2, params.num_tracks)

        torch.testing.assert_close(transform.forward(x), transform.forward(x.to(torch.float32)))


class TestBroadcastCache:
    def test_params_are_converted_once_per_device_and_dtype(self):
        transform = BorzoiSquashedScale(make_params())
        x32 = coverage_below_hard_clip(make_params()).to(torch.float32)

        transform.forward(x32)
        cached = transform._broadcast_cache[(x32.device, x32.dtype)]
        transform.forward(x32)

        assert transform._broadcast_cache[(x32.device, x32.dtype)] is cached
        transform.forward(x32.to(torch.float64))
        assert len(transform._broadcast_cache) == 2

    def test_cached_params_do_not_leak_across_dtypes(self):
        params = make_params()
        transform = BorzoiSquashedScale(params)
        coverage = coverage_below_hard_clip(params)

        as_float64 = transform.forward(coverage)
        as_float32 = transform.forward(coverage.to(torch.float32))

        torch.testing.assert_close(as_float32.to(torch.float64), as_float64, rtol=1e-6, atol=1e-4)


class TestContract:
    """Conformance to the target-processing pipeline contract."""

    def test_forward_gradient_is_finite_across_the_soft_clip_knee(self):
        # Regression: sqrt(v - clip_soft) on the discarded torch.where branch used to
        # backprop 0 * NaN into every bin at or below the knee. Coverage starts above 0
        # because x ** 0.75 has an inherent (unrelated) infinite derivative at exactly 0.
        params = make_params([("sum_sqrt", 4.0, 0.3, 32.0)])
        coverage = torch.linspace(0.5, 100.0, 32, dtype=torch.float32).view(1, -1, 1).requires_grad_(True)
        BorzoiSquashedScale(params).forward(coverage).sum().backward()

        assert coverage.grad is not None
        assert torch.isfinite(coverage.grad).all()

    def test_record_describes_the_stage_and_round_trips(self):
        transform = BorzoiSquashedScale(make_params())
        record = transform.record

        assert isinstance(transform, TargetTransform)
        assert (record.input_space, record.output_space) == ("coverage", "squashed")
        assert record.application == "per_track"
        assert record.inverse_kind == "lossy"
        assert record.track_names == make_params().track_names
        assert list(record.parameters["sum_stat"]) == list(make_params().sum_stat)
        assert TargetStageRecord.from_dict(record.to_dict()) == record


class TestZarrAttrsRoundTrip:
    def test_to_zarr_attrs_reconstructs_the_same_params(self):
        params = make_params()
        attrs = {**params.to_zarr_attrs(), "celltype_names": list(params.track_names)}

        restored = SoftClipParams.from_zarr_attrs(attrs)

        torch.testing.assert_close(restored.clip, params.clip)
        torch.testing.assert_close(restored.clip_soft, params.clip_soft)
        torch.testing.assert_close(restored.scale, params.scale)
        torch.testing.assert_close(restored.power, params.power)
        assert restored.sum_stat == params.sum_stat
        assert restored.track_names == params.track_names


class TestValidateBinning:
    def test_matching_aggregation_passes(self):
        # sum_sqrt implies summed bins; sum agrees.
        BorzoiSquashedScale(make_params([("sum_sqrt", 384.0, 0.3, 768.0)])).validate_binning("sum")
        BorzoiSquashedScale(make_params([("mean", 32.0, 2.0, 128.0)])).validate_binning("mean")

    def test_contradicting_aggregation_names_the_stat(self):
        transform = BorzoiSquashedScale(make_params([("sum_sqrt", 384.0, 0.3, 768.0)]))
        with pytest.raises(ValueError, match="sum_sqrt"):
            transform.validate_binning("mean")


class TestBuildTargetTransform:
    def test_none_spec_returns_none(self):
        assert build_target_transform(None, ["track0"]) is None

    def test_params_spec_applies_to_every_track(self):
        spec = {
            "name": "borzoi_squashed_scale",
            "params": {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128},
        }
        transform = build_target_transform(spec, ["a", "b", "c"])

        assert isinstance(transform, BorzoiSquashedScale)
        assert transform.params.track_names == ("a", "b", "c")
        assert transform.params.sum_stat == ("mean", "mean", "mean")
        torch.testing.assert_close(transform.params.scale, torch.full((3,), 2.0, dtype=torch.float64))

    def test_targets_txt_is_reindexed_to_requested_order(self, tmp_path):
        table = pd.DataFrame(
            {
                "identifier": ["x", "y", "z"],
                "sum_stat": ["sum", "mean", "sum_sqrt"],
                "clip_soft": [64.0, 32.0, 384.0],
                "scale": [1.0, 2.0, 0.3],
                "clip": [256.0, 128.0, 768.0],
            }
        )
        path = tmp_path / "targets.txt"
        table.to_csv(path, sep="\t", index=False)

        transform = build_target_transform({"name": "borzoi_squashed_scale", "targets_txt": str(path)}, ["z", "x"])

        assert transform.params.track_names == ("z", "x")
        assert transform.params.sum_stat == ("sum_sqrt", "sum")

    def test_neither_params_nor_targets_txt_raises(self):
        with pytest.raises(ValueError, match="exactly one"):
            build_target_transform({"name": "borzoi_squashed_scale"}, ["a"])

    def test_both_params_and_targets_txt_raises(self):
        spec = {"name": "borzoi_squashed_scale", "params": {}, "targets_txt": "x.txt"}
        with pytest.raises(ValueError, match="exactly one"):
            build_target_transform(spec, ["a"])

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="unknown target transform"):
            build_target_transform({"name": "nope", "params": {}}, ["a"])

    def test_prebuilt_transform_matching_tracks_passes_through(self):
        transform = BorzoiSquashedScale(make_params())
        assert build_target_transform(transform, list(transform.params.track_names)) is transform

    def test_prebuilt_transform_wrong_tracks_raises(self):
        transform = BorzoiSquashedScale(make_params())
        with pytest.raises(ValueError, match="different tracks"):
            build_target_transform(transform, ["not", "these"])
