"""Tests that the prediction cache identity tracks the stored target view and space."""

import numpy as np
import pandas as pd
import zarr

from regrex.data.target_processing import TargetPipeline
from regrex.data.target_transforms import BorzoiSquashedScale, SoftClipParams
from regrex.evaluation.cache_identity import build_dataset_cache_identity, finalize_prediction_cache_identity

SHARED_PARAMS = {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128}


def make_params(clip_soft: int = 32, track_names: tuple[str, ...] = ("a", "b")) -> SoftClipParams:
    return SoftClipParams.from_targets_df(
        pd.DataFrame([{**SHARED_PARAMS, "clip_soft": clip_soft, "identifier": track} for track in track_names])
    )


class _Dataset:
    """Minimal dataset exposing the target-space contract the cache identity reads."""

    def __init__(self, params: SoftClipParams | None, targets: object = None) -> None:
        self._params = params
        if targets is not None:
            self.targets = targets

    def target_transform_params(self) -> SoftClipParams | None:
        return self._params

    def __len__(self) -> int:
        return 1


def _target_array(tmp_path, name: str = "target"):
    root = zarr.open_group(str(tmp_path / "store.zarr"), mode="w")
    grp = root.create_group("human")
    return grp.create_array(name, data=np.zeros((2, 2, 2), dtype=np.float32))


class TestTargetViewIdentity:
    def test_absent_params_add_no_keys(self):
        """A store whose target space is unrecorded must not change the identity shape."""
        identity = build_dataset_cache_identity(_Dataset(None))
        assert "target_processing" not in identity
        assert "target_array" not in identity

    def test_missing_api_adds_no_keys(self):
        """A dataset without the params API (e.g. the multi-species wrapper) is unchanged too."""

        class _NoApiDataset:
            def __len__(self) -> int:
                return 1

        identity = build_dataset_cache_identity(_NoApiDataset())
        assert "target_processing" not in identity
        assert "target_array" not in identity

    def test_fingerprint_is_the_pipeline_fingerprint(self):
        params = make_params()
        identity = build_dataset_cache_identity(_Dataset(params))
        assert identity["target_processing"] == TargetPipeline([BorzoiSquashedScale(params)]).fingerprint

    def test_identical_params_yield_identical_identity(self):
        assert build_dataset_cache_identity(_Dataset(make_params())) == build_dataset_cache_identity(
            _Dataset(make_params())
        )

    def test_different_target_space_changes_identity(self):
        base = build_dataset_cache_identity(_Dataset(make_params(clip_soft=32)))
        changed = build_dataset_cache_identity(_Dataset(make_params(clip_soft=64)))
        assert base["target_processing"] != changed["target_processing"]
        assert base != changed

    def test_target_array_name_comes_from_the_zarr_array(self, tmp_path):
        array = _target_array(tmp_path)
        assert array.name is not None  # the zarr API we rely on exists
        identity = build_dataset_cache_identity(_Dataset(make_params(), targets=array))
        assert identity["target_array"] == str(array.name)

    def test_different_target_array_changes_identity(self, tmp_path):
        base = build_dataset_cache_identity(_Dataset(make_params(), targets=_target_array(tmp_path, "target")))
        other = build_dataset_cache_identity(
            _Dataset(make_params(), targets=_target_array(tmp_path / "other", "target_raw"))
        )
        assert base["target_array"] != other["target_array"]
        assert base != other


class TestPredictionCacheFingerprint:
    """The SHA-256 that ``_load_cache`` compares must move with the stored target space."""

    def _fingerprint(self, params: SoftClipParams | None) -> str:
        dataset_identity = build_dataset_cache_identity(_Dataset(params))
        _, fingerprint = finalize_prediction_cache_identity({}, "test", dataset_identity, None, ["a", "b"])
        return fingerprint

    def test_changed_target_space_changes_the_fingerprint(self):
        assert self._fingerprint(make_params(clip_soft=32)) != self._fingerprint(make_params(clip_soft=64))

    def test_identical_target_space_keeps_the_fingerprint(self):
        assert self._fingerprint(make_params()) == self._fingerprint(make_params())

    def test_no_params_matches_the_pre_change_fingerprint(self):
        """Without recorded params the identity is unchanged, so the fingerprint is stable."""
        no_params = finalize_prediction_cache_identity(
            {}, "test", build_dataset_cache_identity(_Dataset(None)), None, ["a", "b"]
        )
        assert no_params[1] == self._fingerprint(None)


def test_nested_multi_species_identity_recurses(tmp_path):
    """Per-species target views enter through the recursive ``datasets`` walk."""
    human = _Dataset(make_params(), targets=_target_array(tmp_path, "target"))

    class _Wrapper:
        def __init__(self) -> None:
            self.datasets = {"human": human}

        def __len__(self) -> int:
            return 1

    identity = build_dataset_cache_identity(_Wrapper())
    # The wrapper itself records nothing; the per-species view lives one level down.
    assert "target_processing" not in identity
    assert (
        identity["datasets"]["human"]["target_processing"]
        == TargetPipeline([BorzoiSquashedScale(make_params())]).fingerprint
    )


class TestRuntimePipelineIdentity:
    """The runtime pipeline changes what the cached targets are, so it must be in the key."""

    def _fingerprint(self, pipeline: TargetPipeline | None) -> str:
        dataset_identity = build_dataset_cache_identity(_Dataset(None))
        _, fingerprint = finalize_prediction_cache_identity(
            {}, "test", dataset_identity, None, ["a", "b"], runtime_pipeline=pipeline
        )
        return fingerprint

    def test_no_runtime_pipeline_is_byte_identical_to_the_legacy_identity(self):
        """target_processing=null with no stored view metadata must not invalidate old caches."""
        dataset_identity = build_dataset_cache_identity(_Dataset(None))
        legacy = finalize_prediction_cache_identity({}, "test", dataset_identity, None, ["a", "b"])
        assert "runtime_target_processing" not in legacy[0]["evaluation"]
        assert legacy[1] == self._fingerprint(None)

    def test_different_runtime_pipelines_produce_different_keys(self):
        first = TargetPipeline([BorzoiSquashedScale(make_params(clip_soft=32))])
        second = TargetPipeline([BorzoiSquashedScale(make_params(clip_soft=64))])
        assert self._fingerprint(first) != self._fingerprint(second)

    def test_equal_runtime_pipelines_produce_equal_keys(self):
        assert self._fingerprint(TargetPipeline([BorzoiSquashedScale(make_params())])) == self._fingerprint(
            TargetPipeline([BorzoiSquashedScale(make_params())])
        )

    def test_adding_a_runtime_pipeline_changes_the_key(self):
        assert self._fingerprint(None) != self._fingerprint(TargetPipeline([BorzoiSquashedScale(make_params())]))
