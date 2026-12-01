"""Tests for the evaluator orchestration logic.

Tests use synthetic data and a mock model to verify the evaluation pipeline
produces a tidy DataFrame with expected columns and finite values.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.cbook import is_math_text
from matplotlib.figure import Figure
from matplotlib.text import Text
from omegaconf import OmegaConf

from regrex.evaluation.evaluator import (
    EvaluationResults,
    _compute_metrics_for_bundle,
    _resolve_data_config,
    _resolve_shared_enhancer_ids,
    _resolve_shared_labels,
    _run_validated_enhancer_evaluation,
    run_evaluation,
)
from regrex.evaluation.manifest import EvaluationManifest, ValidatedEnhancerEntry
from regrex.evaluation.predictor import PredBundle
from regrex.evaluation.reporter import write_validated_enhancer_summary


def _synthetic_bundle(split: str, species: str | None, target_names: list[str], n_samples: int = 8) -> PredBundle:
    rng = np.random.default_rng(len(target_names))
    shape = (n_samples, 4, len(target_names))
    preds = rng.standard_normal(shape).astype(np.float32)
    targets = rng.standard_normal(shape).astype(np.float32)
    return PredBundle(
        preds=preds,
        targets=targets,
        mask=np.ones(shape, dtype=np.float32),
        preds_collapsed=preds.mean(axis=1),
        targets_collapsed=targets.mean(axis=1),
        split=split,
        target_names=target_names,
        species=species,
    )


def test_numpy_metrics_drop_rows_without_a_supervised_value() -> None:
    """A fully excluded row (all fill, NaN target) is not an observation, not a (0, 0) point."""
    kept = _synthetic_bundle("test", None, ["a", "b"], n_samples=6)
    extra = np.full((1, 4, 2), np.nan, dtype=np.float32)
    padded = PredBundle(
        preds=np.concatenate([kept.preds, extra]),
        targets=np.concatenate([kept.targets, extra]),
        mask=np.concatenate([kept.mask, np.zeros_like(extra)]),
        preds_collapsed=np.concatenate([kept.preds_collapsed, np.zeros((1, 2), dtype=np.float32)]),
        targets_collapsed=np.concatenate([kept.targets_collapsed, np.zeros((1, 2), dtype=np.float32)]),
        split="test",
        target_names=["a", "b"],
        species=None,
    )
    requested = ["r2", "spearman_per_target"]
    expected = _compute_metrics_for_bundle(kept, requested, torch.device("cpu"))
    observed = _compute_metrics_for_bundle(padded, requested, torch.device("cpu"))
    # An unregistered name is skipped silently, so name what actually ran.
    assert [row["metric"] for row in observed] == requested
    for want, got in zip(expected, observed, strict=True):
        assert got["metric"] == want["metric"]
        np.testing.assert_allclose(got["per_target_values"], want["per_target_values"])
        assert np.isfinite(got["per_target_values"]).all()


class TestComputeMetricsForBundle:
    @pytest.fixture()
    def bundle(self) -> PredBundle:
        """Synthetic PredBundle with known properties."""
        rng = np.random.default_rng(42)
        N, output_bins, C = 16, 32, 4
        targets = rng.standard_normal((N, output_bins, C)).astype(np.float32)
        preds = (targets + rng.standard_normal((N, output_bins, C)) * 0.2).astype(np.float32)
        mask = np.ones((N, output_bins, C), dtype=np.float32)
        mask[:, -4:, :] = 0.0

        preds_collapsed = (preds * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        targets_collapsed = (targets * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)

        return PredBundle(
            preds=preds,
            targets=targets,
            mask=mask,
            preds_collapsed=preds_collapsed,
            targets_collapsed=targets_collapsed,
            split="test",
            target_names=[f"track_{index}" for index in range(C)],
        )

    def test_torchmetrics_produces_results(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["pearson_per_target", "mae", "mse"], torch.device("cpu"))
        assert len(results) == 3
        for r in results:
            assert "metric" in r
            assert "mean" in r
            assert np.isfinite(r["mean"])

    def test_numpy_metrics_produce_results(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["log_mse", "r2"], torch.device("cpu"))
        assert len(results) == 2
        for r in results:
            assert np.isfinite(r["mean"])

    def test_unknown_metric_skipped(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["nonexistent_metric", "mae"], torch.device("cpu"))
        assert len(results) == 1
        assert results[0]["metric"] == "mae"

    def test_per_target_values_included(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["pearson_per_target"], torch.device("cpu"))
        assert results[0]["per_target_values"] is not None
        assert len(results[0]["per_target_values"]) == 4  # C=4


class TestRunEvaluation:
    @pytest.fixture()
    def mock_cfg(self, tmp_path: Path) -> dict:
        return OmegaConf.create(
            {
                "seed": 42,
                "device": "cpu",
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "output"),
                "use_cache": False,
            }
        )

    @pytest.fixture()
    def mock_manifest(self, tmp_path: Path) -> EvaluationManifest:
        # Create a dummy checkpoint file so path validation doesn't warn
        ckpt = tmp_path / "model.ckpt"
        ckpt.touch()
        return EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "name": "test_model",
                            "model": str(ckpt),
                            "dataset": "demo/single_species",
                            "datamodule": "demo/default",
                            "splits": ["test"],
                            "metrics": ["mae", "mse"],
                        }
                    ]
                }
            }
        )

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_produces_tidy_dataframe(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        mock_cfg: dict,
        mock_manifest: EvaluationManifest,
    ) -> None:
        # Mock model
        model = MagicMock()
        model.eval = MagicMock(return_value=model)
        model.to = MagicMock(return_value=model)
        mock_load_model.return_value = model

        # Mock data config
        mock_resolve_cfg.return_value = _resolve_data_config("demo/single_species", 42, datamodule="demo/default")

        # Mock predictions
        rng = np.random.default_rng(42)
        N, output_bins, C = 8, 16, 3
        bundle = PredBundle(
            preds=rng.standard_normal((N, output_bins, C)).astype(np.float32),
            targets=rng.standard_normal((N, output_bins, C)).astype(np.float32),
            mask=np.ones((N, output_bins, C), dtype=np.float32),
            preds_collapsed=rng.standard_normal((N, C)).astype(np.float32),
            targets_collapsed=rng.standard_normal((N, C)).astype(np.float32),
            split="test",
            target_names=[f"track_{index}" for index in range(C)],
        )
        mock_predict.return_value = {"test": bundle}

        with patch("regrex.evaluation.evaluator.instantiate") as mock_inst:
            mock_dm = MagicMock()
            mock_inst.return_value = mock_dm

            results = run_evaluation(mock_manifest, mock_cfg)

        assert isinstance(results, EvaluationResults)
        result = results.stage1
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        expected_columns = {"model", "dataset", "split", "metric", "mean", "median", "std", "n_tracks"}
        assert expected_columns.issubset(set(result.columns))
        assert set(result["reporting_space"]) == {"model"}

        # Should have 2 rows (mae + mse)
        assert len(result) == 2
        assert set(result["metric"]) == {"mae", "mse"}
        assert all(np.isfinite(result["mean"]))
        assert result["species"].isna().all()
        assert result["target_names"].iloc[0] == ["track_0", "track_1", "track_2"]
        assert mock_predict.call_args.kwargs["model_reference"].endswith("model.ckpt")
        mock_resolve_cfg.assert_called_once_with(
            "demo/single_species", 42, datamodule="demo/default", data_overrides={}
        )
        assert mock_predict.call_args.kwargs["data_config"] == OmegaConf.to_container(
            mock_resolve_cfg.return_value, resolve=True
        )

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_multi_species_rows_carry_head_identity(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        mock_cfg: dict,
        mock_manifest: EvaluationManifest,
    ) -> None:
        mock_load_model.return_value = MagicMock()
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})
        mock_predict.return_value = {
            ("test", "hg38"): _synthetic_bundle(split="test", species="hg38", target_names=["h0", "h1", "h2"]),
            ("test", "mm10"): _synthetic_bundle(split="test", species="mm10", target_names=["m0", "m1"]),
        }

        with patch("regrex.evaluation.evaluator.instantiate"):
            result = run_evaluation(mock_manifest, mock_cfg).stage1

        assert result is not None
        assert len(result) == 4  # 2 heads x (mae + mse)
        assert set(result["species"]) == {"hg38", "mm10"}
        hg38_row = result[result["species"] == "hg38"].iloc[0]
        mm10_row = result[result["species"] == "mm10"].iloc[0]
        assert hg38_row["target_names"] == ["h0", "h1", "h2"]
        assert mm10_row["target_names"] == ["m0", "m1"]
        assert (hg38_row["n_tracks"], mm10_row["n_tracks"]) == (3, 2)

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_eval_tracks_subset_all_metrics_without_changing_cached_predictions(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        mock_cfg: dict,
    ) -> None:
        names = ["a", "b", "unrelated"]
        mock_load_model.return_value.target_names = names
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})
        targets = np.array([[0, 1, 1], [1, 0, 2], [2, 3, 3], [3, 2, 1]], dtype=np.float32)[:, None, :]
        preds = targets.copy()
        preds[:, :, 2] = 100
        mask = np.ones_like(targets)
        mask[0] = 0
        bundle = PredBundle(
            preds=preds,
            targets=targets,
            mask=mask,
            preds_collapsed=np.where(mask[:, 0], preds[:, 0], 0),
            targets_collapsed=np.where(mask[:, 0], targets[:, 0], 0),
            split="test",
            target_names=names,
        )
        mock_predict.return_value = {"test": bundle}
        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "model": "model.ckpt",
                            "dataset": "demo/single_species",
                            "metrics": ["pearson_specificity", "mae"],
                            "eval_tracks": ["b", "a"],
                        }
                    ]
                }
            }
        )

        with patch("regrex.evaluation.evaluator.instantiate"):
            result = run_evaluation(manifest, mock_cfg).stage1

        assert result is not None
        rows = result.set_index("metric")
        assert rows.loc["pearson_specificity", "mean"] == pytest.approx(1.0)
        assert rows.loc["mae", "mean"] == pytest.approx(0.0)
        assert result["n_tracks"].tolist() == [2, 2]
        assert result["target_names"].tolist() == [["b", "a"], ["b", "a"]]
        assert bundle.target_names == names
        assert bundle.preds.shape[-1] == 3
        np.testing.assert_array_equal(bundle.preds[:, :, 2], 100)

    @pytest.mark.parametrize(
        ("target_names", "eval_species", "tracks", "message"),
        [
            (["a", "b"], None, ["missing"], "Unknown"),
            (["a", "a"], None, ["a"], "ambiguous"),
            ({"human": ["a", "b"], "mouse": ["b", "c"]}, ["human", "mouse"], ["a"], "mouse"),
        ],
    )
    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_unknown_or_ambiguous_eval_tracks_fail_before_prediction(
        self,
        mock_predict: MagicMock,
        mock_load_model: MagicMock,
        target_names: list[str] | dict[str, list[str]],
        eval_species: list[str] | None,
        tracks: list[str],
        message: str,
        mock_cfg: dict,
    ) -> None:
        mock_load_model.return_value.target_names = target_names
        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "model": "model.ckpt",
                            "dataset": "demo/single_species",
                            "eval_species": eval_species,
                            "eval_tracks": tracks,
                        }
                    ]
                }
            }
        )
        with pytest.raises(ValueError, match=message):
            run_evaluation(manifest, mock_cfg)
        mock_predict.assert_not_called()

    @pytest.mark.parametrize(
        ("metrics", "tracks", "message"),
        [
            (["multiclass_f1"], ["a", "b"], "multiclass"),
            (["pearson_specificity"], ["a"], "at least two"),
        ],
    )
    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_incompatible_metric_panel_fails_before_prediction(
        self,
        mock_predict: MagicMock,
        mock_load_model: MagicMock,
        metrics: list[str],
        tracks: list[str],
        message: str,
        mock_cfg: dict,
    ) -> None:
        mock_load_model.return_value.target_names = ["a", "b", "c"]
        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "model": "model.ckpt",
                            "dataset": "demo/single_species",
                            "metrics": metrics,
                            "eval_tracks": tracks,
                        }
                    ]
                }
            }
        )
        with pytest.raises(ValueError, match=message):
            run_evaluation(manifest, mock_cfg)
        mock_predict.assert_not_called()

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_multiclass_metrics_accept_a_reordered_full_vocabulary(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        mock_cfg: dict,
    ) -> None:
        names = ["a", "b", "c"]
        mock_load_model.return_value.target_names = names
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})
        targets = np.eye(3, dtype=np.float32)[:, None, :]
        preds = targets * 10
        mock_predict.return_value = {
            "test": PredBundle(
                preds=preds,
                targets=targets,
                mask=np.ones_like(targets),
                preds_collapsed=preds[:, 0],
                targets_collapsed=targets[:, 0],
                split="test",
                target_names=names,
            )
        }
        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "model": "model.ckpt",
                            "dataset": "demo/single_species",
                            "metrics": ["multiclass_f1"],
                            "eval_tracks": ["b", "a", "c"],
                        }
                    ]
                }
            }
        )
        with patch("regrex.evaluation.evaluator.instantiate"):
            result = run_evaluation(manifest, mock_cfg).stage1
        assert result is not None
        assert result["mean"].iloc[0] == pytest.approx(1.0)
        assert result["target_names"].iloc[0] == ["b", "a", "c"]


class TestReportingSpace:
    """Metrics computed in coverage space must be labelled as such in the output."""

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_coverage_space_rows_are_labelled_and_differ(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        ckpt = tmp_path / "model.ckpt"
        ckpt.touch()
        tracks = ["t0", "t1", "t2"]
        entry = {
            "name": "test_model",
            "model": str(ckpt),
            "dataset": "demo/single_species",
            "splits": ["test"],
            "metrics": ["mae"],
        }
        inverse_transform = {
            "name": "borzoi_squashed_scale",
            "params": {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128},
        }

        model = MagicMock()
        model.eval = MagicMock(return_value=model)
        model.to = MagicMock(return_value=model)
        model.target_names = tracks
        mock_load_model.return_value = model
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})

        rng = np.random.default_rng(0)
        N, output_bins, C = 8, 16, len(tracks)
        preds = rng.uniform(0.0, 80.0, (N, output_bins, C)).astype(np.float32)
        targets = rng.uniform(0.0, 80.0, (N, output_bins, C)).astype(np.float32)
        mask = np.ones((N, output_bins, C), dtype=np.float32)
        bundle = PredBundle(
            preds=preds,
            targets=targets,
            mask=mask,
            preds_collapsed=preds.mean(axis=1),
            targets_collapsed=targets.mean(axis=1),
            split="test",
            target_names=tracks,
            species=None,
        )
        mock_predict.return_value = {"test": bundle}

        cfg = OmegaConf.create(
            {
                "seed": 42,
                "device": "cpu",
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "output"),
                "use_cache": False,
            }
        )

        with patch("regrex.evaluation.evaluator.instantiate", return_value=MagicMock()):
            plain = run_evaluation(EvaluationManifest.from_config({"manifest": {"entries": [entry]}}), cfg).stage1
            converted = run_evaluation(
                EvaluationManifest.from_config(
                    {"manifest": {"entries": [{**entry, "inverse_transform": inverse_transform}]}}
                ),
                cfg,
            ).stage1

        assert set(plain["reporting_space"]) == {"model"}
        assert set(converted["reporting_space"]) == {"coverage"}
        assert float(plain["mean"].iloc[0]) != float(converted["mean"].iloc[0])

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_eval_tracks_are_selected_before_track_specific_inverse(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        tmp_path: Path,
    ) -> None:
        names = ["t0", "t1", "t2"]
        mock_load_model.return_value.target_names = names
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})
        targets = np.array([[[2, 4, 0]], [[4, 8, 0]]], dtype=np.float32)
        preds = targets + np.array([[[2, 4, -1]]], dtype=np.float32)
        mock_predict.return_value = {
            "test": PredBundle(
                preds=preds,
                targets=targets,
                mask=np.ones_like(targets),
                preds_collapsed=preds[:, 0],
                targets_collapsed=targets[:, 0],
                split="test",
                target_names=names,
            )
        }
        table = tmp_path / "targets.txt"
        pd.DataFrame(
            {
                "identifier": names,
                "sum_stat": ["mean"] * 3,
                "clip_soft": [32] * 3,
                "clip": [128] * 3,
                "scale": [2.0, 4.0, 8.0],
            }
        ).to_csv(table, sep="\t", index=False)
        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "model": "model.ckpt",
                            "dataset": "demo/single_species",
                            "metrics": ["mae"],
                            "eval_tracks": ["t1", "t0"],
                            "inverse_transform": {"name": "borzoi_squashed_scale", "targets_txt": str(table)},
                        }
                    ]
                }
            }
        )

        with patch("regrex.evaluation.evaluator.instantiate"):
            result = run_evaluation(manifest, OmegaConf.create({"device": "cpu"})).stage1

        assert result is not None
        assert result["mean"].iloc[0] == pytest.approx(1.0)
        assert result["target_names"].iloc[0] == ["t1", "t0"]
        assert result["reporting_space"].iloc[0] == "coverage"


class TestRunEvaluationCombined:
    """The unified EvaluationManifest partitions entries and runs each pipeline."""

    @pytest.fixture()
    def cfg(self, tmp_path: Path) -> dict:
        return OmegaConf.create(
            {
                "seed": 42,
                "device": "cpu",
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "out"),
                "use_cache": False,
            }
        )

    @staticmethod
    def _manifest(tmp_path: Path, *, stage1: bool, validated: bool) -> EvaluationManifest:
        ckpt = tmp_path / "m.ckpt"
        ckpt.touch()
        entries: list[dict] = []
        if stage1:
            entries.append({"entry_type": "stage1", "model": str(ckpt), "dataset": "demo/single_species"})
        if validated:
            entries.append(
                {
                    "entry_type": "validated_enhancer_eval",
                    "model": str(ckpt),
                    "enhancer_table": str(tmp_path / "e.csv"),
                    "enhancer_id_column": "Enhancer ID",
                    "target_column": "Primary TCP",
                    "sequence_column": "Sequence",
                    "target_to_track": {"L5_ET": "x"},
                }
            )
        return EvaluationManifest.from_config({"manifest": {"entries": entries}})

    def test_mixed_manifest_runs_both_pipelines(self, cfg: dict, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path, stage1=True, validated=True)
        stage1_df = pd.DataFrame([{"model": "m"}])
        ve_result = MagicMock()

        with (
            patch("regrex.evaluation.evaluator._run_stage1_evaluation", return_value=stage1_df) as mock_stage1,
            patch(
                "regrex.evaluation.evaluator._run_validated_enhancer_evaluation", return_value=ve_result
            ) as mock_validated,
        ):
            result = run_evaluation(manifest, cfg)

        assert isinstance(result, EvaluationResults)
        assert result.stage1 is stage1_df
        assert result.validated_enhancer is ve_result
        # Each pipeline receives a list of its own entry type.
        assert isinstance(mock_stage1.call_args.args[0], list)
        assert isinstance(mock_validated.call_args.args[0], list)

    def test_stage1_only_manifest_skips_validated(self, cfg: dict, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path, stage1=True, validated=False)
        with (
            patch(
                "regrex.evaluation.evaluator._run_stage1_evaluation",
                return_value=pd.DataFrame([{"model": "m"}]),
            ),
            patch("regrex.evaluation.evaluator._run_validated_enhancer_evaluation") as mock_validated,
        ):
            result = run_evaluation(manifest, cfg)

        assert isinstance(result, EvaluationResults)
        assert result.validated_enhancer is None
        mock_validated.assert_not_called()


class TestResolveSharedLabels:
    @staticmethod
    def _entry(restrict: bool) -> ValidatedEnhancerEntry:
        return ValidatedEnhancerEntry(
            entry_type="validated_enhancer_eval",
            model="m",
            target_to_track={"L0": ["t0"], "L1": ["t1"], "L2": ["t2"]},
            restrict_to_shared_targets=restrict,
        )

    @staticmethod
    def _scored(entry: ValidatedEnhancerEntry, track_names: list[str]) -> SimpleNamespace:
        return SimpleNamespace(entry=entry, track_names=track_names)

    def test_returns_none_when_not_requested(self) -> None:
        entry = self._entry(restrict=False)
        scored = [self._scored(entry, ["t0", "t1", "t2"])]
        assert _resolve_shared_labels(scored, [entry]) is None

    def test_intersects_supported_labels(self) -> None:
        a, b = self._entry(restrict=True), self._entry(restrict=True)
        scored = [self._scored(a, ["t0", "t1", "t2"]), self._scored(b, ["t0", "t1"])]
        assert _resolve_shared_labels(scored, [a, b]) == {"L0", "L1"}

    def test_empty_intersection_raises(self) -> None:
        a, b = self._entry(restrict=True), self._entry(restrict=True)
        scored = [self._scored(a, ["t0"]), self._scored(b, ["t1"])]
        with pytest.raises(ValueError, match="no target label is shared"):
            _resolve_shared_labels(scored, [a, b])


class TestResolveSharedEnhancerIds:
    @staticmethod
    def _scored(name: str, enhancer_ids: list[str]) -> SimpleNamespace:
        entry = SimpleNamespace(name=name, enhancer_id_column="Enhancer ID")
        table = pd.DataFrame({"Enhancer ID": enhancer_ids})
        return SimpleNamespace(entry=entry, table=table)

    def test_intersects_rows_retained_by_every_member(self) -> None:
        scored = [self._scored("a", ["e1", "e2"]), self._scored("b", ["e2", "e3"])]
        assert _resolve_shared_enhancer_ids(scored, "pair") == {"e2"}

    def test_single_member_keeps_its_rows(self) -> None:
        assert _resolve_shared_enhancer_ids([self._scored("a", ["e1", "e2"])], "solo") == {"e1", "e2"}

    def test_empty_intersection_names_cohort(self) -> None:
        scored = [self._scored("a", ["e1"]), self._scored("b", ["e2"])]
        with pytest.raises(ValueError, match=r"Cohort 'pair': no enhancer row.*\['a', 'b'\]"):
            _resolve_shared_enhancer_ids(scored, "pair")


# ---------------------------------------------------------------------------
# Cohort-scoped finalization through the real evaluator path (issue #345)
# ---------------------------------------------------------------------------

TRACKS = ["t0", "t1", "t2"]
MAPPING = {"L0": "t0", "L1": "t1", "L2": "t2"}
# Table T: enhancer -> true label. Model scores are keyed by enhancer ID so every
# expectation below can be derived by hand from these numbers.
TABLE_T = [("e1", "L0"), ("e2", "L1"), ("e3", "L2"), ("e4", "L0"), ("e5", "L1")]
SCORES_FULL = {
    "e1": [0.9, 0.1, 0.0],  # hit, rank 1
    "e2": [0.2, 0.7, 0.1],  # hit, rank 1
    "e3": [0.6, 0.3, 0.1],  # miss, rank 3
    "e4": [0.4, 0.5, 0.1],  # miss, rank 2
    "e5": [0.1, 0.8, 0.1],  # hit, rank 1
    "e6": [0.7, 0.2, 0.1],  # hit, rank 1 (table U only)
    "f1": [0.9, 0.1, 0.0],  # hit (table V only)
    "f2": [0.1, 0.2, 0.7],  # miss, rank 3 (table V only)
    "f3": [0.1, 0.2, 0.7],  # hit (table V only)
}
# Model lacking t1: scores over [t0, t2] for the rows it can map.
SCORES_NO_T1 = {"e1": [0.3, 0.6], "e3": [0.2, 0.9], "e4": [0.8, 0.1]}
# Model lacking t0 and t2: scores over [t1] only.
SCORES_ONLY_T1 = {"e2": [0.7], "e5": [0.8]}


class _TableScoreSource:
    """Deterministic ScoreSource keyed by enhancer ID; the only mocked boundary is model loading."""

    def __init__(self, track_names: list[str], scores_by_id: dict[str, list[float]]) -> None:
        self._track_names = track_names
        self._scores_by_id = scores_by_id

    @property
    def needs_sequence_input(self) -> bool:
        return True

    def track_names(self, species: str | None) -> list[str]:  # noqa: ARG002
        return list(self._track_names)

    def score(self, table: pd.DataFrame, entry: ValidatedEnhancerEntry, skipped: list) -> tuple:  # noqa: ARG002
        ids = table[entry.enhancer_id_column].tolist()
        return torch.tensor([self._scores_by_id[i] for i in ids], dtype=torch.float32), table

    def close(self) -> None:
        return None


SOURCES = {
    "m_full": _TableScoreSource(TRACKS, SCORES_FULL),
    "m_full_b": _TableScoreSource(TRACKS, SCORES_FULL),
    "m_no_t1": _TableScoreSource(["t0", "t2"], SCORES_NO_T1),
    "m_only_t1": _TableScoreSource(["t1"], SCORES_ONLY_T1),
    "m_t0_t1": _TableScoreSource(["t0", "t1"], {k: v[:2] for k, v in SCORES_FULL.items()}),
    # Integer enhancer IDs, as read back from a CSV whose ID column holds numbers.
    "m_int": _TableScoreSource(TRACKS, {1: SCORES_FULL["e1"], 2: SCORES_FULL["e2"], 3: SCORES_FULL["e3"]}),
}


def _write_table(path: Path, rows: list[tuple[object, str]]) -> str:
    pd.DataFrame({"Enhancer ID": [r[0] for r in rows], "Primary TCP": [r[1] for r in rows], "Sequence": "ACGT"}).to_csv(
        path, index=False
    )
    return str(path)


def _ve_entry(model: str, table: str, **overrides: object) -> dict:
    entry = {
        "entry_type": "validated_enhancer_eval",
        "model": model,
        "enhancer_table": table,
        "enhancer_id_column": "Enhancer ID",
        "target_column": "Primary TCP",
        "sequence_column": "Sequence",
        "target_to_track": dict(MAPPING),
        "topk": 2,
        "metrics": [
            "validated_enhancer_top1_accuracy",
            "validated_enhancer_topk_accuracy",
            "validated_enhancer_target_rank",
        ],
    }
    entry.update(overrides)
    return entry


def _run(entries: list[dict], tmp_path: Path):
    manifest = EvaluationManifest.from_config({"manifest": {"entries": entries}})
    cfg = OmegaConf.create({"seed": 0, "device": "cpu", "output_dir": str(tmp_path / "out")})
    with patch("regrex.evaluation.evaluator.build_score_source", side_effect=lambda ref, device: SOURCES[ref]):
        return _run_validated_enhancer_evaluation(manifest.validated_enhancer_entries, cfg)


def _metric(result, model: str, metric: str) -> float:
    summary = result.summary_table
    rows = summary[(summary["model"] == model) & (summary["metric"] == metric)]
    assert len(rows) == 1, rows
    return float(rows["value"].iloc[0])


def _ids(result, model: str) -> list[str]:
    per_row = result.per_row_table
    return per_row[per_row["model"] == model]["enhancer_id"].tolist()


def _accounting(result, model: str) -> tuple[int, int, int, int]:
    row = result.accounting_table.set_index("model").loc[model]
    return (
        int(row["n_input_rows"]),
        int(row["n_scored_rows"]),
        int(row["n_matched_rows"]),
        int(row["n_evaluated_rows"]),
    )


def _assert_accounting_reconciles(result) -> None:
    """Reported counts must equal the rows actually present in the per-row and skipped tables."""
    for _, row in result.accounting_table.iterrows():
        model = row["model"]
        n_per_row = int((result.per_row_table["model"] == model).sum())
        n_skipped = int((result.skipped_table["model"] == model).sum())
        assert row["n_evaluated_rows"] == n_per_row
        assert row["n_input_rows"] == n_per_row + n_skipped


class TestValidatedEnhancerCohorts:
    @pytest.fixture()
    def tables(self, tmp_path: Path) -> dict[str, str]:
        return {
            "T": _write_table(tmp_path / "t.csv", TABLE_T),
            "U": _write_table(tmp_path / "u.csv", [("e3", "L2"), ("e4", "L0"), ("e5", "L1"), ("e6", "L0")]),
            "V": _write_table(tmp_path / "v.csv", [("f1", "L0"), ("f2", "L1"), ("f3", "L2")]),
        }

    def test_disjoint_independent_entries_both_complete(self, tables: dict[str, str], tmp_path: Path) -> None:
        result = _run([_ve_entry("m_full", tables["T"]), _ve_entry("m_full_b", tables["V"])], tmp_path)

        assert _ids(result, "m_full") == ["e1", "e2", "e3", "e4", "e5"]
        assert _ids(result, "m_full_b") == ["f1", "f2", "f3"]
        assert _metric(result, "m_full", "validated_enhancer_top1_accuracy") == pytest.approx(3 / 5)
        assert _metric(result, "m_full_b", "validated_enhancer_top1_accuracy") == pytest.approx(2 / 3)
        assert result.skipped_table.empty
        assert result.per_row_table["cohort"].isna().all()
        assert _accounting(result, "m_full") == (5, 5, 5, 5)
        assert _accounting(result, "m_full_b") == (3, 3, 3, 3)
        _assert_accounting_reconciles(result)

    def test_partially_overlapping_independent_entries_keep_their_populations(
        self, tables: dict[str, str], tmp_path: Path
    ) -> None:
        result = _run([_ve_entry("m_full", tables["T"]), _ve_entry("m_full_b", tables["U"])], tmp_path)

        assert _ids(result, "m_full") == ["e1", "e2", "e3", "e4", "e5"]
        assert _ids(result, "m_full_b") == ["e3", "e4", "e5", "e6"]
        # Hand-derived: T hits e1, e2, e5 of 5; U hits e5, e6 of 4.
        assert _metric(result, "m_full", "validated_enhancer_top1_accuracy") == pytest.approx(3 / 5)
        assert _metric(result, "m_full_b", "validated_enhancer_top1_accuracy") == pytest.approx(2 / 4)
        assert "not_shared_enhancer" not in set(result.skipped_table["drop_reason"])
        _assert_accounting_reconciles(result)

    def test_restrict_to_shared_targets_is_per_entry_for_independent_jobs(
        self, tables: dict[str, str], tmp_path: Path
    ) -> None:
        # m_t0_t1 cannot predict L2, so with the flag it drops e3; the independent
        # full model must keep its L2 row instead of inheriting that restriction.
        result = _run(
            [
                _ve_entry("m_full", tables["T"], restrict_to_shared_targets=True),
                _ve_entry("m_t0_t1", tables["T"], restrict_to_shared_targets=True),
            ],
            tmp_path,
        )

        assert _ids(result, "m_full") == ["e1", "e2", "e3", "e4", "e5"]
        assert _ids(result, "m_t0_t1") == ["e1", "e2", "e4", "e5"]
        skipped = result.skipped_table
        assert skipped[["model", "enhancer_id", "drop_reason"]].values.tolist() == [
            ["m_t0_t1", "e3", "not_shared_target"]
        ]
        # Full model still ranks against all three tracks: e4's target t0 loses to t1 -> 3/5.
        assert _metric(result, "m_full", "validated_enhancer_top1_accuracy") == pytest.approx(3 / 5)
        # Two-track model on e1, e2, e4, e5: hits e1, e2, e5 -> 3/4.
        assert _metric(result, "m_t0_t1", "validated_enhancer_top1_accuracy") == pytest.approx(3 / 4)
        _assert_accounting_reconciles(result)

    def test_matched_cohort_uses_its_intersection_and_leaves_independent_entry_alone(
        self, tables: dict[str, str], tmp_path: Path
    ) -> None:
        no_t1_mapping = {"L0": "t0", "L1": None, "L2": "t2"}
        result = _run(
            [
                _ve_entry("m_full", tables["T"], cohort="pair"),
                _ve_entry("m_no_t1", tables["T"], cohort="pair", target_to_track=no_t1_mapping),
                _ve_entry("m_full_b", tables["T"]),
            ],
            tmp_path,
        )

        # m_no_t1 maps L1 to nothing, so e2/e5 are unmapped and the cohort shares {e1, e3, e4}.
        assert _ids(result, "m_full") == ["e1", "e3", "e4"]
        assert _ids(result, "m_no_t1") == ["e1", "e3", "e4"]
        assert _ids(result, "m_full_b") == ["e1", "e2", "e3", "e4", "e5"]

        # Hand-derived on {e1, e3, e4} with three tracks: hits e1 only; ranks 1, 3, 2.
        assert _metric(result, "m_full", "validated_enhancer_top1_accuracy") == pytest.approx(1 / 3)
        assert _metric(result, "m_full", "validated_enhancer_topk_accuracy") == pytest.approx(2 / 3)
        assert _metric(result, "m_full", "validated_enhancer_target_rank_mean") == pytest.approx((1.0 + 0.0 + 0.5) / 3)
        # m_no_t1 over [t0, t2]: e1 misses (rank 2), e3 and e4 hit.
        assert _metric(result, "m_no_t1", "validated_enhancer_top1_accuracy") == pytest.approx(2 / 3)
        assert _metric(result, "m_no_t1", "validated_enhancer_target_rank_mean") == pytest.approx((0.0 + 1.0 + 1.0) / 3)
        # Independent third entry: the full five-row population, as in a single-entry run.
        assert _metric(result, "m_full_b", "validated_enhancer_top1_accuracy") == pytest.approx(3 / 5)
        assert _metric(result, "m_full_b", "validated_enhancer_target_rank_mean") == pytest.approx(3.5 / 5)

        skipped = result.skipped_table
        dropped_full = skipped[skipped["model"] == "m_full"]
        assert sorted(dropped_full["enhancer_id"]) == ["e2", "e5"]
        assert set(dropped_full["drop_reason"]) == {"not_shared_enhancer"}
        dropped_no_t1 = skipped[skipped["model"] == "m_no_t1"]
        assert sorted(dropped_no_t1["enhancer_id"]) == ["e2", "e5"]
        assert set(dropped_no_t1["drop_reason"]) == {"unmapped_target"}
        assert skipped[skipped["model"] == "m_full_b"].empty

        assert _accounting(result, "m_full") == (5, 5, 3, 3)
        assert _accounting(result, "m_no_t1") == (5, 3, 3, 3)
        assert _accounting(result, "m_full_b") == (5, 5, 5, 5)
        _assert_accounting_reconciles(result)
        cohort_by_model = result.accounting_table.set_index("model")["cohort"]
        assert cohort_by_model["m_full"] == "pair"
        assert cohort_by_model["m_no_t1"] == "pair"
        assert pd.isna(cohort_by_model["m_full_b"])

    def test_single_entry_equals_its_rows_in_a_multi_entry_run(self, tables: dict[str, str], tmp_path: Path) -> None:
        alone = _run([_ve_entry("m_full_b", tables["T"])], tmp_path / "alone")
        together = _run(
            [
                _ve_entry("m_full", tables["T"], cohort="pair"),
                _ve_entry("m_no_t1", tables["T"], cohort="pair", target_to_track={"L0": "t0", "L1": None, "L2": "t2"}),
                _ve_entry("m_full_b", tables["T"]),
            ],
            tmp_path / "together",
        )
        for frame in ("summary_table", "per_row_table", "skipped_table", "accounting_table"):
            combined = getattr(together, frame)
            pd.testing.assert_frame_equal(
                combined[combined["model"] == "m_full_b"].reset_index(drop=True), getattr(alone, frame)
            )

    def test_entry_order_does_not_change_cohorts_or_metrics(self, tables: dict[str, str], tmp_path: Path) -> None:
        entries = [
            _ve_entry("m_full", tables["T"], cohort="pair"),
            _ve_entry("m_no_t1", tables["T"], cohort="pair", target_to_track={"L0": "t0", "L1": None, "L2": "t2"}),
            _ve_entry("m_full_b", tables["T"]),
        ]
        forward = _run(entries, tmp_path / "fwd")
        backward = _run(entries[::-1], tmp_path / "bwd")

        def _sorted(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
            return frame.sort_values(keys).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            _sorted(forward.summary_table, ["model", "metric"]), _sorted(backward.summary_table, ["model", "metric"])
        )
        pd.testing.assert_frame_equal(
            _sorted(forward.per_row_table, ["model", "enhancer_id"]),
            _sorted(backward.per_row_table, ["model", "enhancer_id"]),
        )
        pd.testing.assert_frame_equal(
            _sorted(forward.skipped_table, ["model", "enhancer_id"]),
            _sorted(backward.skipped_table, ["model", "enhancer_id"]),
        )
        pd.testing.assert_frame_equal(
            _sorted(forward.accounting_table, ["model"]), _sorted(backward.accounting_table, ["model"])
        )
        # Output rows follow manifest order.
        assert forward.accounting_table["model"].tolist() == ["m_full", "m_no_t1", "m_full_b"]
        assert backward.accounting_table["model"].tolist() == ["m_full_b", "m_no_t1", "m_full"]

    def test_empty_cohort_intersection_fails_naming_the_cohort(self, tables: dict[str, str], tmp_path: Path) -> None:
        entries = [
            _ve_entry("m_no_t1", tables["T"], cohort="pair", target_to_track={"L0": "t0", "L1": None, "L2": "t2"}),
            _ve_entry("m_only_t1", tables["T"], cohort="pair", target_to_track={"L0": None, "L1": "t1", "L2": None}),
        ]
        with pytest.raises(ValueError, match=r"Cohort 'pair': no enhancer row was retained by every member"):
            _run(entries, tmp_path)

    def test_duplicate_enhancer_id_fails_in_cohort_but_not_for_independent_entry(self, tmp_path: Path) -> None:
        table = _write_table(tmp_path / "dup.csv", [*TABLE_T, ("e1", "L0")])

        independent = _run([_ve_entry("m_full", table)], tmp_path / "independent")
        assert _ids(independent, "m_full") == ["e1", "e2", "e3", "e4", "e5", "e1"]

        with pytest.raises(
            ValueError,
            match=r"Cohort 'pair': enhancer table .*dup\.csv repeats 1 'Enhancer ID' value\(s\) \(\['e1'\]\)",
        ):
            _run([_ve_entry("m_full", table, cohort="pair"), _ve_entry("m_full_b", table, cohort="pair")], tmp_path)

    def test_ambiguous_id_hidden_by_member_filters_is_rejected_before_any_model_loads(self, tmp_path: Path) -> None:
        # Two different input rows share ID e1 and each member's species filter keeps one of
        # them. Per-member uniqueness would match them as the same enhancer; the input table
        # is checked instead, before any model is built.
        table = tmp_path / "species.csv"
        pd.DataFrame(
            {
                "Enhancer ID": ["e1", "e1", "e2"],
                "Primary TCP": ["L0", "L1", "L2"],
                "Species": ["human", "mouse", "human"],
                "Sequence": "ACGT",
            }
        ).to_csv(table, index=False)
        entries = [
            _ve_entry("m_full", str(table), cohort="pair", species_filter=["human"]),
            _ve_entry("m_full_b", str(table), cohort="pair", species_filter=["mouse"]),
        ]
        manifest = EvaluationManifest.from_config({"manifest": {"entries": entries}})
        cfg = OmegaConf.create({"seed": 0, "device": "cpu", "output_dir": str(tmp_path / "out")})
        with (
            patch("regrex.evaluation.evaluator.build_score_source") as build_source,
            pytest.raises(ValueError, match=r"Cohort 'pair': enhancer table .*species\.csv repeats 1 'Enhancer ID'"),
        ):
            _run_validated_enhancer_evaluation(manifest.validated_enhancer_entries, cfg)
        build_source.assert_not_called()

    def test_two_cohorts_are_matched_separately(self, tables: dict[str, str], tmp_path: Path) -> None:
        # Cohort "a" shrinks to the rows both members keep; cohort "b" on a disjoint table is
        # untouched by it (an all-cohort intersection would be empty and fail).
        entries = [
            _ve_entry("m_full", tables["T"], cohort="a"),
            _ve_entry("m_no_t1", tables["T"], cohort="a", target_to_track={"L0": "t0", "L1": None, "L2": "t2"}),
            _ve_entry("m_full", tables["V"], name="full_on_v", cohort="b"),
            _ve_entry("m_full_b", tables["V"], name="full_b_on_v", cohort="b"),
        ]
        result = _run(entries, tmp_path)
        assert _ids(result, "m_full") == ["e1", "e3", "e4"]
        assert _ids(result, "m_no_t1") == ["e1", "e3", "e4"]
        assert _ids(result, "full_on_v") == ["f1", "f2", "f3"]
        assert _ids(result, "full_b_on_v") == ["f1", "f2", "f3"]
        assert _accounting(result, "m_full") == (5, 5, 3, 3)
        assert _accounting(result, "m_no_t1") == (5, 3, 3, 3)
        assert _accounting(result, "full_on_v") == (3, 3, 3, 3)
        assert _accounting(result, "full_b_on_v") == (3, 3, 3, 3)
        cohorts = result.accounting_table.set_index("model")["cohort"].to_dict()
        assert cohorts == {"m_full": "a", "m_no_t1": "a", "full_on_v": "b", "full_b_on_v": "b"}
        _assert_accounting_reconciles(result)

    def test_mixed_id_types_across_independent_entries_write_through_the_reporter(
        self, tables: dict[str, str], tmp_path: Path
    ) -> None:
        int_table = _write_table(tmp_path / "int.csv", [(1, "L0"), (2, "L1"), (3, "L2")])
        result = _run([_ve_entry("m_int", int_table), _ve_entry("m_full", tables["T"])], tmp_path)
        assert _accounting(result, "m_int") == (3, 3, 3, 3)

        report_dir = tmp_path / "report"
        write_validated_enhancer_summary(result, report_dir)
        per_row = pd.read_parquet(report_dir / "validated_enhancers__per_row.parquet")
        assert per_row["enhancer_id"].tolist() == ["1", "2", "3", "e1", "e2", "e3", "e4", "e5"]
        for name in ("summary", "skipped", "row_accounting"):
            assert (report_dir / f"validated_enhancers__{name}.parquet").exists()

    def test_single_entry_without_summary_metrics_still_reports_rows(
        self, tables: dict[str, str], tmp_path: Path
    ) -> None:
        result = _run([_ve_entry("m_full", tables["T"], metrics=[])], tmp_path)
        assert result.summary_table.empty
        assert result.summary_table.columns.tolist() == ["model", "cohort", "entry_type", "metric", "value"]
        assert _ids(result, "m_full") == ["e1", "e2", "e3", "e4", "e5"]
        assert _accounting(result, "m_full") == (5, 5, 5, 5)


# ---------------------------------------------------------------------------
# Comparison figures are partitioned by declared cohort (T60)
# ---------------------------------------------------------------------------

NO_T1_MAPPING = {"L0": "t0", "L1": None, "L2": "t2"}
CLASS_BY_ID = {
    **dict.fromkeys(("e1", "e3", "e5", "f1", "f3"), "On_Target"),
    **dict.fromkeys(("e2", "e4", "e6", "f2"), "Off_Target"),
}


def _write_class_table(path: Path, rows: list[tuple[str, str]]) -> str:
    pd.DataFrame(
        {
            "Enhancer ID": [r[0] for r in rows],
            "Primary TCP": [r[1] for r in rows],
            "Class": [CLASS_BY_ID[r[0]] for r in rows],
            "Sequence": "ACGT",
        }
    ).to_csv(path, index=False)
    return str(path)


class TestCohortComparisonReporting:
    """Two cohorts (model ``m_full`` in both) plus one independent entry, through evaluator and reporter."""

    @pytest.fixture()
    def entries(self, tmp_path: Path) -> dict[str, dict]:
        t = _write_class_table(tmp_path / "t.csv", TABLE_T)
        u = _write_class_table(tmp_path / "u.csv", [("e3", "L2"), ("e4", "L0"), ("e5", "L1"), ("e6", "L0")])
        v = _write_class_table(tmp_path / "v.csv", [("f1", "L0"), ("f2", "L1"), ("f3", "L2")])
        cls = {"class_column": "Class"}
        return {
            "c1/m_full": _ve_entry("m_full", t, name="c1/m_full", cohort="c1", **cls),
            "m_no_t1": _ve_entry("m_no_t1", t, cohort="c1", target_to_track=dict(NO_T1_MAPPING), **cls),
            "c2/m_full": _ve_entry("m_full", u, name="c2/m_full", cohort="c2", **cls),
            "m_full_b": _ve_entry("m_full_b", u, cohort="c2", **cls),
            "solo": _ve_entry("m_full_b", v, name="solo", **cls),
        }

    @staticmethod
    def _comparison_calls(result, report_dir: Path, titles: dict[str, object] | None = None) -> dict[str, pd.DataFrame]:
        """Run the reporter with both comparison plots replaced by recorders: {relative path: rows passed}."""
        from regrex.evaluation import plots

        calls: dict[str, pd.DataFrame] = {}

        def record(per_row: pd.DataFrame, out: Path, *args: object, **kwargs: object) -> None:
            key = out.relative_to(report_dir).as_posix()
            assert key not in calls, f"{key} drawn twice"
            assert not args, args
            calls[key] = per_row.reset_index(drop=True).copy()
            if titles is not None:
                titles[key] = kwargs.get("title_prefix")

        with (
            patch.object(plots, "plot_accuracy_per_celltype_by_model", side_effect=record),
            patch.object(plots, "plot_roc_overall", side_effect=record),
        ):
            write_validated_enhancer_summary(result, report_dir)
        return calls

    @staticmethod
    def _rows(per_row: pd.DataFrame) -> list[tuple[str, str]]:
        return sorted(zip(per_row["model"], per_row["enhancer_id"], strict=True))

    def test_each_comparison_receives_exactly_one_cohort(self, entries: dict[str, dict], tmp_path: Path) -> None:
        result = _run(list(entries.values()), tmp_path)
        titles: dict[str, object] = {}
        calls = self._comparison_calls(result, tmp_path / "report", titles)

        acc, roc = "accuracy_per_celltype_by_model.png", "roc_overall.png"
        assert sorted(calls) == sorted(
            [f"plots/_cohorts/c1/{acc}", f"plots/_cohorts/c1/{roc}", f"plots/_cohorts/c2/{acc}"]
            + [f"plots/_cohorts/c2/{roc}", f"plots/solo/{acc}"]
        )
        # c1 shares e1/e3/e4 (m_no_t1 cannot map L1); c2 shares all of table U; solo keeps table V.
        c1 = [(m, e) for m in ("c1/m_full", "m_no_t1") for e in ("e1", "e3", "e4")]
        c2 = [(m, e) for m in ("c2/m_full", "m_full_b") for e in ("e3", "e4", "e5", "e6")]
        for name in (acc, roc):
            assert self._rows(calls[f"plots/_cohorts/c1/{name}"]) == c1
            assert self._rows(calls[f"plots/_cohorts/c2/{name}"]) == c2
        assert self._rows(calls[f"plots/solo/{acc}"]) == [("solo", "f1"), ("solo", "f2"), ("solo", "f3")]
        # Each figure names what it shows, since legends carry only short model labels.
        assert titles == {
            **{f"plots/_cohorts/{c}/{n}": f"Cohort '{c}'" for c in ("c1", "c2") for n in (acc, roc)},
            f"plots/solo/{acc}": "Independent entry 'solo'",
        }
        # The rows passed are the combined table's rows, unchanged; the combined tables keep every entry.
        assert len(result.per_row_table) == len(c1) + len(c2) + 3
        assert sorted(result.accounting_table["model"]) == sorted(entries)

    def test_adding_an_independent_entry_leaves_cohort_inputs_unchanged(
        self, entries: dict[str, dict], tmp_path: Path
    ) -> None:
        cohorts_only = [entry for name, entry in entries.items() if name != "solo"]
        without = self._comparison_calls(_run(cohorts_only, tmp_path / "a"), tmp_path / "a" / "report")
        with_solo = self._comparison_calls(_run(list(entries.values()), tmp_path / "b"), tmp_path / "b" / "report")

        assert sorted(with_solo) == sorted([*without, "plots/solo/accuracy_per_celltype_by_model.png"])
        for key, rows in without.items():
            pd.testing.assert_frame_equal(with_solo[key], rows)

    def test_rendered_layout_has_distinct_paths_and_no_cross_cohort_figure(
        self, entries: dict[str, dict], tmp_path: Path
    ) -> None:
        result = _run(list(entries.values()), tmp_path)
        out = tmp_path / "out"  # the evaluator's output_dir: per-entry and comparison figures share it
        write_validated_enhancer_summary(result, out)
        plots_dir = out / "plots"

        # m_full runs in both cohorts; its two entries keep separate per-entry directories.
        assert sorted(p.name for p in plots_dir.iterdir()) == sorted(
            ["_cohorts", "c1_m_full", "c2_m_full", "m_full_b", "m_no_t1", "solo"]
        )
        assert not list(plots_dir.glob("*.png")), "no top-level figure mixes cohorts"
        for cohort in ("c1", "c2"):
            assert sorted(p.name for p in (plots_dir / "_cohorts" / cohort).iterdir()) == [
                "accuracy_per_celltype_by_model.png",
                "roc_overall.png",
            ]
        assert (plots_dir / "solo" / "accuracy_per_celltype_by_model.png").stat().st_size > 0
        for entry_dir in ("c1_m_full", "c2_m_full", "m_full_b", "m_no_t1"):
            assert (plots_dir / entry_dir / "roc_overall.png").exists()
            assert not (plots_dir / entry_dir / "accuracy_per_celltype_by_model.png").exists()

    @staticmethod
    def _rendered(result, out: Path) -> dict[str, Figure]:
        """Run the real reporter and keep every figure it saves: {path relative to ``out``: figure}."""
        figures: dict[str, Figure] = {}
        save = Figure.savefig

        def capture(fig: Figure, fname: object, *args: object, **kwargs: object) -> None:
            key = Path(str(fname)).relative_to(out).as_posix()
            assert key not in figures, f"{key} drawn twice"
            figures[key] = fig
            save(fig, fname, *args, **kwargs)

        with patch.object(Figure, "savefig", capture):
            write_validated_enhancer_summary(result, out)
        return figures

    @staticmethod
    def _title(fig: Figure) -> str:
        """The figure's title, whichever side it is drawn on (bar charts title on the left)."""
        ax = fig.axes[0]
        (title,) = [t for t in (ax.get_title(loc=side) for side in ("left", "center", "right")) if t]
        return title

    @staticmethod
    def _assert_text_inside(fig: Figure) -> None:
        """Every visible text (titles, legend, ticks) lies inside the saved canvas (saved at 300 dpi)."""
        fig.set_dpi(300)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
        assert texts
        for text in texts:
            box = text.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= fig.bbox.width, f"{text.get_text()!r} runs off the figure"
            assert box.y0 >= 0 and box.y1 <= fig.bbox.height, f"{text.get_text()!r} runs off the figure"

    @staticmethod
    def _bars(fig: Figure) -> dict[str, list[float]]:
        ax = fig.axes[0]
        return {str(c.get_label()): [p.get_height() for p in c.patches] for c in ax.containers}

    @staticmethod
    def _roc_lines(fig: Figure) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        lines = [line for line in fig.axes[0].get_lines() if line.get_label() != "chance"]
        return {str(line.get_label()): (line.get_xdata(), line.get_ydata()) for line in lines}

    def test_rendered_figures_show_each_cohort_s_own_values(self, entries: dict[str, dict], tmp_path: Path) -> None:
        from sklearn.metrics import roc_curve

        result = _run(list(entries.values()), tmp_path)
        out = tmp_path / "out"
        figures = self._rendered(result, out)

        acc, roc = "accuracy_per_celltype_by_model.png", "roc_overall.png"
        assert sorted(figures) == sorted(
            [f"plots/_cohorts/{c}/{n}" for c in ("c1", "c2") for n in (acc, roc)] + [f"plots/solo/{acc}"]
        )
        for fig in figures.values():
            self._assert_text_inside(fig)

        # Hand-derived from SCORES_FULL / SCORES_NO_T1 on each cohort's matched rows; groups are L0, L1, L2.
        # c1 rows e1 (L0), e3 (L2), e4 (L0): m_full hits e1 only; m_no_t1 hits e3 and e4.
        c1 = figures[f"plots/_cohorts/c1/{acc}"]
        assert self._title(c1) == "Cohort 'c1'\nPer cell type top-1 accuracy by model (2 models)"
        np.testing.assert_allclose(self._bars(c1)["m_full"], [0.5, 0.0])
        np.testing.assert_allclose(self._bars(c1)["m_no_t1"], [0.5, 1.0])
        assert [t.get_text() for t in c1.axes[0].get_xticklabels()] == ["L0\n(n=2)", "L2\n(n=1)"]
        # c2 rows e3 (L2), e4 (L0), e5 (L1), e6 (L0): both members score SCORES_FULL, hitting e5 and e6.
        c2 = figures[f"plots/_cohorts/c2/{acc}"]
        assert self._title(c2) == "Cohort 'c2'\nPer cell type top-1 accuracy by model (2 models)"
        assert self._bars(c2) == {"m_full": [0.5, 1.0, 0.0], "m_full_b": [0.5, 1.0, 0.0]}
        # solo rows f1 (L0, hit), f2 (L1, miss), f3 (L2, hit).
        solo = figures[f"plots/solo/{acc}"]
        assert self._title(solo) == "Independent entry 'solo'\nPer cell type top-1 accuracy by model (1 model)"
        assert self._bars(solo) == {"solo": [1.0, 0.0, 1.0]}

        # ROC: is_positive from CLASS_BY_ID, score = the model's score on the row's target track.
        expected_roc = {
            "c1": {"m_full": ([1, 1, 0], [0.9, 0.1, 0.4]), "m_no_t1": ([1, 1, 0], [0.3, 0.9, 0.8])},
            "c2": {name: ([1, 0, 1, 0], [0.1, 0.4, 0.8, 0.7]) for name in ("m_full", "m_full_b")},
        }
        for cohort, curves in expected_roc.items():
            fig = figures[f"plots/_cohorts/{cohort}/{roc}"]
            assert self._title(fig) == f"Cohort '{cohort}'\nOverall ROC by model (2 models)"
            drawn = self._roc_lines(fig)
            assert sorted(drawn) == sorted(f"{name} (n={len(y)}) (AUC = 0.50)" for name, (y, _) in curves.items())
            for name, (y, score) in curves.items():
                fpr, tpr, _ = roc_curve(y, score)
                (x_drawn, y_drawn) = drawn[f"{name} (n={len(y)}) (AUC = 0.50)"]
                np.testing.assert_allclose(x_drawn, fpr)
                np.testing.assert_allclose(y_drawn, tpr)

    def test_rerun_removes_comparison_figures_it_no_longer_draws(
        self, entries: dict[str, dict], tmp_path: Path
    ) -> None:
        out = tmp_path / "out"  # _run's output_dir; both runs write here
        write_validated_enhancer_summary(_run(list(entries.values()), tmp_path), out)
        plots_dir = out / "plots"
        assert (plots_dir / "_cohorts" / "c2" / "roc_overall.png").exists()
        assert (plots_dir / "solo" / "accuracy_per_celltype_by_model.png").exists()
        (plots_dir / "roc_overall.png").write_bytes(b"figure from an older layout")
        (plots_dir / "_cohorts" / "old").mkdir()
        (plots_dir / "_cohorts" / "old" / "notes.txt").write_text("user file")

        # c1 keeps one member; c2 is gone; m_no_t1 becomes independent; solo joins a new cohort c3.
        no_t1 = {k: v for k, v in entries["m_no_t1"].items() if k != "cohort"}
        rerun = [entries["c1/m_full"], no_t1, {**entries["solo"], "cohort": "c3"}]
        write_validated_enhancer_summary(_run(rerun, tmp_path), out)

        cohorts = plots_dir / "_cohorts"
        assert sorted(p.name for p in cohorts.iterdir()) == ["c1", "c3", "old"]
        for cohort in ("c1", "c3"):  # one member each: accuracy only, no stale two-member ROC
            assert [p.name for p in (cohorts / cohort).iterdir()] == ["accuracy_per_celltype_by_model.png"]
        assert [p.name for p in (cohorts / "old").iterdir()] == ["notes.txt"]
        assert not list(plots_dir.glob("*.png"))
        assert not (plots_dir / "solo" / "accuracy_per_celltype_by_model.png").exists()
        assert (plots_dir / "m_no_t1" / "accuracy_per_celltype_by_model.png").exists()

    def test_user_supplied_names_render_literally_and_distinctly(self, tmp_path: Path) -> None:
        t = _write_class_table(tmp_path / "t.csv", TABLE_T)
        u = _write_class_table(tmp_path / "u.csv", [("e3", "L2"), ("e4", "L0"), ("e5", "L1"), ("e6", "L0")])
        v = _write_class_table(tmp_path / "v.csv", [("f1", "L0"), ("f2", "L1"), ("f3", "L2")])
        cls = {"class_column": "Class"}
        deep = "/".join(f"experiment_{i:02d}_with_a_rather_long_directory_name" for i in range(6))
        checkpoint = "/checkpoints/2026-11-06/regrex-borzoi-finetune-motor-cortex/epoch=12.ckpt"
        clashing_labels = ["/foo.ckpt", "foo", "foo.ckpt", "dir/foo.ckpt_"]
        manifest_entries = [
            *(_ve_entry("m_full", t, name=name, cohort="lab $1_2_3$", **cls) for name in clashing_labels),
            *(
                _ve_entry("m_full_b", u, name=f"/{deep}/{run}/shared/best.ckpt", cohort="deep", **cls)
                for run in ("run_a", "run_b")
            ),
            _ve_entry("m_full_b", v, name=checkpoint, **cls),
        ]
        result = _run(manifest_entries, tmp_path)
        out = tmp_path / "out"
        figures = self._rendered(result, out)

        acc = "accuracy_per_celltype_by_model.png"
        assert sorted(figures) == sorted(
            [f"plots/_cohorts/lab_1_2_3/{acc}", "plots/_cohorts/lab_1_2_3/roc_overall.png"]
            + [f"plots/_cohorts/deep/{acc}", "plots/_cohorts/deep/roc_overall.png", f"plots/epoch_12/{acc}"]
        )
        assert max(len(p.name) for p in (out / "plots").rglob("*") if p.is_dir()) <= 100
        for fig in figures.values():
            assert not is_math_text(self._title(fig))
            self._assert_text_inside(fig)
        lab = figures[f"plots/_cohorts/lab_1_2_3/{acc}"]
        assert self._title(lab).startswith("Cohort 'lab \\$1_2_3\\$'\n")
        assert sorted(self._bars(lab)) == ["/foo.ckpt", "dir/foo.ckpt", "foo", "foo.ckpt"]
        title = self._title(figures[f"plots/epoch_12/{acc}"])
        assert self._unwrapped_prefix(title) == f"Independent entry '{checkpoint}'".replace(" ", "")

    @staticmethod
    def _unwrapped_prefix(title: str) -> str:
        """The title's prefix lines joined back together, spaces dropped (a wrap may consume one)."""
        return "".join(title.split("\n")[:-1]).replace(" ", "")

    def test_titles_fit_names_of_any_drawn_width(self, tmp_path: Path) -> None:
        t = _write_class_table(tmp_path / "t.csv", TABLE_T)
        v = _write_class_table(tmp_path / "v.csv", [("f1", "L0"), ("f2", "L1"), ("f3", "L2")])
        cls = {"class_column": "Class"}
        wide = "W" * 40  # 40 characters, but far wider when drawn than 40 average glyphs
        deep = "/" + "/".join(f"level_{i:02d}_directory" for i in range(30)) + "/best.ckpt"
        manifest_entries = [
            _ve_entry("m_full", t, cohort=wide, **cls),
            _ve_entry("m_no_t1", t, cohort=wide, target_to_track=dict(NO_T1_MAPPING), **cls),
            _ve_entry("m_full_b", v, name=deep, **cls),
        ]
        figures = self._rendered(_run(manifest_entries, tmp_path), tmp_path / "out")

        acc = "accuracy_per_celltype_by_model.png"
        assert sorted(figures) == sorted(
            [f"plots/_cohorts/{wide}/{acc}", f"plots/_cohorts/{wide}/roc_overall.png", f"plots/best/{acc}"]
        )
        for fig in figures.values():
            self._assert_text_inside(fig)  # horizontally and vertically
        for name in (acc, "roc_overall.png"):
            assert self._unwrapped_prefix(self._title(figures[f"plots/_cohorts/{wide}/{name}"])) == f"Cohort'{wide}'"
        deep_title = self._title(figures[f"plots/best/{acc}"])
        assert self._unwrapped_prefix(deep_title) == f"Independent entry '{deep}'".replace(" ", "")
        assert len(deep_title.split("\n")) > 5, "the deep path wraps over several lines"

    def test_rerun_removes_independent_charts_of_removed_and_renamed_entries(self, tmp_path: Path) -> None:
        v = _write_class_table(tmp_path / "v.csv", [("f1", "L0"), ("f2", "L1"), ("f3", "L2")])
        cls = {"class_column": "Class"}
        out = tmp_path / "out"  # _run's output_dir; both runs write here
        plots_dir = out / "plots"

        def charts() -> list[str]:
            return sorted(p.parent.name for p in plots_dir.glob("*/accuracy_per_celltype_by_model.png"))

        first = [_ve_entry("m_full", v, name="a/foo.ckpt", **cls), _ve_entry("m_full_b", v, name="gone", **cls)]
        write_validated_enhancer_summary(_run(first, tmp_path), out)
        assert charts() == ["foo", "gone"]

        # "gone" is dropped; "b/foo.ckpt" collides with "a/foo.ckpt", which moves from plots/foo/ to plots/a_foo/.
        second = [_ve_entry("m_full", v, name="a/foo.ckpt", **cls), _ve_entry("m_full_b", v, name="b/foo.ckpt", **cls)]
        write_validated_enhancer_summary(_run(second, tmp_path), out)
        assert charts() == ["a_foo", "b_foo"]
        # The evaluator's own per-entry figures in the old directories are not reporter output and stay.
        assert (plots_dir / "foo" / "roc_overall.png").exists()

    def test_cleanup_and_drawing_stay_inside_the_output_tree(self, entries: dict[str, dict], tmp_path: Path) -> None:
        other = tmp_path / "other_experiment" / "plots"
        (other / "_cohorts" / "c9").mkdir(parents=True)
        (other / "x").mkdir()
        foreign = [
            other / "_cohorts" / "c9" / "roc_overall.png",
            other / "x" / "accuracy_per_celltype_by_model.png",
            other / "roc_overall.png",
        ]
        for path in foreign:
            path.write_bytes(b"other experiment")
        result = _run(list(entries.values()), tmp_path)
        out = tmp_path / "out"
        plots_dir = out / "plots"
        (plots_dir / "_cohorts").mkdir()
        (plots_dir / "_cohorts" / "c9").symlink_to(other / "_cohorts" / "c9", target_is_directory=True)
        (plots_dir / "linked_entry").symlink_to(other / "x", target_is_directory=True)
        (plots_dir / "roc_overall.png").symlink_to(other / "roc_overall.png")

        write_validated_enhancer_summary(result, out)
        assert all(path.read_bytes() == b"other experiment" for path in foreign)
        assert (plots_dir / "_cohorts" / "c1" / "roc_overall.png").is_file()

        # A cohort directory this run draws into must not be a link either: refuse before drawing anything.
        shutil.rmtree(plots_dir / "_cohorts" / "c1")
        (plots_dir / "_cohorts" / "c1").symlink_to(other / "_cohorts" / "c9", target_is_directory=True)
        with pytest.raises(ValueError, match=r"Refusing to write comparison figures through the symlink .*c1"):
            write_validated_enhancer_summary(result, out)
        assert all(path.read_bytes() == b"other experiment" for path in foreign)
        assert sorted(p.name for p in (other / "_cohorts" / "c9").iterdir()) == ["roc_overall.png"]
        assert not (plots_dir / "_cohorts" / "c2").exists(), "nothing is drawn after a refusal"
        assert (out / "validated_enhancers__summary.csv").exists()

    @pytest.mark.parametrize(
        "link",
        [
            "_cohorts/c1/accuracy_per_celltype_by_model.png",
            "_cohorts/c1/roc_overall.png",
            "solo/accuracy_per_celltype_by_model.png",
        ],
    )
    def test_symlinked_figure_file_is_refused_before_drawing(
        self, link: str, entries: dict[str, dict], tmp_path: Path
    ) -> None:
        foreign = tmp_path / "other_experiment" / "figure.png"
        foreign.parent.mkdir()
        foreign.write_bytes(b"other experiment")
        result = _run(list(entries.values()), tmp_path)
        out = tmp_path / "fresh"
        (out / "plots" / link).parent.mkdir(parents=True)
        (out / "plots" / link).symlink_to(foreign)

        with pytest.raises(ValueError, match=rf"Refusing to write comparison figures through the symlink .*{link}"):
            write_validated_enhancer_summary(result, out)
        assert foreign.read_bytes() == b"other experiment"
        assert [p for p in (out / "plots").rglob("*.png") if not p.is_symlink()] == [], "nothing is drawn"
        assert (out / "validated_enhancers__summary.csv").exists()

    def test_symlinked_plots_directory_is_refused_before_drawing(
        self, entries: dict[str, dict], tmp_path: Path
    ) -> None:
        other = tmp_path / "other_experiment" / "plots"
        (other / "_cohorts" / "c1").mkdir(parents=True)
        foreign = other / "_cohorts" / "c1" / "roc_overall.png"
        foreign.write_bytes(b"other experiment")
        result = _run(list(entries.values()), tmp_path)
        out = tmp_path / "fresh"
        out.mkdir()
        (out / "plots").symlink_to(other, target_is_directory=True)

        with pytest.raises(
            ValueError, match=r"Refusing to write comparison figures through the symlink .*fresh/plots:"
        ):
            write_validated_enhancer_summary(result, out)
        assert foreign.read_bytes() == b"other experiment"
        assert sorted(p.relative_to(other).as_posix() for p in other.rglob("*")) == [
            "_cohorts",
            "_cohorts/c1",
            "_cohorts/c1/roc_overall.png",
        ]
        assert (out / "validated_enhancers__summary.csv").exists()

    def test_cohort_names_sharing_a_plot_directory_fail_at_manifest_load(self, entries: dict[str, dict]) -> None:
        clashing = [
            {**entries["c1/m_full"], "cohort": "pair A"},
            {**entries["m_no_t1"], "cohort": "pair_a"},
        ]
        with pytest.raises(ValueError, match=r"Cohorts \[\['pair A', 'pair_a'\]\] would share one comparison plot"):
            EvaluationManifest.from_config({"manifest": {"entries": clashing}})
