"""Tests for the evaluator orchestration logic.

Tests use synthetic data and a mock model to verify the evaluation pipeline
produces a tidy DataFrame with expected columns and finite values.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.evaluation.evaluator import (
    EvaluationResults,
    _compute_metrics_for_bundle,
    _resolve_data_config,
    _resolve_shared_enhancer_ids,
    _resolve_shared_labels,
    run_evaluation,
)
from regrex.evaluation.manifest import EvaluationManifest, ValidatedEnhancerEntry
from regrex.evaluation.predictor import PredBundle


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

    def test_single_source_keeps_all_rows(self) -> None:
        assert _resolve_shared_enhancer_ids([self._scored("a", ["e1", "e2"])]) is None

    def test_intersects_rows_retained_by_every_source(self) -> None:
        scored = [self._scored("a", ["e1", "e2"]), self._scored("b", ["e2", "e3"])]
        assert _resolve_shared_enhancer_ids(scored) == {"e2"}

    def test_empty_intersection_raises(self) -> None:
        scored = [self._scored("a", ["e1"]), self._scored("b", ["e2"])]
        with pytest.raises(ValueError, match="No enhancer rows"):
            _resolve_shared_enhancer_ids(scored)
