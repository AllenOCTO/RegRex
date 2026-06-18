"""Tests for the evaluator orchestration logic.

Tests use synthetic data and a mock model to verify the evaluation pipeline
produces a tidy DataFrame with expected columns and finite values.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from enhancerdesigner.evaluation.evaluator import _compute_metrics_for_bundle, run_evaluation
from enhancerdesigner.evaluation.manifest import EvalManifest
from enhancerdesigner.evaluation.predictor import PredBundle


class TestComputeMetricsForBundle:
    @pytest.fixture()
    def bundle(self) -> PredBundle:
        """Synthetic PredBundle with known properties."""
        rng = np.random.default_rng(42)
        N, L, C = 16, 32, 4
        targets = rng.standard_normal((N, L, C)).astype(np.float32)
        preds = (targets + rng.standard_normal((N, L, C)) * 0.2).astype(np.float32)
        mask = np.ones((N, L, C), dtype=np.float32)
        mask[:, -4:, :] = 0.0

        preds_collapsed = (preds * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        targets_collapsed = (targets * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)

        return PredBundle(
            preds=preds,
            targets=targets,
            mask=mask,
            preds_collapsed=preds_collapsed,
            targets_collapsed=targets_collapsed,
        )

    def test_torchmetrics_produces_results(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["pearson_per_target", "mae", "mse"], torch.device("cpu"))
        assert len(results) == 3
        for r in results:
            assert "metric" in r
            assert "mean" in r
            assert np.isfinite(r["mean"])

    def test_numpy_metrics_produce_results(self, bundle: PredBundle) -> None:
        results = _compute_metrics_for_bundle(bundle, ["spearman_per_target", "r2"], torch.device("cpu"))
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
    def mock_manifest(self, tmp_path: Path) -> EvalManifest:
        # Create a dummy checkpoint file so path validation doesn't warn
        ckpt = tmp_path / "model.ckpt"
        ckpt.touch()
        return EvalManifest.from_config(
            {
                "entries": [
                    {
                        "name": "test_model",
                        "checkpoint": str(ckpt),
                        "dataset": "single_species_toy",
                        "splits": ["test"],
                        "metrics": ["mae", "mse"],
                    }
                ]
            }
        )

    @patch("enhancerdesigner.evaluation.evaluator.load_model_from_lightning_checkpoint")
    @patch("enhancerdesigner.evaluation.evaluator._resolve_data_config")
    @patch("enhancerdesigner.evaluation.evaluator.predict_and_cache")
    def test_produces_tidy_dataframe(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        mock_cfg: dict,
        mock_manifest: EvalManifest,
    ) -> None:
        # Mock model
        model = MagicMock()
        model.eval = MagicMock(return_value=model)
        model.to = MagicMock(return_value=model)
        mock_load_model.return_value = model

        # Mock data config
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})

        # Mock predictions
        rng = np.random.default_rng(42)
        N, L, C = 8, 16, 3
        bundle = PredBundle(
            preds=rng.standard_normal((N, L, C)).astype(np.float32),
            targets=rng.standard_normal((N, L, C)).astype(np.float32),
            mask=np.ones((N, L, C), dtype=np.float32),
            preds_collapsed=rng.standard_normal((N, C)).astype(np.float32),
            targets_collapsed=rng.standard_normal((N, C)).astype(np.float32),
        )
        mock_predict.return_value = {"test": bundle}

        with patch("enhancerdesigner.evaluation.evaluator.instantiate") as mock_inst:
            mock_dm = MagicMock()
            mock_inst.return_value = mock_dm

            result = run_evaluation(mock_manifest, mock_cfg)

        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        expected_columns = {"model", "dataset", "split", "metric", "mean", "median", "std", "n_tracks"}
        assert expected_columns.issubset(set(result.columns))

        # Should have 2 rows (mae + mse)
        assert len(result) == 2
        assert set(result["metric"]) == {"mae", "mse"}
        assert all(np.isfinite(result["mean"]))


class TestGetEvalDataloader:
    """Regression tests for `_get_eval_dataloader` error messages."""

    def test_disabled_split_raises_with_clear_message(self) -> None:
        """When the dataset attribute is None (split disabled by config), the error
        should mention the config rather than suggesting setup() wasn't called."""
        from enhancerdesigner.evaluation.predictor import _get_eval_dataloader

        dm = MagicMock()
        dm.val_dataset = None
        dm.val_dataloader.return_value = None

        with pytest.raises(RuntimeError, match="disabled by datamodule config"):
            _get_eval_dataloader(dm, "val")

    def test_setup_not_called_raises_setup_message(self) -> None:
        """When the dataset attribute is missing entirely, the error should hint
        at setup() not having been called."""
        from enhancerdesigner.evaluation.predictor import _get_eval_dataloader

        class StubDM:
            def val_dataloader(self):  # noqa: D401
                return None

        with pytest.raises(RuntimeError, match="setup\\(\\) is called"):
            _get_eval_dataloader(StubDM(), "val")
