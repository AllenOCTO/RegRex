"""Tests for BenchmarkExperiment, the facade over run_evaluation.

These tests prove the facade delegates entirely to the existing manifest evaluation
pipeline: direct ``run_evaluation`` calls and ``BenchmarkExperiment.run()`` calls produce
identical results and hit the prediction cache exactly the same number of times,
``preview()`` never touches model or dataset loading, and config precedence matches
``compose_experiment_config``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from regrex.evaluation.evaluator import EvaluationResults, run_evaluation
from regrex.evaluation.manifest import EvaluationManifest
from regrex.evaluation.predictor import PredBundle
from regrex.experiments.benchmark import BenchmarkExperiment, BenchmarkPreview


def _mock_manifest() -> EvaluationManifest:
    return EvaluationManifest.from_config(
        OmegaConf.create(
            {
                "manifest": {
                    "entries": [
                        {
                            "name": "toy_model",
                            "model": "checkpoints/toy_model.ckpt",
                            "dataset": "single_species_toy",
                            "splits": ["test"],
                            "metrics": ["mae", "mse"],
                        }
                    ]
                }
            }
        )
    )


def _mock_cfg(tmp_path) -> OmegaConf:
    return OmegaConf.create(
        {
            "seed": 42,
            "device": "cpu",
            "cache_dir": str(tmp_path / "cache"),
            "output_dir": str(tmp_path / "out"),
            "use_cache": True,
            "metric_batch_size": 64,
        }
    )


def _mock_bundle() -> PredBundle:
    rng = np.random.default_rng(0)
    N, output_bins, C = 8, 16, 3
    return PredBundle(
        preds=rng.standard_normal((N, output_bins, C)).astype(np.float32),
        targets=rng.standard_normal((N, output_bins, C)).astype(np.float32),
        mask=np.ones((N, output_bins, C), dtype=np.float32),
        preds_collapsed=rng.standard_normal((N, C)).astype(np.float32),
        targets_collapsed=rng.standard_normal((N, C)).astype(np.float32),
        split="test",
        target_names=[f"track_{i}" for i in range(C)],
    )


def _patched_evaluator():
    """Patch the evaluator's model/data/predict seams identically for both call paths."""
    return (
        patch("regrex.evaluation.evaluator.load_model", return_value=MagicMock()),
        patch(
            "regrex.evaluation.evaluator._resolve_data_config",
            return_value=OmegaConf.create({"_target_": "unittest.mock.MagicMock"}),
        ),
        patch("regrex.evaluation.evaluator.instantiate", return_value=MagicMock()),
        patch("regrex.evaluation.evaluator.predict_and_cache", return_value={"test": _mock_bundle()}),
    )


class TestBenchmarkExperimentParity:
    def test_run_matches_direct_run_evaluation(self, tmp_path) -> None:
        manifest = _mock_manifest()
        cfg = _mock_cfg(tmp_path)

        patchers = _patched_evaluator()
        with patchers[0], patchers[1], patchers[2], patchers[3] as mock_predict:
            direct_results = run_evaluation(manifest, cfg)
            direct_cache_calls = mock_predict.call_count

        patchers = _patched_evaluator()
        with patchers[0], patchers[1], patchers[2], patchers[3] as mock_predict:
            facade_results = BenchmarkExperiment(config=cfg, manifest=manifest).run()
            facade_cache_calls = mock_predict.call_count

        assert isinstance(direct_results, EvaluationResults)
        assert isinstance(facade_results, EvaluationResults)
        pd.testing.assert_frame_equal(direct_results.stage1, facade_results.stage1)
        # The facade must not introduce a second caching layer: exactly one
        # predict_and_cache call per run, matching the direct call.
        assert facade_cache_calls == direct_cache_calls == 1

    def test_run_writes_provenance_and_reuses_output_dir(self, tmp_path) -> None:
        manifest = _mock_manifest()
        cfg = _mock_cfg(tmp_path)
        experiment = BenchmarkExperiment(config=cfg, manifest=manifest)

        patchers = _patched_evaluator()
        with patchers[0], patchers[1], patchers[2], patchers[3]:
            experiment.run()

        provenance_path = experiment.output_dir / "provenance.json"
        assert provenance_path.exists()
        assert experiment.output_dir == tmp_path / "out"


class TestBenchmarkExperimentPreview:
    def test_preview_never_loads_models_or_data(self, tmp_path) -> None:
        manifest = _mock_manifest()
        cfg = _mock_cfg(tmp_path)
        experiment = BenchmarkExperiment(config=cfg, manifest=manifest)

        with (
            patch("regrex.evaluation.evaluator.load_model", side_effect=AssertionError("must not load model")),
            patch(
                "regrex.evaluation.evaluator._resolve_data_config",
                side_effect=AssertionError("must not load data"),
            ),
            patch("regrex.evaluation.evaluator.instantiate", side_effect=AssertionError("must not instantiate data")),
        ):
            preview = experiment.preview()

        assert isinstance(preview, BenchmarkPreview)
        assert preview.models == ("checkpoints/toy_model.ckpt",)
        assert preview.datasets == ("single_species_toy",)
        assert preview.estimated_work["n_entries"] == 1
        assert preview.estimated_work["n_stage1_entries"] == 1
        # Passing an already-built manifest directly is itself an injected/live input
        # (see TestBenchmarkExperimentPreview.test_preview_reports_injected_manifest_as_non_serializable);
        # this test only asserts that no model/data loading seam was touched.

    def test_preview_reports_injected_manifest_as_non_serializable(self, tmp_path) -> None:
        manifest = _mock_manifest()
        cfg = _mock_cfg(tmp_path)
        experiment = BenchmarkExperiment.from_manifest(manifest, overrides={"seed": cfg.seed})

        preview = experiment.preview()

        assert len(preview.non_serializable) == 1
        assert preview.non_serializable[0].name == "manifest"
        assert not preview.is_headless_safe

    def test_config_only_manifest_is_serializable(self, tmp_path) -> None:
        experiment = BenchmarkExperiment.from_config(overrides={"eval": "example"})
        preview = experiment.preview()
        assert preview.non_serializable == ()
        assert preview.is_headless_safe


class TestBenchmarkExperimentConfigPrecedence:
    def test_extra_overrides_win_over_keyword_overrides(self) -> None:
        experiment = BenchmarkExperiment.from_config(
            overrides={"seed": 123},
            extra_overrides=["seed=456"],
        )
        assert experiment.config.seed == 456

    def test_none_override_keeps_composed_default(self) -> None:
        default = BenchmarkExperiment.from_config()
        overridden = BenchmarkExperiment.from_config(overrides={"seed": None})
        assert overridden.config.seed == default.config.seed


class TestBenchmarkExperimentIdentity:
    def test_experiment_id_stable_for_equivalent_manifest_content(self, tmp_path) -> None:
        cfg = _mock_cfg(tmp_path)
        first = BenchmarkExperiment(config=cfg, manifest=_mock_manifest())
        second = BenchmarkExperiment(config=cfg, manifest=_mock_manifest())
        assert first.experiment_id == second.experiment_id

    def test_experiment_id_changes_with_manifest_content(self, tmp_path) -> None:
        cfg = _mock_cfg(tmp_path)
        baseline = BenchmarkExperiment(config=cfg, manifest=_mock_manifest())
        changed_manifest = EvaluationManifest.from_config(
            OmegaConf.create(
                {
                    "manifest": {
                        "entries": [
                            {
                                "name": "toy_model",
                                "model": "checkpoints/toy_model.ckpt",
                                "dataset": "single_species_toy",
                                "splits": ["test"],
                                "metrics": ["mae"],
                            }
                        ]
                    }
                }
            )
        )
        changed = BenchmarkExperiment(config=cfg, manifest=changed_manifest)
        assert baseline.experiment_id != changed.experiment_id

    def test_save_config_writes_yaml(self, tmp_path) -> None:
        experiment = BenchmarkExperiment(config=_mock_cfg(tmp_path), manifest=_mock_manifest())
        path = experiment.save_config(tmp_path / "resolved.yaml")
        assert path.exists()
        assert OmegaConf.load(path).seed == 42
