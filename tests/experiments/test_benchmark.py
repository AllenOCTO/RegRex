"""Tests for BenchmarkExperiment, the facade over run_evaluation.

These tests prove the facade delegates entirely to the existing manifest evaluation
pipeline: direct ``run_evaluation`` calls and ``BenchmarkExperiment.run()`` calls produce
identical results and hit the prediction cache exactly the same number of times,
``preview()`` never touches model or dataset loading, and config precedence matches
``compose_experiment_config``.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from hydra.core.hydra_config import HydraConfig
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


class TestBenchmarkExperimentFromInputs:
    def test_construction_is_lazy_and_config_is_serializable(self, tmp_path: Path) -> None:
        manifest = _mock_manifest()
        output = tmp_path / "out"
        cache = tmp_path / "cache"
        with (
            patch("regrex.experiments.benchmark.compose_experiment_config", side_effect=AssertionError("Composed")),
            patch("regrex.experiments.benchmark.run_evaluation", side_effect=AssertionError("Evaluated")),
            patch("regrex.evaluation.evaluator.load_model", side_effect=AssertionError("Loaded model")),
            patch("regrex.evaluation.evaluator._resolve_data_config", side_effect=AssertionError("Loaded data")),
        ):
            experiment = BenchmarkExperiment.from_inputs(
                manifest=manifest,
                output=output,
                cache_dir=cache,
                use_cache=False,
                device=torch.device("cpu"),
                metric_batch_size=2,
                seed=7,
            )
            preview = experiment.preview()

        assert experiment.manifest is manifest
        assert preview.models == ("checkpoints/toy_model.ckpt",)
        assert preview.datasets == ("single_species_toy",)
        assert preview.non_serializable[0].name == "manifest"
        assert not preview.is_headless_safe
        assert preview.output_dir == output
        assert not output.exists() and not cache.exists()
        config = OmegaConf.to_container(experiment.config, resolve=True)
        assert config == {
            "seed": 7,
            "device": "cpu",
            "output_dir": str(output),
            "cache_dir": str(cache),
            "use_cache": False,
            "metric_batch_size": 2,
        }
        json.dumps(config)

    def test_run_parity_and_saved_config_reinjection(self, tmp_path: Path) -> None:
        manifest = _mock_manifest()
        experiment = BenchmarkExperiment.from_inputs(
            manifest=manifest,
            output=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            use_cache=False,
        )
        saved = experiment.save_config(tmp_path / "settings.yaml")
        reloaded = BenchmarkExperiment(config=OmegaConf.load(saved), manifest=manifest)
        assert reloaded.experiment_id == experiment.experiment_id
        assert reloaded.config == experiment.config
        assert "eval" not in reloaded.config

        patchers = _patched_evaluator()
        with patchers[0], patchers[1], patchers[2], patchers[3]:
            direct = run_evaluation(manifest, experiment.config)
        patchers = _patched_evaluator()
        with patchers[0], patchers[1] as resolve_data, patchers[2], patchers[3] as predict:
            result = reloaded.run()

        pd.testing.assert_frame_equal(result.stage1, direct.stage1)
        resolve_data.assert_called_once_with("single_species_toy", 42)
        predict.assert_called_once()
        assert predict.call_args.kwargs["cache_dir"] == tmp_path / "cache"
        assert predict.call_args.kwargs["use_cache"] is False
        assert predict.call_args.kwargs["device"] == torch.device("cpu")
        provenance = json.loads((reloaded.output_dir / "provenance.json").read_text())
        assert provenance["config"]["evaluated_manifest"]["entries"][0]["metrics"] == ["mae", "mse"]
        assert provenance["experiment_id"] == experiment.experiment_id

    @pytest.mark.parametrize(
        ("device", "cuda_available", "expected"),
        [("cpu", True, "cpu"), ("cuda:1", False, "cuda:1"), ("auto", True, "cuda"), ("auto", False, "cpu")],
    )
    def test_device_selection(self, tmp_path: Path, device: str, cuda_available: bool, expected: str) -> None:
        with patch("torch.cuda.is_available", return_value=cuda_available):
            experiment = BenchmarkExperiment.from_inputs(manifest=_mock_manifest(), output=tmp_path, device=device)
        assert experiment.config.device == expected

    @pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
    def test_invalid_metric_batch_size(self, tmp_path: Path, batch_size: object) -> None:
        with pytest.raises(ValueError, match="metric_batch_size must be a positive integer"):
            BenchmarkExperiment.from_inputs(manifest=_mock_manifest(), output=tmp_path, metric_batch_size=batch_size)

    def test_identity_ignores_output_and_tracks_settings(self, tmp_path: Path) -> None:
        manifest = _mock_manifest()
        first = BenchmarkExperiment.from_inputs(manifest=manifest, output=tmp_path / "first")
        second = BenchmarkExperiment.from_inputs(manifest=manifest, output=tmp_path / "second")
        assert first.experiment_id == second.experiment_id
        second.config.seed = 99
        assert first.experiment_id != second.experiment_id


class TestBenchmarkExperimentRuntime:
    @pytest.mark.parametrize("factory", ["from_config", "from_manifest"])
    def test_composed_preview_and_run_without_hydra_runtime(self, tmp_path: Path, factory: str) -> None:
        with patch.object(HydraConfig.instance(), "cfg", None):
            overrides = {"output_dir": str(tmp_path / "out"), "seed": 123}
            experiment = (
                BenchmarkExperiment.from_config(overrides=overrides)
                if factory == "from_config"
                else BenchmarkExperiment.from_manifest(_mock_manifest(), overrides=overrides)
            )
            assert not HydraConfig.initialized()
            original_config = OmegaConf.to_container(experiment.config, resolve=False)
            preview = experiment.preview()
            experiment_id = experiment.experiment_id
            expected = MagicMock(spec=EvaluationResults)

            with patch("regrex.experiments.benchmark.run_evaluation", return_value=expected) as evaluate:
                result = experiment.run()

            evaluate.assert_called_once_with(experiment.manifest, experiment.config)
            assert result is expected
            assert preview.experiment_id == experiment_id
            assert preview.output_dir == tmp_path / "out"
            provenance = json.loads((experiment.output_dir / "provenance.json").read_text())
            assert provenance["experiment_id"] == experiment_id
            assert provenance["seed"] == 123
            assert provenance["config"]["output_dir"] == str(tmp_path / "out")
            assert provenance["config"]["hydra"]["job"]["num"] == "???"
            assert provenance["config"]["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
            assert (
                provenance["config"]["hydra"]["job_logging"]["handlers"]["file"]["filename"]
                == (original_config["hydra"]["job_logging"]["handlers"]["file"]["filename"])
            )
            assert OmegaConf.to_container(experiment.config, resolve=False) == original_config

    @pytest.mark.parametrize("mutate_during_run", [False, True])
    def test_provenance_snapshots_evaluated_manifest(self, tmp_path: Path, mutate_during_run: bool) -> None:
        configured_manifest = {
            "manifest": {"entries": [{"model": "configured.ckpt", "dataset": "configured_dataset", "metrics": ["mae"]}]}
        }
        cfg = _mock_cfg(tmp_path)
        cfg.eval = configured_manifest
        manifest = _mock_manifest()
        entry = manifest.stage1_entries[0]
        entry.model = "injected.ckpt"
        entry.dataset = "injected_dataset"
        entry.metrics = ["mse", "cosine"]
        experiment = BenchmarkExperiment(config=cfg, manifest=manifest)
        experiment_id = experiment.experiment_id
        expected = MagicMock(spec=EvaluationResults)

        def evaluate(actual_manifest, actual_config):
            assert actual_manifest is manifest
            assert actual_config is cfg
            if mutate_during_run:
                entry.metrics.append("mae")
            return expected

        with patch("regrex.experiments.benchmark.run_evaluation", side_effect=evaluate):
            assert experiment.run() is expected

        provenance = json.loads((experiment.output_dir / "provenance.json").read_text())
        assert provenance["experiment_id"] == experiment_id
        assert provenance["config"]["eval"] == configured_manifest
        evaluated = provenance["config"]["evaluated_manifest"]["entries"]
        assert len(evaluated) == 1
        assert evaluated[0]["model"] == "injected.ckpt"
        assert evaluated[0]["dataset"] == "injected_dataset"
        assert evaluated[0]["metrics"] == ["mse", "cosine"]
        assert evaluated[0]["splits"] == ["test"]
        assert "evaluated_manifest" not in experiment.config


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
