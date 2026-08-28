"""Focused tests for the generation vertical slice: runner + ``GenerationExperiment``.

Covers: runner/experiment parity (both paths call the same
``regrex.generating.runner.run_generation``), ``preview()`` never loading model weights or
sequence data, config-override precedence in ``GenerationExperiment.from_config``,
live-object injection being reported as non-serializable, and the typed
``GenerationResult`` surface.
"""

from pathlib import Path
from unittest.mock import patch

import torch
from omegaconf import DictConfig, OmegaConf

from regrex.experiments.generation import GenerationExperiment
from regrex.generating.results import GenerationResult
from regrex.generating.runner import run_generation


class _MockOracle(torch.nn.Module):
    """Minimal oracle satisfying ``DesignOracle``/``LedidiGenerator`` requirements."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.target_names = [f"track_{i}" for i in range(8)]

    def forward(self, x):
        return {"human": torch.ones(x.shape[0], 4, 8)}

    def predict_on_design(self, x, padding_mode="random", reduce="mean", target_tracks=None, species=None):
        batch_size = x.shape[0]
        n_tracks = len(target_tracks) if target_tracks is not None else 8
        return torch.full((batch_size, n_tracks), 1.0, device=x.device)

    def eval(self):
        return self

    def to(self, device):
        return self

    def parameters(self):
        return self.linear.parameters()


def _base_config(tmp_path: Path) -> DictConfig:
    return OmegaConf.create(
        {
            "name": "test-generation-experiment",
            "data": {"_target_": "regrex.data.sequences.RandomSequenceProvider", "length": 64, "random_state": 0},
            "generator": {
                "_target_": "regrex.generating.generator.LedidiGenerator",
                "target_configs": {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"},
                "ledidi_params": {},
                "output_path": str(tmp_path / "artifacts"),
            },
        }
    )


def _mock_designed(length: int = 64) -> torch.Tensor:
    x = torch.randn(1, 4, length)
    return torch.softmax(x, dim=1)


class TestPreviewDoesNotLoad:
    def test_preview_does_not_instantiate_model_or_data(self, tmp_path):
        """``preview()`` must not fail even if the model target is unimportable/unloadable."""
        cfg = _base_config(tmp_path)
        cfg.model = {"_target_": "nonexistent.module.DoesNotExist"}
        experiment = GenerationExperiment(cfg)

        preview = experiment.preview()

        assert preview.resolved_choices["model"] == "nonexistent.module.DoesNotExist"
        assert preview.resolved_choices["data"] == "regrex.data.sequences.RandomSequenceProvider"
        assert preview.non_serializable == ()
        assert preview.estimated_work["n_models"] == 1

    def test_default_composed_config_previews_without_hydra_runtime(self):
        preview = GenerationExperiment.from_config().preview()

        assert preview.resolved_choices["generator"].endswith("LedidiGenerator")


class TestExperimentIdentity:
    def test_output_path_does_not_change_identity(self, tmp_path):
        first = GenerationExperiment(_base_config(tmp_path / "first"))
        second = GenerationExperiment(_base_config(tmp_path / "second"))

        assert first.experiment_id == second.experiment_id


class TestLiveObjectSerializability:
    def test_injected_model_is_reported_non_serializable(self, tmp_path):
        cfg = _base_config(tmp_path)
        cfg.model = {"_target_": "unused.Placeholder"}
        model = _MockOracle()

        experiment = GenerationExperiment(cfg, model=model)
        preview = experiment.preview()

        assert len(preview.non_serializable) == 1
        finding = preview.non_serializable[0]
        assert finding.name == "model"
        assert not preview.is_headless_safe

    def test_no_live_objects_is_headless_safe(self, tmp_path):
        cfg = _base_config(tmp_path)
        cfg.model = {"_target_": "unused.Placeholder"}
        experiment = GenerationExperiment(cfg)

        assert experiment.preview().is_headless_safe


class TestConfigPrecedence:
    def test_extra_overrides_win_over_keyword_overrides(self):
        experiment = GenerationExperiment.from_config(
            overrides={"seed": 1},
            extra_overrides=["seed=2"],
        )
        assert experiment.config.seed == 2

    def test_none_override_keeps_composed_default(self):
        experiment = GenerationExperiment.from_config(overrides={"seed": None})
        assert experiment.config.seed == 2137  # config_generate.yaml default


class TestRunnerExperimentParity:
    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_experiment_run_and_direct_runner_call_agree(self, mock_ledidi, tmp_path):
        mock_ledidi.return_value = _mock_designed()

        cfg = _base_config(tmp_path / "via_experiment")
        experiment = GenerationExperiment(cfg, models=[_MockOracle()])
        expected_output_dir = experiment.output_dir  # capture once; the fallback is timestamp-based
        experiment_result = experiment.run()

        direct_cfg = _base_config(tmp_path / "via_runner")
        direct_result = run_generation(direct_cfg, tmp_path / "via_runner" / "out", models=[_MockOracle()])

        assert isinstance(experiment_result, GenerationResult)
        assert isinstance(direct_result, GenerationResult)
        assert experiment_result["designed_sequences"].shape == direct_result["designed_sequences"].shape
        assert experiment_result.output_dir == expected_output_dir

    def test_output_dir_is_stable_for_experiment_lifetime(self, tmp_path):
        cfg = _base_config(tmp_path)
        del cfg.name
        experiment = GenerationExperiment(cfg, models=[_MockOracle()])

        first = experiment.output_dir
        second = experiment.output_dir

        assert first == second


class TestGenerationResult:
    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_result_metadata_and_artifacts(self, mock_ledidi, tmp_path):
        mock_ledidi.return_value = _mock_designed()

        cfg = _base_config(tmp_path)
        experiment = GenerationExperiment(cfg, models=[_MockOracle()])
        expected_output_dir = experiment.output_dir
        result = experiment.run()

        assert result.experiment_id == experiment.experiment_id
        assert result.provenance.experiment_id == experiment.experiment_id
        assert result.output_dir == expected_output_dir
        assert "designed_sequences" in result.raw
        assert result["designed_sequences"] is result.raw["designed_sequences"]
        assert result.get("does_not_exist", "default") == "default"
        assert "original" in result.artifacts
        assert isinstance(result.artifacts["original"], Path)
        assert result.artifacts["provenance"] == result.output_dir / "provenance.json"
        assert (result.output_dir / "provenance.json").exists()
        assert isinstance(result.provenance.artifacts["designed"], list)
