"""Focused tests for the generation vertical slice: runner + ``GenerationExperiment``.

Covers: runner/experiment parity (both paths call the same
``regrex.experiments.generation.run_generation``), ``preview()`` never loading model weights or
sequence data, config-override precedence in ``GenerationExperiment.from_config``,
live-object injection being reported as non-serializable, and the typed
``GenerationResult`` surface.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytest_mock import MockerFixture

from regrex.data.sequences import RandomSequenceProvider
from regrex.experiments.generation import GenerationExperiment, GenerationResult, run_generation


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


class TestFromInputs:
    def test_construction_is_lazy_and_config_is_serializable(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("regrex.experiments.generation.compose_experiment_config", side_effect=AssertionError("Composed"))
        mocker.patch("hydra.utils.instantiate", side_effect=AssertionError("Instantiated"))
        mocker.patch("torch.cuda.is_available", return_value=True)
        model = _MockOracle()
        provider = RandomSequenceProvider(length=64, random_state=7)
        mocker.patch.object(model, "to", side_effect=AssertionError("Moved model"))
        mocker.patch.object(model, "eval", side_effect=AssertionError("Changed model mode"))
        mocker.patch.object(provider, "get_sequences", side_effect=AssertionError("Loaded sequences"))
        output = tmp_path / "run"

        experiment = GenerationExperiment.from_inputs(
            model=model,
            sequence_provider=provider,
            target_configs={"tracks": [0], "signals": [1.0]},
            output=output,
            ledidi_params={"max_iter": 3},
            seed=7,
        )
        preview = experiment.preview()

        assert experiment._models == [model]
        assert experiment._sequence_provider is provider
        assert experiment.config.generator.ledidi_params.device == "cpu"
        assert experiment.config.generator.ledidi_params.max_iter == 3
        assert experiment.config.seed == 7
        assert experiment.output_dir == output
        assert not output.exists()
        assert preview.resolved_choices["model"] == "<injected>"
        assert preview.resolved_choices["data"] == "<injected>"
        assert {item.name for item in preview.non_serializable} == {"model", "sequence_provider"}
        assert not preview.is_headless_safe
        config = OmegaConf.to_container(experiment.config, resolve=True)
        json.dumps(config)
        assert "model" not in config and "data" not in config and "logger" not in config

    @pytest.mark.parametrize("n_models", [1, 2])
    def test_run_and_saved_config_reinjection(self, tmp_path: Path, mocker: MockerFixture, n_models: int) -> None:
        mocker.patch("regrex.generating.generator.ledidi_with_callback", return_value=_mock_designed())
        initialize_logging = mocker.patch("regrex.experiments.generation.wandb.init")
        models = [_MockOracle() for _ in range(n_models)]
        provider = RandomSequenceProvider(length=64, random_state=0)
        target = {"tracks": [0], "signals": [1.0], "species": "human"}
        experiment = GenerationExperiment.from_inputs(
            models=models,
            sequence_provider=provider,
            target_configs=target if n_models == 1 else [target] * n_models,
            output=tmp_path / "run",
        )
        assert experiment.preview().estimated_work["n_models"] == n_models
        saved = experiment.save_config(tmp_path / "config.yaml")
        reloaded = GenerationExperiment(OmegaConf.load(saved), models=models, sequence_provider=provider)
        assert reloaded.experiment_id == experiment.experiment_id

        result = reloaded.run()

        assert isinstance(result, GenerationResult)
        assert result.output_dir == tmp_path / "run"
        assert result.provenance.device == "cpu"
        assert result.artifacts["provenance"].exists()
        assert result.artifacts["original"].parent == tmp_path / "run" / "generated_sequences"
        assert result["designed_sequences"].shape == (1, 4, 64)
        initialize_logging.assert_not_called()

    @pytest.mark.parametrize(
        ("device", "configured_device", "expected"),
        [(None, "cuda:0", "cuda:0"), (torch.device("cpu"), "cuda:0", "cpu"), ("auto", None, "cpu")],
    )
    def test_device_precedence(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        device: str | torch.device | None,
        configured_device: str | None,
        expected: str,
    ) -> None:
        mocker.patch("torch.cuda.is_available", return_value=False)
        parameters = {"device": configured_device}
        experiment = GenerationExperiment.from_inputs(
            model=_MockOracle(),
            sequence_provider=RandomSequenceProvider(length=64),
            target_configs={"tracks": [0], "signals": [1.0]},
            output=tmp_path,
            ledidi_params=parameters,
            device=device,
        )
        assert experiment.config.generator.ledidi_params.device == expected
        assert parameters == {"device": configured_device}

    @pytest.mark.parametrize("case", ["missing", "empty", "ambiguous", "targets"])
    def test_invalid_model_inputs(self, tmp_path: Path, case: str) -> None:
        model = _MockOracle()
        inputs = {
            "missing": {},
            "empty": {"models": []},
            "ambiguous": {"model": model, "models": [model]},
            "targets": {"models": [model, model]},
        }[case]
        with pytest.raises(ValueError, match="model"):
            GenerationExperiment.from_inputs(
                **inputs,
                sequence_provider=RandomSequenceProvider(length=64),
                target_configs=[{"tracks": [0], "signals": [1.0]}],
                output=tmp_path,
            )

    def test_identity_ignores_output_but_tracks_targets(self, tmp_path: Path) -> None:
        inputs = {"model": _MockOracle(), "sequence_provider": RandomSequenceProvider(length=64)}
        first = GenerationExperiment.from_inputs(
            **inputs, target_configs={"tracks": [0], "signals": [1.0]}, output=tmp_path / "first"
        )
        second = GenerationExperiment.from_inputs(
            **inputs, target_configs={"tracks": [0], "signals": [1.0]}, output=tmp_path / "second"
        )
        assert first.experiment_id == second.experiment_id
        second.config.generator.target_configs.signals = [2.0]
        assert first.experiment_id != second.experiment_id


class TestRuntimeRegressions:
    @pytest.mark.parametrize("with_logger", [True, False])
    def test_composed_config_runs_without_hydra_runtime(self, tmp_path: Path, mocker: MockerFixture, with_logger: bool):
        generator = SimpleNamespace(
            generate=mocker.Mock(return_value={"save_paths": {}}), log_results=mocker.Mock(), models=[_MockOracle()]
        )
        initialize_logging = mocker.patch("regrex.experiments.generation.wandb.init")
        finish_logging = mocker.patch("regrex.experiments.generation.wandb.finish")
        experiment = GenerationExperiment.from_config(
            overrides={"hydra.run.dir": str(tmp_path)},
            models=generator.models,
            sequence_provider=object(),
            generator=generator,
        )
        if not with_logger:
            experiment.config.logger = None
        original_config = OmegaConf.to_container(experiment.config, resolve=False)
        assert not HydraConfig.initialized()

        result = experiment.run()

        generator.generate.assert_called_once_with()
        provenance = json.loads(result.artifacts["provenance"].read_text())
        assert provenance["experiment_id"] == experiment.experiment_id
        assert provenance["config"]["generator"]["output_path"] == str(tmp_path / "generated_sequences")
        assert provenance["config"]["hydra"]["job"]["num"] == "???"
        assert provenance["config"]["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
        assert provenance["config"] == result.config
        assert OmegaConf.to_container(experiment.config, resolve=False) == original_config
        if with_logger:
            initialize_logging.assert_called_once()
            assert initialize_logging.call_args.kwargs["config"]["logger"]["save_dir"] == str(tmp_path)
            assert result.config["logger"]["name"] == experiment.config.name
            generator.log_results.assert_called_once_with(result.raw)
            finish_logging.assert_called_once_with()
        else:
            initialize_logging.assert_not_called()
            finish_logging.assert_not_called()

    @pytest.mark.parametrize("omit_inputs", [False, True])
    def test_generator_only_does_not_instantiate_unused_inputs(
        self, tmp_path: Path, mocker: MockerFixture, omit_inputs: bool
    ):
        cfg = _base_config(tmp_path)
        cfg.hydra = {"run": {"dir": str(tmp_path)}}
        if omit_inputs:
            del cfg.data
        else:
            cfg.model = {"_target_": "unused.Model"}
            cfg.data = {"_target_": "unused.Provider"}
        instantiate = mocker.patch("hydra.utils.instantiate", side_effect=AssertionError("Unused dependency loaded"))
        generator = SimpleNamespace(generate=mocker.Mock(return_value={"save_paths": {}}))

        result = GenerationExperiment(cfg, generator=generator).run()

        instantiate.assert_not_called()
        generator.generate.assert_called_once_with()
        assert result.artifacts["provenance"].exists()
        assert result.provenance.device is None

    @pytest.mark.parametrize(
        "execution_device",
        [
            "cpu",
            pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")),
            pytest.param("cuda:1", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two GPUs")),
        ],
    )
    def test_provenance_records_generator_execution_device(
        self, tmp_path: Path, mocker: MockerFixture, execution_device: str
    ):
        mocker.patch("torch.cuda.is_available", return_value=True)
        mocker.patch.object(_MockOracle, "to", torch.nn.Module.to)
        optimize = mocker.patch("regrex.generating.generator.ledidi_with_callback")
        optimize.return_value = _mock_designed().to(execution_device)
        cfg = _base_config(tmp_path)
        cfg.generator.ledidi_params.device = execution_device
        model = _MockOracle()

        result = run_generation(cfg, tmp_path, models=[model])

        assert optimize.call_args.kwargs["device"] == execution_device
        assert str(next(model.parameters()).device) == execution_device
        assert result.provenance.device == execution_device
        provenance = json.loads(result.artifacts["provenance"].read_text())
        assert provenance["device"] == execution_device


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
