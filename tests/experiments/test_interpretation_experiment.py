"""Tests for ``InterpretationExperiment``."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.sequence_data import SequenceData
from regrex.experiments.interpretation import InterpretationExperiment, InterpretationExperimentResult
from tests.interpretation.conftest import LinearScalarModel, MultiSpeciesModel

SEQ_LEN = 32
NUM_TRACKS = 3


def _make_cfg(**overrides: object) -> OmegaConf:
    cfg = OmegaConf.create(
        {
            "name": "interpret",
            "seed": 7,
            "device": "cpu",
            "species": "human",
            "data": {"source": "synthetic"},
            "plot": {"dpi": 100, "max_plot_points": 1000},
            "contributions": {"n_sequences": 1, "method": "saliency_map", "target_idx": 0},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.fixture()
def model() -> LinearScalarModel:
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def seq_data(model: LinearScalarModel) -> SequenceData:
    torch.manual_seed(0)
    return SequenceData.from_model(["A" * SEQ_LEN], model=model)


class TestFromInputs:
    @pytest.mark.parametrize(
        "task", ["contributions", "seqlets", "saturation_mutagenesis", "marginalization", "genomic_region"]
    )
    def test_builds_task_config_without_loading_inputs(self, monkeypatch, model, seq_data, tmp_path: Path, task: str):
        def fail_if_called(*args, **kwargs):
            raise AssertionError("Construction and preview must not load or execute inputs")

        monkeypatch.setattr("hydra.utils.instantiate", fail_if_called)
        monkeypatch.setattr("regrex.inference_tasks.interpretation.load_seq_data", fail_if_called)
        monkeypatch.setattr(model, "to", fail_if_called)
        monkeypatch.setattr(model, "forward", fail_if_called)
        model.train()
        output = tmp_path / "interpretation"
        experiment = InterpretationExperiment.from_inputs(
            model=model, seq_data=seq_data, output=output, task=task, seed=123
        )
        preview = experiment.preview()

        assert experiment.config.task == task
        assert task in experiment.config
        assert "model" not in experiment.config
        assert experiment.config.data.file_path is None
        assert experiment.config.species is None
        assert experiment.config.seed == 123
        assert experiment.config.device == "cpu"
        assert preview.output_dir == output
        assert preview.resolved_choices["task"] == task
        assert preview.estimated_work["n_sequences"] == 1
        assert {item.name for item in preview.non_serializable} == {"model", "seq_data"}
        assert not preview.is_headless_safe
        assert model.training
        assert not output.exists()

    def test_default_task_runs_and_reloads_with_live_inputs(self, model, seq_data, tmp_path: Path):
        experiment = InterpretationExperiment.from_inputs(model=model, seq_data=seq_data, output=str(tmp_path))
        assert experiment.config.contributions.method == "saliency_map"
        result = experiment.run()

        assert result.task == "contributions"
        assert (tmp_path / "contributions_0.png").stat().st_size > 0
        assert result.artifacts["provenance"].exists()
        assert result.provenance.config["data"]["file_path"] is None
        assert seq_data.metadata_df is None
        saved_path = experiment.save_config(tmp_path / "config.yaml")
        reloaded = InterpretationExperiment(OmegaConf.load(saved_path), model=model, seq_data=seq_data)
        assert reloaded.experiment_id == experiment.experiment_id
        assert reloaded.output_dir == tmp_path
        assert reloaded.run().experiment_id == result.experiment_id

    def test_merges_task_options_and_passes_species(self, tmp_path: Path):
        model = MultiSpeciesModel(seq_len=SEQ_LEN).eval()
        sequences = SequenceData.from_model(["A" * SEQ_LEN], model=model)
        options = {"target_idx": 0, "n_sequences": 1, "batch_size": 1, "multi_target": {"aggregate": True}}
        experiment = InterpretationExperiment.from_inputs(
            model=model,
            seq_data=sequences,
            output=tmp_path,
            task_options=options,
            species="mouse",
            device=torch.device("cpu"),
        )
        assert experiment.config.contributions.multi_target.aggregate
        assert experiment.config.contributions.multi_target.save_individual
        assert experiment.config.contributions.species == "mouse"
        assert experiment.config.contributions.batch_size == 1
        assert experiment.preview().compatibility == ()
        assert experiment.run().provenance.config["species"] == "mouse"
        assert options["multi_target"] == {"aggregate": True}

    @pytest.mark.parametrize("cuda_available", [False, True])
    def test_resolves_auto_device_without_moving_model(self, monkeypatch, model, seq_data, tmp_path, cuda_available):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
        experiment = InterpretationExperiment.from_inputs(
            model=model, seq_data=seq_data, output=tmp_path, device="auto"
        )
        assert experiment.config.device == ("cuda" if cuda_available else "cpu")
        assert next(model.parameters()).device.type == "cpu"
        assert seq_data.model_device == torch.device("cpu")

    def test_rejects_unknown_task(self, model, seq_data, tmp_path):
        with pytest.raises(ValueError, match="Unknown interpretation task"):
            InterpretationExperiment.from_inputs(model=model, seq_data=seq_data, output=tmp_path, task="invalid")


class TestPreviewNoIO:
    def test_preview_does_not_instantiate_model_or_load_sequences(self, monkeypatch, tmp_path: Path):
        def _boom(*args, **kwargs):
            raise AssertionError("preview() must not instantiate a model or load sequences")

        monkeypatch.setattr("hydra.utils.instantiate", _boom)
        monkeypatch.setattr("regrex.data.inference_inputs.load_seq_data", _boom)

        cfg = _make_cfg(model={"_target_": "does.not.exist.Model"})
        preview = InterpretationExperiment(config=cfg, output_dir=tmp_path).preview()

        assert preview.output_dir == tmp_path
        assert preview.resolved_choices["task"] == "contributions"
        assert preview.non_serializable == ()

    def test_preview_reports_injected_live_objects(self, model, seq_data, tmp_path: Path):
        cfg = _make_cfg()
        preview = InterpretationExperiment(config=cfg, model=model, seq_data=seq_data, output_dir=tmp_path).preview()

        assert {item.name for item in preview.non_serializable} == {"model", "seq_data"}
        assert preview.estimated_work["n_sequences"] == 1

    def test_preview_counts_omegaconf_target_list(self, tmp_path: Path):
        cfg = _make_cfg(**{"contributions.target_idx": [0, 1]})

        preview = InterpretationExperiment(config=cfg, output_dir=tmp_path).preview()

        assert preview.estimated_work["n_target_tracks"] == 2


class TestConfigRoundTrip:
    def test_save_and_reload_preserves_experiment_id(self, tmp_path: Path):
        cfg = _make_cfg()
        experiment = InterpretationExperiment(config=cfg, output_dir=tmp_path)
        saved_path = experiment.save_config(tmp_path / "config" / "resolved.yaml")

        reloaded = InterpretationExperiment(config=OmegaConf.load(saved_path), output_dir=tmp_path)
        assert reloaded.experiment_id == experiment.experiment_id


class TestRunDelegationAndTruthfulness:
    @pytest.mark.parametrize("with_metadata", [False, True])
    def test_real_contributions_runner_accepts_optional_metadata(self, model, tmp_path: Path, with_metadata: bool):
        metadata = pd.DataFrame({"sequence": ["A" * SEQ_LEN], "label": ["enhancer"]}) if with_metadata else None
        sequences = SequenceData.from_model(["A" * SEQ_LEN], model=model, metadata_df=metadata)
        cfg = _make_cfg(**{"data.sequence_column": "sequence", "contributions.style": "logo"})

        result = InterpretationExperiment(config=cfg, model=model, seq_data=sequences, output_dir=tmp_path).run()

        assert result.task == "contributions"
        assert (tmp_path / "contributions_0.png").stat().st_size > 0
        assert result.artifacts["provenance"].exists()
        if metadata is None:
            assert sequences.metadata_df is None
        else:
            pd.testing.assert_frame_equal(sequences.metadata_df, metadata)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for automatic device placement")
    def test_real_contributions_runner_rebinds_injected_cpu_sequences(self, model, seq_data, tmp_path: Path):
        cfg = _make_cfg(device="auto", **{"data.sequence_column": "sequence", "contributions.style": "logo"})
        original_encoding = seq_data.integer_encoded.clone()

        result = InterpretationExperiment(config=cfg, model=model, seq_data=seq_data, output_dir=tmp_path).run()

        assert next(model.parameters()).device.type == "cuda"
        assert torch.device(result.provenance.device).type == "cuda"
        assert seq_data.model_device == torch.device("cpu")
        assert seq_data.metadata_df is None
        torch.testing.assert_close(seq_data.integer_encoded, original_encoding)
        assert (tmp_path / "contributions_0.png").stat().st_size > 0

    def test_run_delegates_to_shared_runner(self, monkeypatch, model, seq_data, tmp_path: Path):
        cfg = _make_cfg()
        calls: list[dict[str, object]] = []

        provenance = type("DummyProvenance", (), {"to_json_dict": lambda self: {"config": {"name": "interpret"}}})()
        dummy_result = type(
            "DummyResult",
            (),
            {
                "task": "contributions",
                "experiment_id": "abc123",
                "output_dir": tmp_path,
                "provenance": provenance,
                "artifacts": {"provenance": tmp_path / "provenance.json"},
                "notes": (),
            },
        )()

        def fake_run_interpretation(received_cfg, **kwargs):
            calls.append({"cfg": received_cfg, **kwargs})
            return dummy_result

        monkeypatch.setattr("regrex.experiments.interpretation.run_interpretation", fake_run_interpretation)

        result = InterpretationExperiment(config=cfg, model=model, seq_data=seq_data, output_dir=tmp_path).run()

        assert calls and calls[0]["cfg"] is cfg
        assert isinstance(result, InterpretationExperimentResult)

    def test_run_writes_truthful_provenance_and_manifest(self, monkeypatch, model, seq_data, tmp_path: Path):
        cfg = _make_cfg()

        def _noop(*args, **kwargs):
            return None

        monkeypatch.setattr("regrex.inference_tasks.interpretation.run_contributions", _noop)

        result = InterpretationExperiment(config=cfg, model=model, seq_data=seq_data, output_dir=tmp_path).run()

        assert result.task == "contributions"
        assert result.output_dir == tmp_path
        assert result.artifacts == {"provenance": tmp_path / "provenance.json"}
        assert (tmp_path / "provenance.json").exists()
        assert result.provenance.artifacts == {"provenance": str(tmp_path / "provenance.json")}
