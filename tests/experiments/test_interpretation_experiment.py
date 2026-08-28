"""Tests for ``InterpretationExperiment``."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.sequence_data import SequenceData
from regrex.experiments.interpretation import InterpretationExperiment, InterpretationExperimentResult
from tests.interpretation.conftest import LinearScalarModel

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
