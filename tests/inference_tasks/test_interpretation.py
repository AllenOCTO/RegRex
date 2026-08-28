"""Tests for the shared interpretation runner and CLI adapter."""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.sequence_data import SequenceData
from regrex.inference_tasks.interpretation import InterpretationRunResult, run_interpretation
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
            "model": {"_target_": "tests.interpretation.conftest.LinearScalarModel"},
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


class TestCliThinness:
    def test_main_delegates_to_shared_runner(self, monkeypatch):
        import regrex.interpret as interpret_module

        cfg = _make_cfg()
        calls: list[dict[str, object]] = []

        def fake_run_interpretation(received_cfg, **kwargs):
            calls.append({"cfg": received_cfg, **kwargs})
            return None

        monkeypatch.setattr(interpret_module, "run_interpretation", fake_run_interpretation)

        interpret_module.main.__wrapped__(cfg)

        assert calls and calls[0]["cfg"] is cfg


class TestRunnerValidation:
    def test_seed_is_applied_before_model_resolution(self, monkeypatch, model, seq_data, tmp_path: Path):
        cfg = _make_cfg()
        events: list[str] = []
        original_manual_seed = torch.manual_seed

        def _manual_seed(seed):
            events.append("seed")
            return original_manual_seed(seed)

        def _instantiate(_cfg):
            events.append("instantiate")
            return model

        def _noop(*args, **kwargs):
            return None

        monkeypatch.setattr(torch, "manual_seed", _manual_seed)
        monkeypatch.setattr("hydra.utils.instantiate", _instantiate)
        monkeypatch.setattr("regrex.inference_tasks.interpretation.run_contributions", _noop)

        result = run_interpretation(cfg, seq_data=seq_data, output_dir=tmp_path)

        assert events[:2] == ["seed", "instantiate"]
        assert isinstance(result, InterpretationRunResult)

    def test_invalid_task_raises(self, model, seq_data, tmp_path: Path):
        cfg = _make_cfg(task="not-a-task")
        with pytest.raises(ValueError, match="Unknown interpretation task"):
            run_interpretation(cfg, model=model, seq_data=seq_data, output_dir=tmp_path)

    def test_multi_species_model_requires_species(self, tmp_path: Path):
        cfg = _make_cfg(species=None)
        model = MultiSpeciesModel(seq_len=SEQ_LEN)
        seq_data = SequenceData.from_model(["A" * SEQ_LEN], model=model)

        with pytest.raises(ValueError, match="species"):
            run_interpretation(cfg, model=model, seq_data=seq_data, output_dir=tmp_path)

    def test_multi_species_model_rejects_unknown_species(self, tmp_path: Path):
        cfg = _make_cfg(species="unknown")
        model = MultiSpeciesModel(seq_len=SEQ_LEN)
        seq_data = SequenceData.from_model(["A" * SEQ_LEN], model=model)

        with pytest.raises(ValueError, match="not available"):
            run_interpretation(cfg, model=model, seq_data=seq_data, output_dir=tmp_path)


class TestRunResult:
    def test_result_records_provenance_and_artifact_manifest(self, monkeypatch, model, seq_data, tmp_path: Path):
        cfg = _make_cfg()

        def _noop(*args, **kwargs):
            return None

        monkeypatch.setattr("regrex.inference_tasks.interpretation.run_contributions", _noop)

        result = run_interpretation(cfg, model=model, seq_data=seq_data, output_dir=tmp_path)

        assert result.task == "contributions"
        assert result.output_dir == tmp_path
        assert result.artifacts == {"provenance": tmp_path / "provenance.json"}
        assert (tmp_path / "provenance.json").exists()
        assert result.provenance.artifacts == {"provenance": str(tmp_path / "provenance.json")}
        assert result.config["name"] == "interpret"

    def test_parameterless_model_uses_requested_device_in_provenance(
        self, monkeypatch, model, seq_data, tmp_path: Path
    ):
        cfg = _make_cfg()
        monkeypatch.setattr(model, "parameters", lambda: iter(()))
        monkeypatch.setattr("regrex.inference_tasks.interpretation.run_contributions", lambda *_args: None)

        result = run_interpretation(cfg, model=model, seq_data=seq_data, output_dir=tmp_path)

        assert result.provenance.device == "cpu"
