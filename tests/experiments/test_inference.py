"""Tests for the interactive facade (RegRexModel) and InferenceExperiment.

Covers: equivalence between ``RegRexModel.predict`` and ``InferenceExperiment.run``
for the same in-memory model/sequences, metadata-only ``preview()`` (no I/O),
``save_config()`` -> ``from_config_file()`` round-tripping, and that
``regrex/inference.py``'s ``task=predict`` path (now a thin adapter over
``InferenceExperiment``) still produces the same artifacts as calling
``run_predict`` directly.
"""

from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

from regrex.experiments.inference import InferenceExperiment
from regrex.inference_tasks import run_predict
from regrex.model_facade import RegRexModel
from regrex.utils.sequence_encoding import NUM_BASES
from tests.models.test_prediction import SEQ_LEN, _BinnedModel, _ScalarModel


def _minimal_config(**overrides: object) -> OmegaConf:
    base = {
        "name": "inference_test",
        "seed": 42,
        "species": None,
        "predict": {"batch_size": 2, "show_progress": False},
    }
    base.update(overrides)
    return OmegaConf.create(base)


class TestFacadeExperimentEquivalence:
    """RegRexModel.predict and InferenceExperiment.run must agree exactly."""

    def test_predictions_match_for_scalar_model(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        model = _ScalarModel().eval()
        torch.manual_seed(0)
        sequences = torch.randint(0, NUM_BASES, (6, SEQ_LEN))

        facade_result = RegRexModel(model).predict(sequences, batch_size=2)
        experiment_result = InferenceExperiment(_minimal_config(), model=model, sequences=sequences).run()

        torch.testing.assert_close(facade_result.predictions, experiment_result.prediction.predictions)
        assert facade_result.target_names == experiment_result.prediction.target_names
        assert experiment_result.prediction.species == facade_result.species

    def test_predictions_match_for_binned_model(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        model = _BinnedModel().eval()
        torch.manual_seed(1)
        sequences = torch.randint(0, NUM_BASES, (4, SEQ_LEN))

        facade_result = RegRexModel(model).predict(sequences, batch_size=3)
        experiment_result = InferenceExperiment(_minimal_config(), model=model, sequences=sequences).run()

        torch.testing.assert_close(facade_result.predictions, experiment_result.prediction.predictions)


class TestPreviewNoIO:
    """preview() must never instantiate the model or touch sequence files."""

    def test_config_only_preview_does_not_raise(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        cfg = _minimal_config(
            model={"_target_": "does.not.exist.Model"},
            data={"source": "tabular", "file_path": str(tmp_path / "missing.tsv")},
        )
        preview = InferenceExperiment(cfg).preview()

        assert preview.resolved_choices["model"] == "does.not.exist.Model"
        assert preview.resolved_choices["data_source"] == "tabular"
        assert preview.non_serializable == ()
        assert "n_sequences" not in preview.estimated_work
        assert preview.estimated_work["batch_size"] == 2

    def test_injected_live_objects_are_reported_non_serializable(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        model = _ScalarModel().eval()
        sequences = torch.randint(0, NUM_BASES, (3, SEQ_LEN))
        preview = InferenceExperiment(_minimal_config(), model=model, sequences=sequences).preview()

        names = {item.name for item in preview.non_serializable}
        assert names == {"model", "sequences"}
        assert preview.estimated_work["n_sequences"] == 3

    def test_preview_is_stable_across_calls(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        experiment = InferenceExperiment(_minimal_config())
        assert experiment.preview().experiment_id == experiment.preview().experiment_id


class TestSaveConfigRoundtrip:
    def test_from_config_file_preserves_experiment_id(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        experiment = InferenceExperiment(_minimal_config(model={"_target_": "does.not.exist.Model"}))
        saved_path = experiment.save_config(tmp_path / "config.yaml")

        reloaded = InferenceExperiment.from_config_file(saved_path)

        assert saved_path.exists()
        assert reloaded.experiment_id == experiment.experiment_id
        assert OmegaConf.to_container(reloaded.config) == OmegaConf.to_container(experiment.config)


class TestCliCompatibility:
    """The task=predict thin adapter must reuse run_predict unchanged."""

    def test_experiment_run_matches_direct_run_predict(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        model = _ScalarModel().eval()
        torch.manual_seed(2)
        sequences = torch.randint(0, NUM_BASES, (5, SEQ_LEN))

        from regrex.models.prediction import as_sequence_data

        seq_data = as_sequence_data(sequences, model)

        direct_dir = tmp_path / "direct"
        cfg = _minimal_config()
        direct_result = run_predict(model, seq_data, cfg, direct_dir)

        experiment_result = InferenceExperiment(cfg, model=model, sequences=sequences).run()

        torch.testing.assert_close(direct_result.predictions, experiment_result.prediction.predictions)
        direct_table = pd.read_csv(direct_dir / "predictions.tsv", sep="\t")
        experiment_table = pd.read_csv(experiment_result.output_dir / "predictions.tsv", sep="\t")
        pd.testing.assert_frame_equal(direct_table, experiment_table)
        # The experiment additionally writes a provenance record; run_predict does not.
        assert "provenance" in experiment_result.artifacts
        assert (experiment_result.output_dir / "provenance.json").exists()

    def test_run_seeds_before_model_resolution(self, tmp_path: Path, monkeypatch) -> None:
        cfg = _minimal_config()
        cfg.seed = 123
        observed: list[float] = []

        def resolve_model(_self):
            observed.append(torch.rand(1).item())
            return _ScalarModel().eval()

        monkeypatch.setattr(InferenceExperiment, "_resolve_model", resolve_model)
        monkeypatch.setenv("HYDRA_OUTPUT_DIR", str(tmp_path))
        sequences = torch.zeros((1, SEQ_LEN), dtype=torch.long)

        InferenceExperiment(cfg, sequences=sequences).run()
        torch.manual_seed(123)

        assert observed == [torch.rand(1).item()]
