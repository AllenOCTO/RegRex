"""Tests for the interactive facade (RegRexModel) and InferenceExperiment.

Covers: equivalence between ``RegRexModel.predict`` and ``InferenceExperiment.run``
for the same in-memory model/sequences, metadata-only ``preview()`` (no I/O),
``save_config()`` -> ``from_config_file()`` round-tripping, and that
``regrex/inference.py``'s ``task=predict`` path (now a thin adapter over
``InferenceExperiment``) still produces the same artifacts as calling
``run_predict`` directly.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.sequence_data import SequenceData
from regrex.experiments.inference import InferenceExperiment
from regrex.inference_tasks import run_predict
from regrex.model_facade import RegRexModel
from regrex.utils.sequence_encoding import NUM_BASES
from tests.models.test_prediction import SEQ_LEN, _BinnedModel, _MultiSpeciesModel, _ScalarModel


def _minimal_config(**overrides: object) -> OmegaConf:
    base = {
        "name": "inference_test",
        "seed": 42,
        "species": None,
        "predict": {"batch_size": 2, "show_progress": False},
    }
    base.update(overrides)
    return OmegaConf.create(base)


class TestFromInputs:
    def test_builds_config_and_preview_without_creating_output(self, tmp_path: Path) -> None:
        output = tmp_path / "predictions"
        model = _ScalarModel().train()
        experiment = InferenceExperiment.from_inputs(
            model=model, sequences=["ACGT"], output=output, batch_size=3, seed=123, show_progress=False
        )

        assert OmegaConf.to_container(experiment.config, resolve=True) == {
            "name": "inference",
            "task": "predict",
            "seed": 123,
            "species": None,
            "hydra": {"run": {"dir": str(output)}},
            "predict": {"batch_size": 3, "show_progress": False, "save_predictions": True, "save_table": True},
        }
        preview = experiment.preview()
        assert preview.output_dir == output
        assert preview.estimated_work == {"batch_size": 3, "n_sequences": 1}
        assert {item.name for item in preview.non_serializable} == {"model", "sequences"}
        assert not preview.is_headless_safe
        assert not output.exists()
        assert model.training

    @pytest.mark.parametrize("input_kind", ["string", "strings", "tensor", "container"])
    def test_runs_and_reloads_supported_inputs(self, tmp_path: Path, input_kind: str) -> None:
        model = _ScalarModel().eval()
        strings = ["ACGT" * (SEQ_LEN // NUM_BASES)]
        metadata = pd.DataFrame({"label": ["enhancer"]})
        container = SequenceData.from_model(strings, model=model, metadata_df=metadata)
        sequences = {
            "string": strings[0],
            "strings": strings,
            "tensor": container.integer_encoded,
            "container": container,
        }[input_kind]
        experiment = InferenceExperiment.from_inputs(model=model, sequences=sequences, output=str(tmp_path))
        assert experiment.config.predict.batch_size == 8
        saved_path = experiment.save_config(tmp_path / "config.yaml")
        result = experiment.run()
        expected = RegRexModel(model).predict(strings)
        torch.testing.assert_close(result.prediction.predictions, expected.predictions)
        assert result.output_dir == tmp_path
        assert {"predictions", "table", "config", "provenance"} == set(result.artifacts)
        assert result.artifacts["provenance"].exists()
        if input_kind == "container":
            pd.testing.assert_frame_equal(result.prediction.metadata_df, metadata)

        reloaded = InferenceExperiment.from_config_file(saved_path, model=model, sequences=container)
        assert reloaded.experiment_id == experiment.experiment_id
        torch.testing.assert_close(reloaded.run().prediction.predictions, expected.predictions)

    def test_passes_species_and_save_options(self, tmp_path: Path) -> None:
        model = _MultiSpeciesModel().eval()
        strings = ["ACGT" * (SEQ_LEN // NUM_BASES)]
        experiment = InferenceExperiment.from_inputs(
            model=model,
            sequences=strings,
            output=tmp_path,
            species="mouse",
            batch_size=1,
            save_predictions=False,
            save_table=False,
        )
        result = experiment.run()
        expected = RegRexModel(model).predict(strings, species="mouse", batch_size=1)
        torch.testing.assert_close(result.prediction.predictions, expected.predictions)
        assert result.prediction.species == "mouse"
        assert set(result.artifacts) == {"config", "provenance"}

    @pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
    def test_rejects_invalid_batch_size(self, tmp_path: Path, batch_size) -> None:
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            InferenceExperiment.from_inputs(
                model=_ScalarModel(), sequences=["ACGT"], output=tmp_path, batch_size=batch_size
            )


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
    @pytest.mark.parametrize("sequences", [["ACGT" * (SEQ_LEN // NUM_BASES)], []])
    def test_injected_strings_require_reinjection_after_reload(self, tmp_path: Path, sequences: list[str]) -> None:
        cfg = _minimal_config(
            hydra={"run": {"dir": str(tmp_path / "output")}},
            model={"_target_": "tests.models.test_prediction._ScalarModel"},
            data={"source": "tabular", "file_path": str(tmp_path / "different.tsv")},
        )
        experiment = InferenceExperiment(cfg, sequences=sequences)
        preview = experiment.preview()
        assert not preview.is_headless_safe
        assert [item.name for item in preview.non_serializable] == ["sequences"]
        assert "not saved" in preview.non_serializable[0].reason

        saved_path = experiment.save_config(tmp_path / "config.yaml")
        reloaded = InferenceExperiment.from_config_file(saved_path)
        assert OmegaConf.to_container(reloaded.config) == OmegaConf.to_container(cfg)
        assert "n_sequences" not in reloaded.preview().estimated_work

        reinjected = InferenceExperiment.from_config_file(saved_path, sequences=sequences)
        assert not reinjected.preview().is_headless_safe
        assert reinjected.preview().estimated_work["n_sequences"] == len(sequences)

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

    def test_composed_run_writes_readable_provenance(self, tmp_path: Path) -> None:
        experiment = InferenceExperiment.from_config(
            overrides={
                "hydra.run.dir": str(tmp_path),
                "predict.show_progress": False,
                "data.file_path": str(tmp_path / "unused.tsv"),
            },
            model=_ScalarModel().eval(),
            sequences=["ACGT" * (SEQ_LEN // NUM_BASES)],
        )
        assert OmegaConf.is_missing(experiment.config.hydra.runtime, "output_dir")
        result = experiment.run()

        provenance = json.loads(result.artifacts["provenance"].read_text())
        assert result.prediction.n_sequences == 1
        assert provenance["experiment_id"] == result.experiment_id
        assert provenance["config"]["hydra"]["runtime"]["output_dir"] == "???"
        assert provenance["config"]["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
        assert all(path.exists() for path in result.artifacts.values())

    @pytest.mark.parametrize(
        ("save_predictions", "save_table"), [(False, False), (False, True), (True, False), (True, True)]
    )
    def test_reused_directory_excludes_disabled_artifacts(
        self, tmp_path: Path, save_predictions: bool, save_table: bool
    ) -> None:
        cfg = _minimal_config(hydra={"run": {"dir": str(tmp_path)}})
        cfg.predict.save_predictions = save_predictions
        cfg.predict.save_table = save_table
        cfg.predict.predictions_filename = "custom_predictions.pt"
        cfg.predict.table_filename = "custom_table.tsv"
        predictions_path = tmp_path / cfg.predict.predictions_filename
        table_path = tmp_path / cfg.predict.table_filename
        predictions_path.write_bytes(b"previous predictions")
        table_path.write_text("previous table")

        result = InferenceExperiment(
            cfg, model=_ScalarModel().eval(), sequences=["ACGT" * (SEQ_LEN // NUM_BASES)]
        ).run()

        provenance = json.loads(result.artifacts["provenance"].read_text())
        assert result.output_dir == tmp_path
        for name, enabled in [("predictions", save_predictions), ("table", save_table)]:
            assert (name in result.artifacts) == enabled
            assert (name in result.provenance.artifacts) == enabled
            assert (name in provenance["artifacts"]) == enabled
        assert {"config", "provenance"}.issubset(result.artifacts)
        if not save_predictions:
            assert predictions_path.read_bytes() == b"previous predictions"
        if not save_table:
            assert table_path.read_text() == "previous table"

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
