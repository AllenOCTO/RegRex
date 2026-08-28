"""Tests for the plain prediction task runner."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.sequence_data import SequenceData
from regrex.inference_tasks import run_predict
from regrex.utils.sequence_encoding import NUM_BASES
from tests.models.test_prediction import SEQ_LEN, _BinnedModel, _ScalarModel


@pytest.fixture()
def seq_tensor() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, NUM_BASES, (5, SEQ_LEN))


def _cfg(**predict_overrides: object) -> DictConfig:
    return OmegaConf.create(
        {
            "species": None,
            "predict": {"batch_size": 2, "show_progress": False, **predict_overrides},
        }
    )


class TestRunPredict:
    def test_writes_artifacts_for_scalar_model(self, tmp_path: Path, seq_tensor: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(
            seq_tensor, model=model, metadata_df=pd.DataFrame({"label": list("abcde")})
        )
        result = run_predict(model, seq_data, _cfg(), tmp_path)

        table = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
        assert len(table) == len(seq_tensor)
        assert "track_0" in table.columns
        assert list(table["label"]) == list("abcde")

        payload = torch.load(tmp_path / "predictions.pt", weights_only=False)
        torch.testing.assert_close(payload["predictions"], result.predictions)
        assert payload["target_names"] == result.target_names

        saved_cfg = OmegaConf.load(tmp_path / "predict_config.yaml")
        assert saved_cfg.n_sequences == len(seq_tensor)
        assert saved_cfg.output_bins == 1

    def test_writes_long_table_for_binned_model(self, tmp_path: Path, seq_tensor: torch.Tensor) -> None:
        model = _BinnedModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(seq_tensor, model=model)
        result = run_predict(model, seq_data, _cfg(), tmp_path)

        table = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
        assert len(table) == result.n_sequences * result.output_bins * result.num_tracks
        assert {"bin_index", "bin_start", "bin_end", "target", "prediction"}.issubset(table.columns)

    def test_saving_can_be_disabled(self, tmp_path: Path, seq_tensor: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(seq_tensor, model=model)
        run_predict(model, seq_data, _cfg(save_predictions=False, save_table=False), tmp_path)
        assert not (tmp_path / "predictions.pt").exists()
        assert not (tmp_path / "predictions.tsv").exists()
        assert (tmp_path / "predict_config.yaml").exists()

    def test_filenames_are_configurable(self, tmp_path: Path, seq_tensor: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(seq_tensor, model=model)
        run_predict(model, seq_data, _cfg(table_filename="custom.tsv"), tmp_path)
        assert (tmp_path / "custom.tsv").exists()

    def test_missing_predict_section_uses_defaults(self, tmp_path: Path, seq_tensor: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(seq_tensor, model=model)
        result = run_predict(model, seq_data, OmegaConf.create({"species": None}), tmp_path)
        assert result.n_sequences == len(seq_tensor)
        assert (tmp_path / "predictions.tsv").exists()


class TestPredictTaskConfig:
    def test_predict_preset_selects_task(self) -> None:
        cfg = OmegaConf.load(Path(__file__).parents[1] / "conf" / "task" / "predict.yaml")
        assert cfg.task == "predict"
        assert cfg.predict.batch_size >= 1

    def test_embeddings_preset_unchanged(self) -> None:
        cfg = OmegaConf.load(Path(__file__).parents[1] / "conf" / "task" / "embeddings.yaml")
        assert "task" not in cfg
        assert cfg.embeddings.layer == "model.transformer"
