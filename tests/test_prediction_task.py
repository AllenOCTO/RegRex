"""Tests for the plain prediction task runner."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.inference_inputs import load_seq_data
from regrex.data.sequence_data import SequenceData
from regrex.inference_tasks import run_predict
from regrex.models.base import BaseModel
from regrex.utils.sequence_encoding import NUM_BASES
from tests.models.test_prediction import SEQ_LEN, _BinnedModel, _CroppedModel, _ScalarModel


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
        assert saved_cfg.output_offset == payload["output_offset"] == 0

    @pytest.mark.parametrize("model_type", [_BinnedModel, _CroppedModel])
    def test_writes_long_table_for_binned_model(
        self, tmp_path: Path, seq_tensor: torch.Tensor, model_type: type[BaseModel]
    ) -> None:
        model = model_type().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(seq_tensor, model=model)
        result = run_predict(model, seq_data, _cfg(), tmp_path)

        table = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
        assert len(table) == result.n_sequences * result.output_bins * result.num_tracks
        assert {"bin_index", "bin_start", "bin_end", "target", "prediction"}.issubset(table.columns)
        assert table["bin_start"].min() == result.output_offset
        assert table["bin_end"].max() == model.input_length - result.output_offset

        payload = torch.load(tmp_path / "predictions.pt", weights_only=True)
        saved_cfg = OmegaConf.load(tmp_path / "predict_config.yaml")
        assert saved_cfg.output_offset == payload["output_offset"] == result.output_offset

    @pytest.mark.parametrize("source", ["fasta", "tsv"])
    @pytest.mark.parametrize("model_type", [_ScalarModel, _BinnedModel])
    def test_input_identifiers_survive_export(self, tmp_path: Path, source: str, model_type: type[BaseModel]) -> None:
        identifiers = ["enhancer_A", "enhancer_B"]
        input_path = tmp_path / f"input.{source}"
        if source == "fasta":
            input_path.write_text(">enhancer_A\nACGT\n>enhancer_B\nTGCA\n")
        else:
            pd.DataFrame({"sequence_id": identifiers, "sequence": ["ACGT", "TGCA"]}).to_csv(
                input_path, sep="\t", index=False
            )
        cfg = _cfg()
        cfg.data = {
            "source": source,
            "file_path": str(input_path),
            "sequence_column": "sequence",
            "separator": "\t",
            "max_sequences": None,
        }
        model = model_type().eval()
        seq_data = load_seq_data(cfg, model)
        output_dir = tmp_path / "artifacts"
        result = run_predict(model, seq_data, cfg, output_dir)

        table = pd.read_csv(output_dir / "predictions.tsv", sep="\t")
        assert result.sequence_ids == identifiers
        assert table["sequence_id"].drop_duplicates().tolist() == identifiers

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
