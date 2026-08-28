"""Tests for the shared plain-prediction compute core."""

import pandas as pd
import pytest
import torch
import torch.nn as nn

from regrex.data.sequence_data import SequenceData
from regrex.models.base import BaseModel
from regrex.models.prediction import PredictionResult, predict_sequences
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot

SEQ_LEN = 32
BIN_SIZE = 8


class _ScalarModel(BaseModel):
    """Scalar model: one-hot (B, L, 4) -> (B, 1, C)."""

    def __init__(self, seq_len: int = SEQ_LEN, num_tracks: int = 3) -> None:
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"track_{i}" for i in range(num_tracks)]
        self.linear = nn.Linear(seq_len * NUM_BASES, num_tracks, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # noqa: ARG002
        return self.linear(x.reshape(x.shape[0], -1)).unsqueeze(1)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1


class _BinnedModel(BaseModel):
    """Binned model: one-hot (B, L, 4) -> (B, L // bin_size, C)."""

    def __init__(self, seq_len: int = SEQ_LEN, num_tracks: int = 2) -> None:
        super().__init__()
        self._seq_len = seq_len
        self._target_names = [f"binned_{i}" for i in range(num_tracks)]
        self.proj = nn.Linear(NUM_BASES * BIN_SIZE, num_tracks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # noqa: ARG002
        batch = x.shape[0]
        pooled = x.reshape(batch, self.output_bins, BIN_SIZE * NUM_BASES)
        return self.proj(pooled)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return BIN_SIZE

    @property
    def output_bins(self) -> int:
        return self._seq_len // BIN_SIZE


class _MultiSpeciesModel(_ScalarModel):
    """Scalar model with species-keyed heads."""

    def __init__(self) -> None:
        super().__init__(num_tracks=2)
        self._names = {"human": ["h_0", "h_1"], "mouse": ["m_0", "m_1"]}

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        out = self.linear(x.reshape(x.shape[0], -1)).unsqueeze(1)
        return out if species == "human" else out * 2.0

    @property
    def target_names(self) -> dict[str, list[str]]:
        return self._names


@pytest.fixture()
def sequences() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randint(0, NUM_BASES, (7, SEQ_LEN))


class TestPredictSequences:
    def test_matches_direct_forward(self, sequences: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        result = predict_sequences(model, sequences, batch_size=3)
        with torch.no_grad():
            expected = model.forward_onehot(indices_to_onehot(sequences).float())
        torch.testing.assert_close(result.predictions, expected)

    def test_batching_invariant_to_batch_size(self, sequences: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        full = predict_sequences(model, sequences, batch_size=len(sequences))
        # 7 sequences with batch_size=3 exercises a short final batch of 1
        chunked = predict_sequences(model, sequences, batch_size=3)
        torch.testing.assert_close(full.predictions, chunked.predictions)
        assert chunked.n_sequences == len(sequences)

    def test_binned_output_shape_and_names(self, sequences: torch.Tensor) -> None:
        model = _BinnedModel().eval()
        result = predict_sequences(model, sequences, batch_size=4)
        assert result.predictions.shape == (len(sequences), SEQ_LEN // BIN_SIZE, 2)
        assert result.target_names == ["binned_0", "binned_1"]
        assert not result.is_scalar

    def test_scalar_output_keeps_bin_axis(self, sequences: torch.Tensor) -> None:
        result = predict_sequences(_ScalarModel().eval(), sequences, batch_size=2)
        assert result.predictions.shape == (len(sequences), 1, 3)
        assert result.is_scalar

    def test_accepts_string_sequences(self) -> None:
        result = predict_sequences(_ScalarModel().eval(), ["ACGT" * (SEQ_LEN // 4)], batch_size=1)
        assert result.predictions.shape == (1, 1, 3)

    def test_accepts_sequence_data_container(self, sequences: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        seq_data = SequenceData.from_integer_encoded_with_model(
            sequences, model=model, metadata_df=pd.DataFrame({"label": list("abcdefg")})
        )
        result = predict_sequences(model, seq_data, batch_size=4)
        assert result.metadata_df is not None
        assert list(result.metadata_df["label"]) == list("abcdefg")

    def test_wrong_input_length_raises(self) -> None:
        model = _ScalarModel().eval()
        with pytest.raises(ValueError, match="input_length"):
            predict_sequences(model, torch.zeros(2, SEQ_LEN + 1, dtype=torch.long), batch_size=2)

    def test_invalid_batch_size_raises(self, sequences: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            predict_sequences(_ScalarModel().eval(), sequences, batch_size=0)

    def test_device_is_respected_on_cpu(self, sequences: torch.Tensor) -> None:
        result = predict_sequences(_ScalarModel().eval(), sequences, batch_size=2, device="cpu")
        assert result.predictions.device.type == "cpu"
        assert result.provenance["device"] == "cpu"

    def test_model_training_mode_restored(self, sequences: torch.Tensor) -> None:
        model = _ScalarModel().train()
        predict_sequences(model, sequences, batch_size=2)
        assert model.training

    def test_predictions_are_detached(self, sequences: torch.Tensor) -> None:
        result = predict_sequences(_ScalarModel().eval(), sequences, batch_size=2)
        assert not result.predictions.requires_grad


class TestSpeciesHandling:
    def test_missing_species_raises_actionable_error(self, sequences: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="multiple species heads"):
            predict_sequences(_MultiSpeciesModel().eval(), sequences, batch_size=2)

    def test_unknown_species_raises(self, sequences: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="not available"):
            predict_sequences(_MultiSpeciesModel().eval(), sequences, batch_size=2, species="fly")

    def test_selected_head_drives_names_and_values(self, sequences: torch.Tensor) -> None:
        model = _MultiSpeciesModel().eval()
        human = predict_sequences(model, sequences, batch_size=3, species="human")
        mouse = predict_sequences(model, sequences, batch_size=3, species="mouse")
        assert human.target_names == ["h_0", "h_1"]
        assert mouse.target_names == ["m_0", "m_1"]
        assert human.species == "human"
        torch.testing.assert_close(mouse.predictions, human.predictions * 2.0)


class TestPredictionResultTables:
    def test_scalar_frame_schema_and_values(self, sequences: torch.Tensor) -> None:
        model = _ScalarModel().eval()
        result = predict_sequences(model, sequences, batch_size=4)
        frame = result.to_frame()
        assert list(frame.columns)[:1] == ["sequence_index"]
        assert set(result.target_names).issubset(frame.columns)
        assert len(frame) == len(sequences)
        torch.testing.assert_close(
            torch.tensor(frame["track_0"].to_numpy(), dtype=torch.float32),
            result.predictions[:, 0, 0],
        )

    def test_long_frame_schema_and_values(self, sequences: torch.Tensor) -> None:
        model = _BinnedModel().eval()
        result = predict_sequences(model, sequences, batch_size=4)
        frame = result.to_frame()
        assert {"bin_index", "bin_start", "bin_end", "target", "prediction"}.issubset(frame.columns)
        assert len(frame) == result.n_sequences * result.output_bins * result.num_tracks
        assert frame["bin_start"].max() == (result.output_bins - 1) * BIN_SIZE
        assert frame["bin_end"].max() == result.output_bins * BIN_SIZE

        row = frame.iloc[5]
        expected = result.predictions[
            int(row["sequence_index"]),
            int(row["bin_index"]),
            result.target_names.index(row["target"]),
        ]
        assert row["prediction"] == pytest.approx(float(expected))

    def test_scalar_frame_rejects_binned_result(self, sequences: torch.Tensor) -> None:
        result = predict_sequences(_BinnedModel().eval(), sequences, batch_size=4)
        with pytest.raises(ValueError, match="scalar model"):
            result.to_scalar_frame()

    def test_target_name_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="target_names"):
            PredictionResult(predictions=torch.zeros(2, 1, 3), target_names=["only_one"])

    def test_non_canonical_shape_raises(self) -> None:
        with pytest.raises(ValueError, match=r"\(N, output_bins, C\)"):
            PredictionResult(predictions=torch.zeros(2, 3), target_names=["a", "b", "c"])
