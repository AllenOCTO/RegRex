"""Tests for the inference script (data loading, encoding, task runners)."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.inference import (
    load_sequences_from_tabular,
    run_contributions,
    run_embeddings,
)
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX

# Re-use the ConvScalarModel from interpretation tests — it has hookable layers
from tests.interpretation.conftest import ConvScalarModel

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SEQ_LEN = 64
NUM_TRACKS = 3


@pytest.fixture()
def conv_model():
    """Small hookable model with input_length=64."""
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    model.eval()
    return model


@pytest.fixture()
def sample_tsv(tmp_path: Path) -> Path:
    """Create a small TSV file with sequences and metadata."""
    df = pd.DataFrame(
        {
            "sequence": ["ACGT" * 10, "TTTT" * 10, "GGCC" * 10],
            "label": ["on_target", "off_target", "on_target"],
            "species": ["human", "human", "mouse"],
        }
    )
    tsv_path = tmp_path / "test_seqs.tsv"
    df.to_csv(tsv_path, sep="\t", index=False)
    return tsv_path


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Create a small CSV file with sequences."""
    df = pd.DataFrame(
        {
            "enhancer_seq": ["ACGTACGT", "NNNNACGT"],
            "cell_type": ["neuron", "glia"],
        }
    )
    csv_path = tmp_path / "test_seqs.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


# ---------------------------------------------------------------------------
# load_sequences_from_tabular
# ---------------------------------------------------------------------------


class TestLoadSequencesFromTabular:
    def test_loads_tsv(self, sample_tsv: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "file_path": str(sample_tsv),
                "separator": "\t",
                "sequence_column": "sequence",
                "max_sequences": None,
            }
        )
        df = load_sequences_from_tabular(cfg)
        assert len(df) == 3
        assert "sequence" in df.columns

    def test_loads_csv(self, sample_csv: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "file_path": str(sample_csv),
                "separator": ",",
                "sequence_column": "enhancer_seq",
                "max_sequences": None,
            }
        )
        df = load_sequences_from_tabular(cfg)
        assert len(df) == 2

    def test_max_sequences(self, sample_tsv: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "file_path": str(sample_tsv),
                "separator": "\t",
                "sequence_column": "sequence",
                "max_sequences": 2,
            }
        )
        df = load_sequences_from_tabular(cfg)
        assert len(df) == 2

    def test_missing_column_raises(self, sample_tsv: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "file_path": str(sample_tsv),
                "separator": "\t",
                "sequence_column": "nonexistent",
                "max_sequences": None,
            }
        )
        with pytest.raises(ValueError, match="nonexistent"):
            load_sequences_from_tabular(cfg)

    def test_drops_na_sequences(self, tmp_path: Path):
        from omegaconf import OmegaConf

        df = pd.DataFrame({"sequence": ["ACGT", None, "TTTT"]})
        tsv_path = tmp_path / "with_na.tsv"
        df.to_csv(tsv_path, sep="\t", index=False)

        cfg = OmegaConf.create(
            {
                "file_path": str(tsv_path),
                "separator": "\t",
                "sequence_column": "sequence",
                "max_sequences": None,
            }
        )
        result = load_sequences_from_tabular(cfg)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# SequenceData.from_model (encoding + padding via class-based API)
# ---------------------------------------------------------------------------


class TestSequenceDataFromModel:
    def test_pads_short_sequences(self, conv_model):
        seqs = ["ACGT"]  # length 4
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        tensor = seq_data.integer_encoded
        assert tensor.shape == (1, SEQ_LEN)
        # Middle positions should be 0,1,2,3 (ACGT)
        pad_left = (SEQ_LEN - 4) // 2
        assert tensor[0, pad_left].item() == 0  # A
        assert tensor[0, pad_left + 1].item() == 1  # C
        assert tensor[0, pad_left + 2].item() == 2  # G
        assert tensor[0, pad_left + 3].item() == 3  # T
        # Padding positions should be PADDING_INDEX
        assert tensor[0, 0].item() == PADDING_INDEX
        assert tensor[0, -1].item() == PADDING_INDEX

    def test_crops_long_sequences(self, conv_model):
        # Sequence longer than input_length → centre-crop
        seqs = ["ACGT" * (SEQ_LEN // 2)]  # length SEQ_LEN * 2
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        tensor = seq_data.integer_encoded
        assert tensor.shape == (1, SEQ_LEN)
        # No padding should be present
        assert (tensor != PADDING_INDEX).all()

    def test_exact_length(self, conv_model):
        seqs = ["ACGT" * (SEQ_LEN // 4)]  # length SEQ_LEN
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        tensor = seq_data.integer_encoded
        assert tensor.shape == (1, SEQ_LEN)
        assert (tensor != PADDING_INDEX).all()

    def test_multiple_sequences(self, conv_model):
        seqs = ["ACGT", "TTTT", "GGCC"]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        assert seq_data.integer_encoded.shape == (3, SEQ_LEN)

    def test_handles_n_bases(self, conv_model):
        seqs = ["ACNGT"]  # N=4
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        tensor = seq_data.integer_encoded
        pad_left = (SEQ_LEN - 5) // 2
        assert tensor[0, pad_left + 2].item() == 4  # N

    def test_output_dtype(self, conv_model):
        seq_data = SequenceData.from_model(["ACGT"], model=conv_model)
        assert seq_data.integer_encoded.dtype == torch.int64


# ---------------------------------------------------------------------------
# run_embeddings
# ---------------------------------------------------------------------------


class TestRunEmbeddings:
    def test_embeddings_basic(self, conv_model, tmp_path: Path):
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 5
        meta = pd.DataFrame({"sequence": seqs, "label": ["a", "b", "c", "d", "e"]})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": ["label"],
                },
                "embeddings": {
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 5, "min_dist": 0.3, "color_by": []},
                },
                "save_embeddings": True,
                "seed": 42,
            }
        )

        emb = run_embeddings(conv_model, seq_data, cfg, tmp_path)
        assert emb.shape[0] == 5
        assert emb.ndim == 2
        assert (tmp_path / "embeddings.pt").exists()
        assert (tmp_path / "metadata_with_embeddings.tsv").exists()

    def test_embeddings_with_default_species(self, conv_model, tmp_path: Path):
        """Top-level species is used when species_column is not set."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": "human",
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "embeddings": {
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 3, "min_dist": 0.1, "color_by": []},
                },
                "save_embeddings": False,
                "seed": 42,
            }
        )

        # ConvScalarModel ignores species, so this just checks the
        # value flows through without error.
        emb = run_embeddings(conv_model, seq_data, cfg, tmp_path)
        assert emb.shape[0] == 3

    def test_embeddings_with_species_column(self, tmp_path: Path):
        """Multi-species routing: each species value goes to its own head.

        Since ConvScalarModel ignores species, we just check it doesn't
        crash and processes all sequences."""
        from omegaconf import OmegaConf

        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
        model.eval()

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 4
        meta = pd.DataFrame({"sequence": seqs, "species": ["human", "human", "mouse", "mouse"]})
        seq_data = SequenceData.from_model(seqs, model=model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": "species",
                    "metadata_columns": [],
                },
                "embeddings": {
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 2, "min_dist": 0.1, "color_by": []},
                },
                "save_embeddings": False,
                "seed": 42,
            }
        )

        emb = run_embeddings(model, seq_data, cfg, tmp_path)
        assert emb.shape[0] == 4


# ---------------------------------------------------------------------------
# run_contributions
# ---------------------------------------------------------------------------


class TestRunContributions:
    def test_contributions_basic(self, conv_model, tmp_path: Path):
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        meta = pd.DataFrame({"sequence": seqs, "label": ["a", "b", "c"]})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": ["label"],
                },
                "contributions": {
                    "method": "saliency_map",
                    "target_idx": None,
                    "style": "bar",
                    "n_sequences": 2,
                    "batch_size": 2,
                },
            }
        )

        run_contributions(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert (tmp_path / "contributions_1.png").exists()
        # Only asked for 2
        assert not (tmp_path / "contributions_2.png").exists()

    def test_contributions_respects_n_sequences_cap(self, conv_model, tmp_path: Path):
        """When n_sequences > len(sequences), process all without error."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "contributions": {
                    "method": "saliency_map",
                    "target_idx": None,
                    "style": "bar",
                    "n_sequences": 100,
                    "batch_size": 1,
                },
            }
        )

        run_contributions(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert not (tmp_path / "contributions_1.png").exists()
