"""Tests for the inference script (data loading, encoding, task runners)."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from enhancerdesigner.inference import (
    encode_and_pad,
    load_sequences_from_tabular,
    run_contributions,
    run_embeddings,
    run_genomic_region,
    run_seqlets,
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
# encode_and_pad
# ---------------------------------------------------------------------------


class TestEncodeAndPad:
    def test_pads_short_sequences(self):
        seqs = ["ACGT"]  # length 4
        tensor = encode_and_pad(seqs, target_length=10)
        assert tensor.shape == (1, 10)
        # Middle positions should be 0,1,2,3 (ACGT)
        pad_left = (10 - 4) // 2  # 3
        assert tensor[0, pad_left].item() == 0  # A
        assert tensor[0, pad_left + 1].item() == 1  # C
        assert tensor[0, pad_left + 2].item() == 2  # G
        assert tensor[0, pad_left + 3].item() == 3  # T
        # Padding positions should be PADDING_INDEX
        assert tensor[0, 0].item() == PADDING_INDEX
        assert tensor[0, -1].item() == PADDING_INDEX

    def test_crops_long_sequences(self):
        # Sequence of length 20, target 10 → centre-crop
        seqs = ["ACGT" * 5]  # length 20
        tensor = encode_and_pad(seqs, target_length=10)
        assert tensor.shape == (1, 10)
        # No padding should be present
        assert (tensor != PADDING_INDEX).all()

    def test_exact_length(self):
        seqs = ["ACGTACGT"]  # length 8
        tensor = encode_and_pad(seqs, target_length=8)
        assert tensor.shape == (1, 8)
        assert (tensor != PADDING_INDEX).all()

    def test_multiple_sequences(self):
        seqs = ["ACGT", "TTTT", "GGCC"]
        tensor = encode_and_pad(seqs, target_length=10)
        assert tensor.shape == (3, 10)

    def test_handles_n_bases(self):
        seqs = ["ACNGT"]  # N=4
        tensor = encode_and_pad(seqs, target_length=8)
        pad_left = (8 - 5) // 2  # 1
        assert tensor[0, pad_left + 2].item() == 4  # N

    def test_output_dtype(self):
        tensor = encode_and_pad(["ACGT"], target_length=10)
        assert tensor.dtype == torch.int64


# ---------------------------------------------------------------------------
# run_embeddings
# ---------------------------------------------------------------------------


class TestRunEmbeddings:
    def test_embeddings_basic(self, conv_model, tmp_path: Path):
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 5
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs, "label": ["a", "b", "c", "d", "e"]})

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

        emb = run_embeddings(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert emb.shape[0] == 5
        assert emb.ndim == 2
        assert (tmp_path / "embeddings.pt").exists()
        assert (tmp_path / "metadata_with_embeddings.tsv").exists()

    def test_embeddings_with_default_species(self, conv_model, tmp_path: Path):
        """Top-level species is used when species_column is not set."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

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
        emb = run_embeddings(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert emb.shape[0] == 3

    def test_embeddings_with_species_column(self, tmp_path: Path):
        """Multi-species routing: each species value goes to its own head.

        Since ConvScalarModel ignores species, we just check it doesn't
        crash and processes all sequences."""
        from omegaconf import OmegaConf

        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
        model.eval()

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 4
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs, "species": ["human", "human", "mouse", "mouse"]})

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

        emb = run_embeddings(model, sequences, meta, cfg, "cpu", tmp_path)
        assert emb.shape[0] == 4


# ---------------------------------------------------------------------------
# run_contributions
# ---------------------------------------------------------------------------


class TestRunContributions:
    def test_contributions_basic(self, conv_model, tmp_path: Path):
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs, "label": ["a", "b", "c"]})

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

        run_contributions(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert (tmp_path / "contributions_1.png").exists()
        # Only asked for 2
        assert not (tmp_path / "contributions_2.png").exists()

    def test_contributions_respects_n_sequences_cap(self, conv_model, tmp_path: Path):
        """When n_sequences > len(sequences), process all without error."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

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

        run_contributions(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert not (tmp_path / "contributions_1.png").exists()

    def test_contributions_tangermeme_backend(self, conv_model, tmp_path: Path):
        """Test contributions with tangermeme backend (deep_lift_shap)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 2
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "contributions": {
                    "backend": "tangermeme",
                    "target_idx": 0,
                    "style": "logo",
                    "n_sequences": 2,
                    "batch_size": 1,
                    "n_shuffles": 2,  # Small for speed
                    "random_state": 42,
                },
            }
        )

        run_contributions(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert (tmp_path / "contributions_1.png").exists()

    def test_contributions_gradient_backend_explicit(self, conv_model, tmp_path: Path):
        """Test contributions with explicitly set gradient backend."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "contributions": {
                    "backend": "gradient",
                    "method": "integrated_grad",
                    "target_idx": 0,
                    "style": "bar",
                    "n_sequences": 1,
                    "batch_size": 1,
                },
            }
        )

        run_contributions(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "contributions_0.png").exists()


# ---------------------------------------------------------------------------
# run_seqlets
# ---------------------------------------------------------------------------


class TestRunSeqlets:
    def test_seqlets_basic(self, conv_model, tmp_path: Path):
        """Test basic seqlets analysis without motif annotation."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "seqlets": {
                    "target_idx": 0,
                    "n_sequences": 1,
                    "n_shuffles": 2,  # Small for speed
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": False,
                    "plot_top_n": 5,
                },
            }
        )

        run_seqlets(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "seqlets.csv").exists()

    def test_seqlets_with_visualization(self, conv_model, tmp_path: Path):
        """Test seqlets with visualization enabled."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame({"sequence": seqs})

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "seqlets": {
                    "target_idx": 0,
                    "n_sequences": 1,
                    "n_shuffles": 2,
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": True,
                    "plot_top_n": 2,
                },
            }
        )

        run_seqlets(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        assert (tmp_path / "seqlets.csv").exists()
        # Visualization files depend on seqlets being found
        # (may or may not exist depending on attributions)


# ---------------------------------------------------------------------------
# run_genomic_region
# ---------------------------------------------------------------------------


class TestRunGenomicRegion:
    def test_genomic_region_minimal(self, conv_model, tmp_path: Path):
        """Test genomic region visualization with minimal config (no annotation files)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame(
            {
                "sequence": seqs,
                "chromosome": ["chr1"],
                "start": [1000],
                "end": [1000 + SEQ_LEN],
            }
        )

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "genomic_region": {
                    "n_regions": 1,
                    "target_idx": 0,
                    "compute_attributions": False,  # Skip for speed
                    "n_shuffles": 2,
                    "random_state": 42,
                    "chromosome_column": "chromosome",
                    "start_column": "start",
                    "end_column": "end",
                    "fasta_file": None,
                    "bigwig_file": None,
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": None,
                },
                "analysis": {
                    "visualization": {
                        "output_file": "genomic_region_plot.png",
                        "dpi": 100,
                        "figsize_width": 10,
                        "figsize_per_track": 1.5,
                        "show_target": True,
                        "show_prediction": True,
                        "show_attribution": False,
                        "show_genes": False,
                        "show_phylop": False,
                        "show_enhancers": False,
                        "gene_track": {
                            "show_gene_names": True,
                            "font_size": 8,
                            "max_gene_name_length": 20,
                        },
                        "attribution_track": {
                            "plot_type": "line",
                            "color": "purple",
                        },
                    }
                },
            }
        )

        # This will call plot_genomic_region internally
        # We're just testing that it doesn't crash
        run_genomic_region(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        # Check that the output file was created
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_with_attributions(self, conv_model, tmp_path: Path):
        """Test genomic region visualization with attribution computation."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        sequences = encode_and_pad(seqs, SEQ_LEN)
        meta = pd.DataFrame(
            {
                "sequence": seqs,
                "chromosome": ["chr1"],
                "start": [1000],
                "end": [1000 + SEQ_LEN],
            }
        )

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "genomic_region": {
                    "n_regions": 1,
                    "target_idx": 0,
                    "compute_attributions": True,
                    "n_shuffles": 2,  # Small for speed
                    "random_state": 42,
                    "chromosome_column": "chromosome",
                    "start_column": "start",
                    "end_column": "end",
                    "fasta_file": None,
                    "bigwig_file": None,
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": None,
                },
                "analysis": {
                    "visualization": {
                        "output_file": "genomic_region_plot.png",
                        "dpi": 100,
                        "figsize_width": 10,
                        "figsize_per_track": 1.5,
                        "show_target": True,
                        "show_prediction": True,
                        "show_attribution": True,
                        "show_genes": False,
                        "show_phylop": False,
                        "show_enhancers": False,
                        "gene_track": {
                            "show_gene_names": True,
                            "font_size": 8,
                            "max_gene_name_length": 20,
                        },
                        "attribution_track": {
                            "plot_type": "line",
                            "color": "purple",
                        },
                    }
                },
            }
        )

        run_genomic_region(conv_model, sequences, meta, cfg, "cpu", tmp_path)
        # Function should complete without raising exceptions
        assert (tmp_path / "genomic_region_plot.png").exists()

