"""Tests for the inference script (data loading, encoding, task runners)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.inputs.sequence_data import SequenceData
from regrex.data.inputs.variant_data import VariantData, _normalise_chrom
from regrex.data.inputs.variant_data import _parse_gwas_allele as _parse_risk_allele
from regrex.inference import _load_seq_data, load_sequences_from_fasta, load_sequences_from_tabular
from regrex.inference_tasks import (
    run_contributions,
    run_embeddings,
    run_genomic_region,
    run_marginalization,
    run_saturation_mutagenesis,
    run_seqlets,
    run_variant_effects,
)
from regrex.utils.sequence_encoding import PADDING_INDEX

# Re-use the ConvScalarModel from interpretation tests — it has hookable layers
from tests.interpretation.conftest import ConvScalarModel, MultiSpeciesModel

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SEQ_LEN = 64
NUM_TRACKS = 3
CONTENT_LEN = 40  # shorter sequence that is centre-padded to SEQ_LEN in the mask tests


class MaskRecordingConvModel(ConvScalarModel):
    """ConvScalarModel that consumes a ``content_mask`` and records every mask it is given.

    Tangermeme-backed tasks must hand the sequence container's mask to the attribution
    adapter; this model shows whether it arrived, and with which values, without mocking.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_masks: list[torch.Tensor | None] = []

    @property
    def consumes_content_mask(self) -> bool:
        return True

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:  # type: ignore[override]
        self.seen_masks.append(None if content_mask is None else content_mask.detach().cpu().clone())
        return super().forward(x)

    def forward_onehot(self, x, species=None, content_mask=None):  # type: ignore[override]
        self.seen_masks.append(None if content_mask is None else content_mask.detach().cpu().clone())
        return super().forward_onehot(x, species=species)


def _padded_seq_data(n: int = 1) -> SequenceData:
    """``n`` sequences of ``CONTENT_LEN`` real bases, centre-padded to ``SEQ_LEN``."""
    seqs = [("ACGT" * (CONTENT_LEN // 4))[i:] + "A" * i for i in range(n)]
    return SequenceData(seqs, input_length=SEQ_LEN, metadata_df=pd.DataFrame({"sequence": seqs}))


def _assert_masks_match(seen: list, expected: torch.Tensor) -> None:
    """Every evaluated batch carried the container's mask, row for row."""
    assert seen, "the model never received a call"
    for mask in seen:
        assert mask is not None, "content_mask was dropped on the way to the model"
        assert torch.equal(mask, expected.expand(mask.shape[0], -1)), "a batch travelled with a different mask"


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


@pytest.fixture()
def sample_fasta(tmp_path: Path) -> Path:
    """Create a small FASTA file with three sequences."""
    fasta_path = tmp_path / "test_seqs.fasta"
    fasta_path.write_text(
        ">seq1 first sequence\nACGTACGT\n>seq2 second sequence\nTTGGCCAA\n>seq3 third sequence\nGGGGCCCC\n"
    )
    return fasta_path


# ---------------------------------------------------------------------------
# load_sequences_from_fasta
# ---------------------------------------------------------------------------


class TestLoadSequencesFromFasta:
    def test_loads_sequences(self, sample_fasta: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"file_path": str(sample_fasta), "max_sequences": None})
        seqs, meta = load_sequences_from_fasta(cfg)
        assert len(seqs) == 3
        assert seqs[0] == "ACGTACGT"
        assert seqs[1] == "TTGGCCAA"

    def test_max_sequences(self, sample_fasta: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"file_path": str(sample_fasta), "max_sequences": 2})
        seqs, meta = load_sequences_from_fasta(cfg)
        assert len(seqs) == 2

    def test_metadata_has_sequence_id(self, sample_fasta: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"file_path": str(sample_fasta), "max_sequences": None})
        seqs, meta = load_sequences_from_fasta(cfg)
        assert "sequence_id" in meta.columns
        assert meta["sequence_id"].tolist() == ["seq1", "seq2", "seq3"]

    def test_metadata_has_sequence_column(self, sample_fasta: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"file_path": str(sample_fasta), "max_sequences": None})
        seqs, meta = load_sequences_from_fasta(cfg)
        assert "sequence" in meta.columns
        assert meta["sequence"].tolist() == seqs

    def test_missing_file_raises(self, tmp_path: Path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"file_path": str(tmp_path / "nonexistent.fasta"), "max_sequences": None})
        with pytest.raises(FileNotFoundError):
            load_sequences_from_fasta(cfg)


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
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 5, "min_dist": 0.3, "color_by": []},
                    "tsne": {"enabled": False, "perplexity": 5, "color_by": []},
                    "pca": {"enabled": False, "color_by": []},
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
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 3, "min_dist": 0.1, "color_by": []},
                    "tsne": {"enabled": False, "perplexity": 3, "color_by": []},
                    "pca": {"enabled": False, "color_by": []},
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
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 2, "min_dist": 0.1, "color_by": []},
                    "tsne": {"enabled": False, "perplexity": 2, "color_by": []},
                    "pca": {"enabled": False, "color_by": []},
                },
                "save_embeddings": False,
                "seed": 42,
            }
        )

        emb = run_embeddings(model, seq_data, cfg, tmp_path)
        assert emb.shape[0] == 4

    def test_embeddings_tsne(self, conv_model, tmp_path: Path):
        """t-SNE runs and adds tSNE1/tSNE2 columns to the metadata TSV."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 6
        meta = pd.DataFrame({"sequence": seqs, "label": list("abcdef")})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": ["label"]},
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 5, "min_dist": 0.3, "color_by": []},
                    "tsne": {"enabled": True, "perplexity": 2, "color_by": ["label"]},
                    "pca": {"enabled": False, "color_by": []},
                },
                "save_embeddings": False,
                "seed": 0,
                "plot": {"dpi": 300},
            }
        )

        # sklearn's Barnes-Hut t-SNE uses OpenMP, which segfaults in forked xdist
        # worker processes (fork() invalidates the parent's OpenMP mutex state).
        # threadpoolctl does not fix this. Mock fit_transform to skip the C extension
        # while still exercising the metadata/plot pipeline around it.
        # Do not remove without confirming `pytest -n 16 --dist=loadscope` passes.
        from unittest.mock import patch

        import numpy as np

        fake_coords = np.zeros((len(seqs), 2), dtype=np.float32)
        with patch("sklearn.manifold.TSNE.fit_transform", return_value=fake_coords):
            run_embeddings(conv_model, seq_data, cfg, tmp_path)
        saved = pd.read_csv(tmp_path / "metadata_with_embeddings.tsv", sep="\t")
        assert "tSNE1" in saved.columns
        assert "tSNE2" in saved.columns
        assert (tmp_path / "tsne.png").exists()

    def test_embeddings_pca(self, conv_model, tmp_path: Path):
        """PCA runs and adds PC1/PC2 columns to the metadata TSV."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 5
        meta = pd.DataFrame({"sequence": seqs, "label": list("abcde")})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": ["label"]},
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 5, "min_dist": 0.3, "color_by": []},
                    "tsne": {"enabled": False, "perplexity": 5, "color_by": []},
                    "pca": {"enabled": True, "color_by": ["label"]},
                },
                "save_embeddings": False,
                "seed": 0,
                "plot": {"dpi": 72},
            }
        )

        run_embeddings(conv_model, seq_data, cfg, tmp_path)
        saved = pd.read_csv(tmp_path / "metadata_with_embeddings.tsv", sep="\t")
        assert "PC1" in saved.columns
        assert "PC2" in saved.columns
        assert (tmp_path / "pca.png").exists()

    def test_tsne_skipped_when_perplexity_too_high(self, conv_model, tmp_path: Path):
        """t-SNE is skipped (with a warning) when perplexity >= n_samples."""
        from omegaconf import OmegaConf

        # 3 samples, perplexity=5 — scikit-learn would raise without the guard
        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": ["sequence"]},
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 2, "min_dist": 0.1, "color_by": []},
                    "tsne": {"enabled": True, "perplexity": 5, "color_by": []},
                    "pca": {"enabled": False, "color_by": []},
                },
                "save_embeddings": False,
                "seed": 0,
                "plot": {"dpi": 72},
            }
        )

        run_embeddings(conv_model, seq_data, cfg, tmp_path)
        saved = pd.read_csv(tmp_path / "metadata_with_embeddings.tsv", sep="\t")
        assert "tSNE1" not in saved.columns
        assert "tSNE2" not in saved.columns

    def test_embeddings_backward_compat_no_tsne_pca_sections(self, conv_model, tmp_path: Path):
        """Configs without tsne/pca keys don't raise (backward compatibility)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": ["sequence"]},
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "umap": {"enabled": False, "n_neighbors": 2, "min_dist": 0.1, "color_by": []},
                    # no tsne or pca keys
                },
                "save_embeddings": False,
                "seed": 0,
            }
        )

        emb = run_embeddings(conv_model, seq_data, cfg, tmp_path)
        assert emb.shape[0] == 3

    def test_embeddings_custom_filenames(self, conv_model, tmp_path: Path):
        """Output filenames can be overridden via the embeddings config."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 5
        meta = pd.DataFrame({"sequence": seqs, "label": ["a", "b", "c", "d", "e"]})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": ["label"]},
                "method": {
                    "name": "embeddings",
                    "layer": "conv",
                    "batch_size": 2,
                    "embeddings_filename": "run1_embeddings.pt",
                    "metadata_filename": "run1_metadata.tsv",
                    "umap": {"enabled": False, "n_neighbors": 5, "min_dist": 0.3, "color_by": []},
                },
                "save_embeddings": True,
                "seed": 42,
            }
        )

        run_embeddings(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "run1_embeddings.pt").exists()
        assert (tmp_path / "run1_metadata.tsv").exists()
        assert not (tmp_path / "embeddings.pt").exists()
        assert not (tmp_path / "metadata_with_embeddings.tsv").exists()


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
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": ["label"],
                },
                "method": {
                    "name": "contributions",
                    "algorithm": "saliency",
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

    @pytest.mark.parametrize(
        ("algorithm", "expected"),
        [
            ("integrated_gradients", {"baseline_type": "zeros", "num_steps": 3, "num_baselines": 2}),
            ("ism", {"positions": (4, 12)}),
        ],
    )
    def test_contributions_pass_python_api_options(self, conv_model, tmp_path: Path, algorithm, expected):
        """The CLI passes bins, reduce_bins, method options and a per-row seed like regrex.contributions."""
        from unittest.mock import patch

        from omegaconf import OmegaConf

        from regrex.interpretation import contribution_scores

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 2
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=pd.DataFrame({"sequence": seqs}))
        cfg = OmegaConf.create(
            {
                "seed": 7,
                "species": None,
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "contributions",
                    "algorithm": algorithm,
                    "target_idx": 0,
                    "style": "bar",
                    "n_sequences": 2,
                    "batch_size": 1,
                    "reduce_bins": "mean",
                    "bins": [0, 1],
                    "positions": [4, 12],
                    "baseline_type": "zeros",
                    "num_steps": 3,
                    "num_baselines": 2,
                },
            }
        )
        with patch("regrex.interpretation.contribution_scores", wraps=contribution_scores) as spy:
            run_contributions(conv_model, seq_data, cfg, tmp_path)

        assert spy.call_count == 2
        for row, call in enumerate(spy.call_args_list):
            options = {
                key: value for key, value in call.kwargs.items() if key not in ("target_idx", "method", "species")
            }
            seeded = {"seed": 7 + row} if algorithm == "integrated_gradients" else {}
            assert options == {"batch_size": 1, "reduce_bins": "mean", "bins": (0, 1), **expected, **seeded}

    @pytest.mark.parametrize(("targets", "expected"), [("all", [0, 1, 2]), ("track_[12]", [1, 2])])
    def test_contributions_string_targets(self, conv_model, tmp_path: Path, targets, expected):
        """``targets`` as "all" or a track-name pattern explains each matching track (#478)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=pd.DataFrame({"sequence": seqs}))
        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "contributions",
                    "algorithm": "saliency",
                    "targets": targets,
                    "style": "bar",
                    "n_sequences": 1,
                    "batch_size": 1,
                },
            }
        )

        run_contributions(conv_model, seq_data, cfg, tmp_path)
        written = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("contributions_*.png"))
        assert written == [f"by_target/target_{i}/contributions_seq0_target{i}.png" for i in expected]

    def test_contributions_string_targets_use_the_prediction_species(self, tmp_path: Path):
        """targets="all" with species=mouse selects the mouse head's tracks, not the human ones."""
        from omegaconf import OmegaConf

        model = MultiSpeciesModel(seq_len=SEQ_LEN).eval()
        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=model, metadata_df=pd.DataFrame({"sequence": seqs}))
        cfg = OmegaConf.create(
            {
                "species": "mouse",
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "contributions",
                    "algorithm": "saliency",
                    "targets": "all",
                    "style": "bar",
                    "n_sequences": 1,
                    "batch_size": 1,
                },
            }
        )

        run_contributions(model, seq_data, cfg, tmp_path)
        written = sorted(path.parent.name for path in tmp_path.rglob("contributions_*.png"))
        assert written == ["target_0", "target_1", "target_2"]

        mixed = pd.DataFrame({"sequence": seqs * 2, "species": ["human", "mouse"]})
        cfg.data.species_column = "species"
        cfg.method.n_sequences = 2
        mixed_data = SequenceData.from_model(seqs * 2, model=model, metadata_df=mixed)
        with pytest.raises(ValueError, match="run one species at a time"):
            run_contributions(model, mixed_data, cfg, tmp_path)

        # Index modes name the same positions in every head, so mixed rows are fine.
        cfg.method.targets = {"mode": "range", "start": 0, "end": 2}
        by_index = tmp_path / "by_index"
        by_index.mkdir()
        run_contributions(model, mixed_data, cfg, by_index)
        written = {path.parent.name for path in by_index.rglob("contributions_*.png")}
        assert written == {"target_0", "target_1"}
        assert len(list(by_index.rglob("contributions_*.png"))) == 4  # 2 rows x 2 targets

    def test_contributions_respects_n_sequences_cap(self, conv_model, tmp_path: Path):
        """When n_sequences > len(sequences), process all without error."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData.from_model(seqs, model=conv_model, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "contributions",
                    "algorithm": "saliency",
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

    def test_contributions_tangermeme_backend(self, conv_model, tmp_path: Path):
        """Test contributions with tangermeme backend (deep_lift_shap)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)] * 2
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "contributions",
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

        run_contributions(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "contributions_0.png").exists()
        assert (tmp_path / "contributions_1.png").exists()

    def test_contributions_tangermeme_backend_forwards_content_mask(self, tmp_path: Path):
        """A padded sequence's content mask reaches a mask-aware model through the tangermeme backend."""
        from omegaconf import OmegaConf

        model = MaskRecordingConvModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS).eval()
        seq_data = _padded_seq_data()
        assert not seq_data.content_mask.all()

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "contributions",
                    "backend": "tangermeme",
                    "target_idx": 0,
                    "style": "logo",
                    "n_sequences": 1,
                    "batch_size": 1,
                    "n_shuffles": 2,
                    "random_state": 42,
                },
            }
        )

        run_contributions(model, seq_data, cfg, tmp_path)

        _assert_masks_match(model.seen_masks, seq_data.content_mask)
        assert (tmp_path / "contributions_0.png").exists()

    def test_contributions_tangermeme_backend_matches_batched_python_for_every_row(self, conv_model, tmp_path: Path):
        """Row ``i`` shuffles its references with ``random_state + i``, as one batched Python call does."""
        from omegaconf import OmegaConf

        from regrex.interpretation import deep_lift_shap
        from regrex.utils.sequence_encoding import indices_to_onehot, indices_to_seq

        generator = torch.Generator().manual_seed(5)
        indices = torch.randint(0, 4, (2, SEQ_LEN), generator=generator)
        seqs = [indices_to_seq(row.numpy()) for row in indices]
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=pd.DataFrame({"sequence": seqs}))
        targets, n_shuffles, random_state = [0, 1], 3, 42

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "contributions",
                    "backend": "tangermeme",
                    "targets": targets,
                    "multi_target": {"save_individual": False, "aggregate": True},
                    "style": "logo",
                    "n_sequences": 2,
                    "batch_size": 1,
                    "n_shuffles": n_shuffles,
                    "random_state": random_state,
                },
            }
        )
        run_contributions(conv_model, seq_data, cfg, tmp_path)

        X = indices_to_onehot(indices).permute(0, 2, 1).contiguous()  # (2, 4, L)
        batched = torch.stack(
            [
                deep_lift_shap(
                    conv_model,
                    X,
                    target=t,
                    n_shuffles=n_shuffles,
                    batch_size=1,
                    random_state=random_state,
                    device="cpu",
                )
                for t in targets
            ]
        ).mean(dim=0)  # (2, 4, L)
        assert not torch.allclose(batched[0], batched[1])
        for row in range(2):
            saved = torch.load(tmp_path / f"contributions_aggregate_seq{row}.pt")
            torch.testing.assert_close(saved["mean"], batched[row : row + 1], msg=f"row {row} differs from batched")

    def test_contributions_gradient_backend_explicit(self, conv_model, tmp_path: Path):
        """Test contributions with explicitly set gradient backend."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "contributions",
                    "backend": "gradient",
                    "algorithm": "integrated_gradients",
                    "baseline_type": "zeros",
                    "num_steps": 4,
                    "num_baselines": 2,
                    "target_idx": 0,
                    "style": "bar",
                    "n_sequences": 1,
                    "batch_size": 1,
                },
            }
        )

        run_contributions(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "contributions_0.png").exists()


# ---------------------------------------------------------------------------
# run_seqlets
# ---------------------------------------------------------------------------


class TestRunSeqlets:
    def test_seqlets_basic(self, conv_model, tmp_path: Path):
        """Test basic seqlets analysis without motif annotation."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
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

        run_seqlets(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "seqlets.csv").exists()

    def test_seqlets_forward_content_mask(self, tmp_path: Path):
        """A padded sequence's content mask reaches a mask-aware model during seqlet attribution."""
        from omegaconf import OmegaConf

        model = MaskRecordingConvModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS).eval()
        seq_data = _padded_seq_data()

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 50, "max_plot_points": 50000},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "seqlets",
                    "target_idx": 0,
                    "n_sequences": 1,
                    "n_shuffles": 2,
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": False,
                    "plot_top_n": 5,
                },
            }
        )

        run_seqlets(model, seq_data, cfg, tmp_path)

        _assert_masks_match(model.seen_masks, seq_data.content_mask)
        assert (tmp_path / "seqlets.csv").exists()

    def test_seqlets_with_visualization(self, conv_model, tmp_path: Path):
        """Test seqlets with visualization enabled."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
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

        run_seqlets(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "seqlets.csv").exists()
        # Visualization files depend on seqlets being found
        # (may or may not exist depending on attributions)

    def test_seqlets_csv_contains_target_info(self, conv_model, tmp_path: Path):
        """seqlets.csv must have target_idx and target_name columns."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
                    "target_idx": 1,
                    "n_sequences": 1,
                    "n_shuffles": 2,
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": False,
                    "plot_top_n": 5,
                },
            }
        )

        run_seqlets(conv_model, seq_data, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "seqlets.csv")
        assert "target_idx" in df.columns
        assert "target_name" in df.columns
        if len(df) > 0:
            assert (df["target_idx"] == 1).all()
            # conv_model has target_names ["track_0", "track_1", "track_2"]
            assert (df["target_name"] == "track_1").all()

    def test_seqlets_png_contains_target_name(self, conv_model, tmp_path: Path):
        """Seqlet PNG filenames must include the target name."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
                    "target_idx": 2,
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

        run_seqlets(conv_model, seq_data, cfg, tmp_path)
        pngs = list(tmp_path.glob("seqlet_*.png"))
        for png in pngs:
            assert "track_2" in png.name, f"Expected 'track_2' in filename: {png.name}"

    @pytest.mark.parametrize("algorithm", ["recursive", "tfmodisco"])
    def test_seqlets_respects_cfg_device(self, conv_model, tmp_path: Path, algorithm: str):
        """Configured device and algorithm must reach attribution and seqlet calling."""
        from unittest.mock import patch

        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "device": "cpu",
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
                    "target_idx": 0,
                    "n_sequences": 1,
                    "n_shuffles": 2,
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": False,
                    "plot_top_n": 5,
                },
            }
        )

        cfg.method.algorithm = algorithm
        with (
            patch("regrex.interpretation.deep_lift_shap") as mock_dls,
            patch("regrex.interpretation.analyze_seqlets", return_value=(pd.DataFrame(), None, None)) as mock_seqlets,
        ):
            mock_dls.return_value = torch.zeros(1, 4, SEQ_LEN)
            run_seqlets(conv_model, seq_data, cfg, tmp_path)
            mock_dls.assert_called()
            assert mock_dls.call_args.kwargs["device"] == "cpu"
            assert mock_seqlets.call_args.kwargs["method"] == algorithm

    def test_seqlets_auto_device_resolves(self, conv_model, tmp_path: Path):
        """cfg.device='auto' must resolve to 'cuda' or 'cpu' (never stay as 'auto')."""
        from unittest.mock import patch

        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "device": "auto",
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "seqlets",
                    "target_idx": 0,
                    "n_sequences": 1,
                    "n_shuffles": 2,
                    "batch_size": 1,
                    "random_state": 42,
                    "motifs_file": None,
                    "visualize": False,
                    "plot_top_n": 5,
                },
            }
        )

        with patch("regrex.interpretation.deep_lift_shap") as mock_dls:
            mock_dls.return_value = torch.zeros(1, 4, SEQ_LEN)
            run_seqlets(conv_model, seq_data, cfg, tmp_path)
            mock_dls.assert_called()
            resolved_device = mock_dls.call_args.kwargs["device"]
            assert resolved_device in ("cpu", "cuda"), f"Expected resolved device, got {resolved_device!r}"


# ---------------------------------------------------------------------------
# run_genomic_region
# ---------------------------------------------------------------------------


class TestRunGenomicRegion:
    @pytest.mark.parametrize("method", ["genomic_region", "contributions", "embeddings"])
    def test_fasta_sequence_loading_depends_on_method_name(
        self, method: str, conv_model: ConvScalarModel, sample_tsv: Path
    ) -> None:
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "data": {
                    "file_path": str(sample_tsv),
                    "separator": "\t",
                    "sequence_column": "sequence",
                    "max_sequences": None,
                },
                "method": {"name": method, "fasta_file": "not-opened.fa"},
            }
        )
        seq_data = _load_seq_data(cfg, conv_model)
        assert len(seq_data) == (0 if method == "genomic_region" else 3)
        assert seq_data.integer_encoded.shape[1] == SEQ_LEN

    def test_missing_bigwig_disables_only_method_target_track(self) -> None:
        from omegaconf import OmegaConf

        from regrex.inference_tasks.genomic_region import _load_target_data

        viz_cfg = OmegaConf.create({"show_target": True, "show_prediction": True})
        _, _, plot_cfg = _load_target_data(OmegaConf.create({}), "chr1", 0, SEQ_LEN, SEQ_LEN, 1, viz_cfg)
        assert plot_cfg.show_target is False
        assert plot_cfg.show_prediction is True
        assert viz_cfg.show_target is True

    def test_genomic_region_minimal(self, conv_model, tmp_path: Path):
        """Test genomic region visualization with minimal config (no annotation files)."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame(
            {
                "sequence": seqs,
                "chromosome": ["chr1"],
                "start": [1000],
                "end": [1000 + SEQ_LEN],
            }
        )
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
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
                    },
                },
            }
        )

        # This will call plot_genomic_region internally
        # We're just testing that it doesn't crash
        run_genomic_region(conv_model, seq_data, cfg, tmp_path)
        # Check that the output file was created
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_attributions_match_batched_python_for_every_region(
        self, conv_model, tmp_path: Path, monkeypatch
    ):
        """Region ``i`` shuffles with ``random_state + i``, as row ``i`` of one batched Python call does."""
        from omegaconf import OmegaConf

        import regrex.interpretation as interpretation
        from regrex.interpretation import deep_lift_shap
        from regrex.utils.sequence_encoding import indices_to_onehot

        generator = torch.Generator().manual_seed(3)
        seqs = ["".join("ACGT"[int(i)] for i in torch.randint(0, 4, (SEQ_LEN,), generator=generator)) for _ in range(2)]
        meta = pd.DataFrame(
            {
                "sequence": seqs,
                "chromosome": ["chr1", "chr1"],
                "start": [1000, 5000],
                "end": [1000 + SEQ_LEN, 5000 + SEQ_LEN],
            }
        )
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)
        random_state, n_shuffles = 7, 4

        plotted: list[np.ndarray] = []
        monkeypatch.setattr(
            interpretation, "plot_genomic_region", lambda **kwargs: plotted.append(kwargs["attributions"])
        )

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "genomic_region",
                    "n_regions": 2,
                    "target_track": 0,
                    "compute_attributions": True,
                    "n_shuffles": n_shuffles,
                    "random_state": random_state,
                    "chromosome_column": "chromosome",
                    "start_column": "start",
                    "end_column": "end",
                    "fasta_file": None,
                    "bigwig_file": None,
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": None,
                    "visualization": {"output_file": "genomic_region_plot.png"},
                },
            }
        )
        run_genomic_region(conv_model, seq_data, cfg, tmp_path)

        batched = deep_lift_shap(
            conv_model,
            indices_to_onehot(seq_data.integer_encoded).permute(0, 2, 1),
            target=0,
            n_shuffles=n_shuffles,
            random_state=random_state,
            device="cpu",
            species=None,
        )  # (2, 4, L)
        assert len(plotted) == 2
        for region in range(2):
            torch.testing.assert_close(
                torch.from_numpy(plotted[region]), batched[region].abs().sum(dim=0), msg=f"region {region}"
            )

    def test_genomic_region_with_attributions(self, conv_model, tmp_path: Path):
        """Test genomic region visualization with attribution computation."""
        from omegaconf import OmegaConf

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame(
            {
                "sequence": seqs,
                "chromosome": ["chr1"],
                "start": [1000],
                "end": [1000 + SEQ_LEN],
            }
        )
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "sequence_column": "sequence",
                    "species_column": None,
                    "metadata_columns": [],
                },
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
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
                    },
                },
            }
        )

        run_genomic_region(conv_model, seq_data, cfg, tmp_path)
        # Function should complete without raising exceptions
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_forwards_content_mask(self, tmp_path: Path):
        """A pre-encoded padded region keeps its content mask for the prediction and the attribution."""
        from omegaconf import OmegaConf

        model = MaskRecordingConvModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS).eval()
        seq_data = _padded_seq_data()
        seq_data.metadata_df["chromosome"] = ["chr1"]
        seq_data.metadata_df["start"] = [1000]
        seq_data.metadata_df["end"] = [1000 + SEQ_LEN]

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
                    "compute_attributions": True,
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
                    "visualization": {
                        "output_file": "genomic_region_plot.png",
                        "dpi": 50,
                        "figsize_width": 10,
                        "figsize_per_track": 1.5,
                        "show_target": True,
                        "show_prediction": True,
                        "show_attribution": True,
                        "show_genes": False,
                        "show_phylop": False,
                        "show_enhancers": False,
                        "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                        "attribution_track": {"plot_type": "line", "color": "purple"},
                    },
                },
            }
        )

        run_genomic_region(model, seq_data, cfg, tmp_path)

        _assert_masks_match(model.seen_masks, seq_data.content_mask)
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_fasta_window_is_all_content(self, conv_model, tmp_path: Path):
        """A FASTA window is real genome throughout, so its mask marks every position as content."""
        from omegaconf import OmegaConf

        from regrex.inference_tasks.genomic_region import _load_sequence

        fasta = tmp_path / "ref.fa"
        fasta.write_text(">chr1\n" + "ACGT" * (SEQ_LEN // 2) + "\n")
        region_cfg = OmegaConf.create({"fasta_file": str(fasta)})

        empty = SequenceData.from_integer_encoded_with_model(
            torch.empty(0, SEQ_LEN, dtype=torch.long), model=conv_model
        )
        seq_tensor, content_mask, start, end = _load_sequence(
            region_cfg, "chr1", 10, 10 + SEQ_LEN, conv_model, empty, 0, "cpu"
        )

        assert (start, end) == (10, 10 + SEQ_LEN)
        assert seq_tensor.shape == content_mask.shape == (1, SEQ_LEN)
        assert content_mask.dtype == torch.bool and content_mask.all()

    @pytest.mark.parametrize(
        ("start", "end", "window_start", "content"),
        [
            # 100 bp chromosome; a 34 bp interval recentred to SEQ_LEN = 64 overhangs one end.
            (66, 100, 51, slice(0, 49)),  # window [51, 115): 49 real bases, then 15 past the end
            (0, 34, -15, slice(15, 64)),  # window [-15, 49): 15 before the start, then 49 real bases
        ],
        ids=["chromosome_end", "chromosome_start"],
    )
    def test_genomic_region_fasta_window_past_a_chromosome_end_is_padded_with_an_aligned_mask(
        self, conv_model, tmp_path: Path, start, end, window_start, content
    ):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.genomic_region import _load_sequence
        from regrex.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

        chromosome = ("ACGT" * 25)[:100]
        fasta = tmp_path / "ref.fa"
        fasta.write_text(f">chr1\n{chromosome}\n")
        empty = SequenceData.from_integer_encoded_with_model(
            torch.empty(0, SEQ_LEN, dtype=torch.long), model=conv_model
        )

        seq_tensor, content_mask, new_start, new_end = _load_sequence(
            OmegaConf.create({"fasta_file": str(fasta)}), "chr1", start, end, conv_model, empty, 0, "cpu"
        )

        assert (new_start, new_end) == (window_start, window_start + SEQ_LEN), "the window must not shift"
        assert seq_tensor.shape == content_mask.shape == (1, SEQ_LEN)
        expected_mask = torch.zeros(SEQ_LEN, dtype=torch.bool)
        expected_mask[content] = True
        assert torch.equal(content_mask[0], expected_mask)
        real = chromosome[max(window_start, 0) : min(window_start + SEQ_LEN, len(chromosome))]
        assert torch.equal(seq_tensor[0, content], torch.from_numpy(seq_to_indices(real)).long())
        assert torch.all(seq_tensor[0, ~expected_mask] == PADDING_INDEX)

    def test_genomic_region_fasta_window_outside_the_chromosome_names_the_coordinates(self, conv_model, tmp_path: Path):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.genomic_region import _load_sequence

        fasta = tmp_path / "ref.fa"
        fasta.write_text(">chr1\n" + "ACGT" * 25 + "\n")
        empty = SequenceData.from_integer_encoded_with_model(
            torch.empty(0, SEQ_LEN, dtype=torch.long), model=conv_model
        )

        with pytest.raises(ValueError, match=r"chr1:200-264 .* chr1 is 100 bp"):
            _load_sequence(
                OmegaConf.create({"fasta_file": str(fasta)}), "chr1", 200, 200 + SEQ_LEN, conv_model, empty, 0, "cpu"
            )

    def test_genomic_region_overhanging_window_loads_target_and_phylop_signal(
        self, conv_model, tmp_path: Path, monkeypatch
    ):
        """Regression: a window past a chromosome end must still read its target and PhyloP tracks.

        The signal is binned in the unshifted window's frame, with zeros beyond the chromosome.
        """
        import pyBigWig
        from omegaconf import OmegaConf

        import regrex.interpretation as interpretation

        chrom_length = 100
        fasta_path = tmp_path / "ref.fa"
        fasta_path.write_text(">chr1\n" + ("ACGT" * 25)[:chrom_length] + "\n")

        def write_bigwig(name: str, values: list[float]) -> Path:
            path = tmp_path / name
            bw = pyBigWig.open(str(path), "w")
            bw.addHeader([("chr1", len(values))])
            bw.addEntries("chr1", 0, values=values, span=1, step=1)
            bw.close()
            return path

        target_signal = [float(i + 1) for i in range(chrom_length)]
        phylop_signal = [float(i % 7) for i in range(chrom_length)]
        target_bw = write_bigwig("target.bw", target_signal)
        phylop_bw = write_bigwig("phylop.bw", phylop_signal)

        plotted: dict = {}
        plot = interpretation.plot_genomic_region

        def recording_plot(**kwargs):
            plotted.update(kwargs)
            return plot(**kwargs)

        monkeypatch.setattr(interpretation, "plot_genomic_region", recording_plot)

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": conv_model.bin_size},
                "data": {"file_path": None, "separator": "\t", "max_sequences": None},
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
                    "compute_attributions": False,
                    "n_shuffles": 2,
                    "random_state": 42,
                    "chromosome_column": "chromosome",
                    "start_column": "start",
                    "end_column": "end",
                    "chromosome": "chr1",
                    "start": 66,  # 34 bp interval, recentred to the window [51, 115): 15 bp past the end
                    "end": chrom_length,
                    "fasta_file": str(fasta_path),
                    "bigwig_file": str(target_bw),
                    "cell_type_name": "test",
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": str(phylop_bw),
                    "visualization": {
                        "output_file": "genomic_region_plot.png",
                        "dpi": 100,
                        "figsize_width": 10,
                        "figsize_per_track": 1.5,
                        "show_target": True,
                        "show_prediction": True,
                        "show_attribution": False,
                        "show_genes": False,
                        "show_phylop": True,
                        "show_enhancers": False,
                        "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                        "attribution_track": {"plot_type": "line", "color": "purple"},
                    },
                },
            }
        )

        run_genomic_region(conv_model, _load_seq_data(cfg, conv_model), cfg, tmp_path)

        assert (plotted["start"], plotted["end"]) == (51, 51 + SEQ_LEN), "the window must not shift"
        bin_size = conv_model.bin_size

        def expected(signal: list[float]) -> np.ndarray:
            per_base = np.zeros(SEQ_LEN, dtype=np.float32)
            per_base[: chrom_length - 51] = signal[51:]
            return per_base.reshape(-1, bin_size).mean(axis=1)

        np.testing.assert_allclose(plotted["targets_full"], expected(target_signal))
        np.testing.assert_allclose(plotted["phylop_scores"], expected(phylop_signal))
        assert (tmp_path / "genomic_region_plot.png").exists()

        # A track built on another assembly (chr1 is 90 bp there) fails instead of plotting zeros.
        cfg.method.phylop_file = str(write_bigwig("other_assembly.bw", phylop_signal[:90]))
        with pytest.raises(ValueError, match=r"chr1 is 90 bp in .*other_assembly\.bw but 100 bp in the reference"):
            run_genomic_region(conv_model, _load_seq_data(cfg, conv_model), cfg, tmp_path)

    def test_genomic_region_auto_centres_oversized_region(self, conv_model, tmp_path: Path):
        """Regression: a TSV region larger than input_length should be auto-centred, not error."""
        from omegaconf import OmegaConf

        # Build a minimal FASTA (256 bp on chr1); pyfaidx indexes on first access.
        fasta_seq = "ACGT" * 64
        fasta_path = tmp_path / "test.fa"
        fasta_path.write_text(f">chr1\n{fasta_seq}\n")

        # Region is SEQ_LEN + 64 bp — larger than model.input_length (SEQ_LEN).
        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "file_path": None,
                    "separator": "\t",
                    "max_sequences": None,
                },
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
                    "compute_attributions": False,
                    "n_shuffles": 2,
                    "random_state": 42,
                    "chromosome_column": "chromosome",
                    "start_column": "start",
                    "end_column": "end",
                    "chromosome": "chr1",
                    "start": 0,
                    "end": SEQ_LEN + 64,  # oversized by 64
                    "fasta_file": str(fasta_path),
                    "bigwig_file": None,
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": None,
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
                        "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                        "attribution_track": {"plot_type": "line", "color": "purple"},
                    },
                },
            }
        )

        seq_data = _load_seq_data(cfg, conv_model)
        # Should not raise — region is auto-centred to SEQ_LEN.
        run_genomic_region(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_coordinate_tsv_no_sequence_column(self, conv_model, tmp_path: Path):
        """Regression: coordinate-only TSV (no sequence column) should be loadable for genomic_region."""
        import pandas as pd
        from omegaconf import OmegaConf

        # Build a minimal FASTA.
        fasta_seq = "ACGT" * (SEQ_LEN // 4) * 4  # enough bp for one region
        fasta_path = tmp_path / "test.fa"
        fasta_path.write_text(f">chr1\n{fasta_seq}\n")

        # Coordinate-only TSV — no sequence column (like bcell_region.tsv).
        coord_tsv = tmp_path / "coords.tsv"
        pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [SEQ_LEN], "label": ["test"]}).to_csv(
            coord_tsv, sep="\t", index=False
        )

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {
                    "file_path": str(coord_tsv),
                    "separator": "\t",
                    "max_sequences": None,
                },
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": 0,
                    "compute_attributions": False,
                    "n_shuffles": 2,
                    "random_state": 42,
                    "chromosome_column": "chrom",
                    "start_column": "start",
                    "end_column": "end",
                    "chromosome": None,
                    "start": None,
                    "end": None,
                    "fasta_file": str(fasta_path),
                    "bigwig_file": None,
                    "gtf_file": None,
                    "enhancer_file": None,
                    "phylop_file": None,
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
                        "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                        "attribution_track": {"plot_type": "line", "color": "purple"},
                    },
                },
            }
        )

        seq_data = _load_seq_data(cfg, conv_model)
        # run_genomic_region should load coordinates from the TSV and complete without error.
        run_genomic_region(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_target_track_by_name(self, conv_model, tmp_path: Path):
        """target_track accepts a track name string that resolves to the correct index."""
        from omegaconf import OmegaConf

        from regrex.inference_tasks._common import resolve_target_track as _resolve_target_track

        # Verify resolution: conv_model.target_names == ["track_0", "track_1", "track_2"]
        assert _resolve_target_track("track_2", conv_model.target_names, "human") == 2

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        meta = pd.DataFrame({"sequence": seqs, "chromosome": ["chr1"], "start": [1000], "end": [1000 + SEQ_LEN]})
        seq_data = SequenceData(seqs, input_length=SEQ_LEN, metadata_df=meta)

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "method": {
                    "name": "genomic_region",
                    "n_regions": 1,
                    "target_track": "track_2",
                    "compute_attributions": False,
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
                        "gene_track": {"show_gene_names": True, "font_size": 8, "max_gene_name_length": 20},
                        "attribution_track": {"plot_type": "line", "color": "purple"},
                    },
                },
            }
        )

        run_genomic_region(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "genomic_region_plot.png").exists()

    def test_genomic_region_target_track_invalid_name_raises(self, conv_model, tmp_path: Path):
        """target_track with an unknown name raises ValueError."""
        from regrex.inference_tasks._common import resolve_target_track as _resolve_target_track

        with pytest.raises(ValueError, match="not found in target_names"):
            _resolve_target_track("nonexistent_track", conv_model.target_names, "human")


# ---------------------------------------------------------------------------
# run_saturation_mutagenesis
# ---------------------------------------------------------------------------


class TestRunSaturationMutagenesis:
    def _make_cfg(self, **overrides):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "species": None,
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "method": {
                    "name": "saturation_mutagenesis",
                    "target_idx": 0,
                    "n_sequences": 2,
                    "batch_size": 2,
                    "save_npy": True,
                    "save_logo": True,
                    "plot_region": None,
                    "start": None,
                    "end": None,
                    "hypothetical": False,
                    "verbose": False,
                },
            }
        )
        for k, v in overrides.items():
            OmegaConf.update(cfg, k, v)
        return cfg

    def test_npy_files_created(self, conv_model, tmp_path):
        seqs = ["ACGT" * (SEQ_LEN // 4)] * 3
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg()
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "saturation_mutagenesis_0.npy").exists()
        assert (tmp_path / "saturation_mutagenesis_1.npy").exists()
        # n_sequences=2, so sequence 2 should not be written
        assert not (tmp_path / "saturation_mutagenesis_2.npy").exists()

    def test_logo_files_created(self, conv_model, tmp_path):
        seqs = ["ACGT" * (SEQ_LEN // 4)] * 2
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg()
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "saturation_mutagenesis_0.png").exists()
        assert (tmp_path / "saturation_mutagenesis_1.png").exists()

    def test_npy_shape_default_window(self, conv_model, tmp_path):
        """Default (start=end=None) produces a 50 bp centred window."""
        import numpy as np

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(**{"method.n_sequences": 1})
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        arr = np.load(tmp_path / "saturation_mutagenesis_0.npy")
        expected_window = min(10, SEQ_LEN)
        assert arr.shape == (expected_window, 4)

    def test_npy_shape_full_sequence(self, conv_model, tmp_path):
        """Explicit start=0 end=SEQ_LEN covers the full sequence."""
        import numpy as np

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(
            **{
                "method.n_sequences": 1,
                "method.start": 0,
                "method.end": SEQ_LEN,
            }
        )
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        arr = np.load(tmp_path / "saturation_mutagenesis_0.npy")
        assert arr.shape == (SEQ_LEN, 4)

    def test_save_npy_false_skips_npy(self, conv_model, tmp_path):
        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(**{"method.n_sequences": 1, "method.save_npy": False})
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert not (tmp_path / "saturation_mutagenesis_0.npy").exists()
        assert (tmp_path / "saturation_mutagenesis_0.png").exists()

    def test_save_logo_false_skips_png(self, conv_model, tmp_path):
        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(**{"method.n_sequences": 1, "method.save_logo": False})
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "saturation_mutagenesis_0.npy").exists()
        assert not (tmp_path / "saturation_mutagenesis_0.png").exists()

    def test_npy_values_are_finite(self, conv_model, tmp_path):
        """Saved .npy must contain finite values (no NaN/Inf)."""
        import numpy as np

        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(**{"method.n_sequences": 1})
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        arr = np.load(tmp_path / "saturation_mutagenesis_0.npy")
        assert np.isfinite(arr).all(), "ISM scores contain NaN or Inf"

    def test_n_sequences_cap(self, conv_model, tmp_path):
        """n_sequences caps even when seq_data has more sequences."""
        seqs = ["ACGT" * (SEQ_LEN // 4)] * 5
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(**{"method.n_sequences": 2})
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "saturation_mutagenesis_1.npy").exists()
        assert not (tmp_path / "saturation_mutagenesis_2.npy").exists()

    def test_plot_region_subsets_logo(self, conv_model, tmp_path):
        """plot_region should not crash and still produce a PNG."""
        seqs = ["ACGT" * (SEQ_LEN // 4)]
        seq_data = SequenceData.from_model(seqs, model=conv_model)
        cfg = self._make_cfg(
            **{
                "method.n_sequences": 1,
                "method.plot_region": [0, SEQ_LEN // 2],
            }
        )
        run_saturation_mutagenesis(conv_model, seq_data, cfg, tmp_path)
        assert (tmp_path / "saturation_mutagenesis_0.png").exists()


# ---------------------------------------------------------------------------
# _parse_risk_allele / _normalise_chrom unit tests
# ---------------------------------------------------------------------------


class TestParseRiskAllele:
    def test_standard_snp(self):
        assert _parse_risk_allele("rs805297-A") == "A"

    def test_lowercase_allele_is_uppercased(self):
        assert _parse_risk_allele("rs123-g") == "G"

    def test_ambiguous_question_mark(self):
        assert _parse_risk_allele("rs123-?") is None

    def test_nr_value(self):
        assert _parse_risk_allele("rs123-NR") is None

    def test_non_acgt_characters(self):
        assert _parse_risk_allele("rs123-X") is None

    def test_missing_dash(self):
        assert _parse_risk_allele("rs123") is None

    def test_non_string(self):
        assert _parse_risk_allele(None) is None

    def test_multi_base_indel(self):
        # Multi-base allele is valid to parse; caller decides whether to skip
        assert _parse_risk_allele("rs123-ACG") == "ACG"


class TestNormaliseChrom:
    def test_exact_match(self):
        assert _normalise_chrom("chr1", {"chr1", "chr2"}) == "chr1"

    def test_adds_chr_prefix(self):
        assert _normalise_chrom("1", {"chr1", "chr2"}) == "chr1"

    def test_strips_chr_prefix(self):
        assert _normalise_chrom("chr1", {"1", "2"}) == "1"

    def test_no_match_returns_none(self):
        assert _normalise_chrom("chrX", {"chr1"}) is None

    def test_case_insensitive_prefix_strip(self):
        # 'CHR1' should strip to '1' and hit '1' in the set
        assert _normalise_chrom("CHR1", {"1"}) == "1"


# ---------------------------------------------------------------------------
# run_variant_effects
# ---------------------------------------------------------------------------


def _write_fasta(path: Path, seqs: dict) -> None:
    """Write a minimal FASTA file (60-char wrapped lines)."""
    with open(path, "w") as fh:
        for name, seq in seqs.items():
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")


def _make_gwas_df(**extra_rows) -> pd.DataFrame:
    """Return a minimal GWAS Catalog-shaped DataFrame."""
    base = {
        "CHR_ID": ["1"],
        "CHR_POS": [100],
        "STRONGEST SNP-RISK ALLELE": ["rs1-C"],
        "SNPS": ["rs1"],
        "DISEASE/TRAIT": ["test_trait"],
    }
    base.update(extra_rows)
    return pd.DataFrame(base)


class TestRunVariantEffects:
    """Tests for the variant_effects inference task."""

    # Chromosome: 200 bp of repeating ACGT
    CHROM_SEQ = "ACGT" * 50  # 200 bp; position 100 (1-based) → index 99, base = G

    @pytest.fixture()
    def fasta_path(self, tmp_path: Path) -> Path:
        fa = tmp_path / "test.fa"
        _write_fasta(fa, {"chr1": self.CHROM_SEQ})
        return fa

    @pytest.fixture()
    def gwas_tsv(self, tmp_path: Path) -> Path:
        df = _make_gwas_df()
        path = tmp_path / "gwas.tsv"
        df.to_csv(path, sep="\t", index=False)
        return path

    def _make_cfg(self, tmp_path, fasta_path, gwas_path, **overrides):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "species": None,
                "model": {"bin_size": 1},
                "data": {"sequence_column": "sequence", "species_column": None, "metadata_columns": []},
                "plot": {"dpi": 300, "max_plot_points": 50000},
                "variant_effects": {
                    "gwas_file": str(gwas_path),
                    "fasta_file": str(fasta_path),
                    "target_idx": 0,
                    "batch_size": 8,
                    "max_variants": None,
                    "output_file": "variant_effects.tsv",
                    "plot_top_n": 2,
                    "mapped_gene_col": "MAPPED_GENE",
                    "separator": "\t",
                    "chr_col": "CHR_ID",
                    "pos_col": "CHR_POS",
                    "allele_col": "STRONGEST SNP-RISK ALLELE",
                },
            }
        )
        for k, v in overrides.items():
            OmegaConf.update(cfg, k, v)
        return cfg

    def test_basic_output_file_created(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        assert (tmp_path / "variant_effects.tsv").exists()

    def test_histogram_is_created(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        pngs = list(tmp_path.glob("variant_effects_histogram_*.png"))
        assert len(pngs) >= 1

    def test_top_hit_plot_is_created(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        pngs = list(tmp_path.glob("variant_effects_top1_*.png"))
        assert len(pngs) >= 1

    def test_short_contig_scalar_plot_aligns_with_conservation(self, conv_model, tmp_path, monkeypatch):
        import pyBigWig

        from regrex.interpretation.genomic import visualization
        from regrex.models.base import ModelConstraints

        monkeypatch.setattr(conv_model, "constraints", ModelConstraints("scalar"), raising=False)
        fasta = tmp_path / "short.fa"
        _write_fasta(fasta, {"chr1": "ACGTA"})
        variants = tmp_path / "short.tsv"
        _make_gwas_df(CHR_POS=[4]).to_csv(variants, sep="\t", index=False)
        track = tmp_path / "phylop.bw"
        with pyBigWig.open(str(track), "w") as bw:
            bw.addHeader([("chr1", 5)])
            bw.addEntries("chr1", 0, values=[0.0, 1.0, 2.0, 3.0, 4.0], span=1, step=1)

        figures = []
        plot = visualization.plot_variant_effect

        def capture(**kwargs):
            fig = plot(**kwargs)
            figures.append(fig)
            return fig

        monkeypatch.setattr(visualization, "plot_variant_effect", capture)
        cfg = self._make_cfg(tmp_path, fasta, variants, **{"variant_effects.phylop_file": str(track)})
        run_variant_effects(conv_model, cfg, tmp_path)
        wt, _, _, conservation = figures[0].axes
        np.testing.assert_array_equal(wt.lines[0].get_xdata(), [0, 5])
        np.testing.assert_array_equal(wt.lines[1].get_xdata(), [3, 3])  # 1-based position 4
        np.testing.assert_array_equal(conservation.lines[0].get_xdata(), np.arange(5) + 0.5)
        np.testing.assert_array_equal(conservation.lines[0].get_ydata(), np.arange(5))

    @pytest.mark.parametrize("geometry", ["scalar", "profile"])
    def test_top_hit_plot_bins_follow_the_declared_geometry(
        self, conv_model, tmp_path, fasta_path, gwas_tsv, monkeypatch, geometry
    ):
        from regrex.interpretation.genomic import visualization
        from regrex.models.base import ModelConstraints

        monkeypatch.setattr(conv_model, "constraints", ModelConstraints(geometry), raising=False)
        calls = []
        plot = visualization.plot_variant_effect
        monkeypatch.setattr(visualization, "plot_variant_effect", lambda **kw: calls.append(kw) or plot(**kw))
        run_variant_effects(conv_model, self._make_cfg(tmp_path, fasta_path, gwas_tsv), tmp_path)
        assert calls
        for kw in calls:  # a pooled scalar spans the input window; a one-bin profile keeps its bin size
            window = kw["window_end"] - kw["window_start"]
            assert kw["bin_size"] == (window if geometry == "scalar" else conv_model.bin_size)

    def test_top_hit_plot_draws_the_profiles_of_the_public_api(
        self, conv_model, tmp_path, fasta_path, gwas_tsv, monkeypatch
    ):
        """The plotted REF and ALT profiles come from the scoring path, not a second forward loop."""
        from regrex.interpretation.genomic import visualization

        calls = []
        plot = visualization.plot_variant_effect
        monkeypatch.setattr(visualization, "plot_variant_effect", lambda **kw: calls.append(kw) or plot(**kw))
        run_variant_effects(conv_model, self._make_cfg(tmp_path, fasta_path, gwas_tsv), tmp_path)

        variants = VariantData.from_tsv(gwas_tsv, fasta_path, input_length=SEQ_LEN)
        profiles = regrex.variant_profiles(regrex.Model.from_module(conv_model), variants, tracks=[0])
        assert len(calls) == 1
        np.testing.assert_allclose(calls[0]["wt_bins"], profiles.reference[0, :, 0], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(calls[0]["alt_bins"], profiles.alternate[0, :, 0], rtol=1e-5, atol=1e-7)
        offset = calls[0]["var_pos"]
        assert variants.wt_sequences[0, offset] != variants.alt_sequences[0, offset], (
            "the marked position is the variant"
        )

    def test_output_has_delta_column(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert "delta_track_0" in df.columns
        assert len(df) == 1

    def test_ref_and_alt_columns(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        """Output must contain ref and alt columns derived from the FASTA."""
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert "ref" in df.columns
        assert "alt" in df.columns
        assert df["alt"].iloc[0] == "C"

    def test_matches_public_api(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        """The runner's TSV carries the same paired predictions as regrex.score_variants."""
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        variants = VariantData.from_tsv(gwas_tsv, fasta_path, input_length=SEQ_LEN)
        effects = regrex.score_variants(regrex.Model.from_module(conv_model), variants, tracks=[0])
        assert len(df) == len(effects.variants) == 1
        for column, expected in (("ref", effects.reference), ("alt", effects.alternate), ("delta", effects.delta)):
            np.testing.assert_allclose(df[f"{column}_track_0"].to_numpy(), expected[:, 0], rtol=1e-5)

    def test_log2_fold_change_column_matches_public_api(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        """`log2_fold_change` adds the column the Python result computes; it is absent by default."""
        pseudocount = 100.0  # larger than any prediction of the toy model, so every ratio is defined
        cfg = self._make_cfg(
            tmp_path,
            fasta_path,
            gwas_tsv,
            **{"variant_effects.log2_fold_change": True, "variant_effects.pseudocount": pseudocount},
        )
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        variants = VariantData.from_tsv(gwas_tsv, fasta_path, input_length=SEQ_LEN)
        effects = regrex.score_variants(regrex.Model.from_module(conv_model), variants, tracks=[0])
        np.testing.assert_allclose(
            df["log2fc_track_0"].to_numpy(), effects.log2_fold_change(pseudocount)[:, 0], rtol=1e-4, atol=1e-7
        )

        run_variant_effects(conv_model, self._make_cfg(tmp_path, fasta_path, gwas_tsv), tmp_path)
        assert "log2fc_track_0" not in pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t").columns

    def test_identity_mutation_gives_zero_delta(self, conv_model, tmp_path, fasta_path, tmp_path_factory):
        """When the risk allele equals the reference base, delta must be 0."""

        # Position 100 (1-based) in CHROM_SEQ = "ACGT" * 50 → index 99 → 99 % 4 = 3 → base T
        # Use T as the risk allele → identity mutation → ALT == WT → delta == 0
        gwas_path = tmp_path / "gwas_identity.tsv"
        _make_gwas_df(**{"STRONGEST SNP-RISK ALLELE": ["rs1-T"]}).to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert abs(df["delta_track_0"].iloc[0]) < 1e-6

    def test_skips_indel_allele(self, conv_model, tmp_path, fasta_path):
        """Multi-base alleles (indels) should be skipped; output file absent or empty."""
        gwas_path = tmp_path / "gwas_indel.tsv"
        _make_gwas_df(**{"STRONGEST SNP-RISK ALLELE": ["rs1-ACG"]}).to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path)
        run_variant_effects(conv_model, cfg, tmp_path)
        assert not (tmp_path / "variant_effects.tsv").exists()

    def test_skips_ambiguous_allele(self, conv_model, tmp_path, fasta_path):
        """Alleles encoded as '?' must be skipped."""
        gwas_path = tmp_path / "gwas_ambig.tsv"
        _make_gwas_df(**{"STRONGEST SNP-RISK ALLELE": ["rs1-?"]}).to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path)
        run_variant_effects(conv_model, cfg, tmp_path)
        assert not (tmp_path / "variant_effects.tsv").exists()

    def test_chr_prefix_normalisation(self, conv_model, tmp_path, fasta_path):
        """CHR_ID without 'chr' prefix should still match a FASTA key with prefix."""
        gwas_path = tmp_path / "gwas_chr.tsv"
        # Default fixture already uses '1' as CHR_ID, FASTA has 'chr1'
        _make_gwas_df().to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert len(df) == 1

    @pytest.mark.parametrize("assembly", [None, "GRCm39"])
    def test_multiple_target_indices(self, conv_model, tmp_path, fasta_path, gwas_tsv, assembly):
        """Both exports retain the requested track order and the configured reference assembly."""
        cfg = self._make_cfg(
            tmp_path,
            fasta_path,
            gwas_tsv,
            **{"variant_effects.target_idx": [2, 0], "variant_effects.reference_assembly": assembly},
        )
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert df.filter(regex=r"^delta_").columns.tolist() == ["delta_track_2", "delta_track_0"]
        targets = pd.read_csv(tmp_path / "targets.txt", sep="\t", keep_default_na=False)
        assert targets["index"].tolist() == [2, 0]
        assert targets["identifier"].tolist() == ["track_2", "track_0"]
        assert targets["genome"].tolist() == [assembly or ""] * 2

    def test_passthrough_of_gwas_columns(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        """All original GWAS columns plus target_idx and target_name must be present in the output."""
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_tsv)
        run_variant_effects(conv_model, cfg, tmp_path)
        df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        for col in ["CHR_ID", "CHR_POS", "SNPS", "DISEASE/TRAIT", "target_idx", "target_name"]:
            assert col in df.columns
        assert df["target_name"].iloc[0] == "track_0"
        assert int(df["target_idx"].iloc[0]) == 0

    def test_max_variants_cap(self, conv_model, tmp_path, fasta_path):
        """max_variants should cap how many rows are processed."""
        gwas_path = tmp_path / "gwas_multi.tsv"
        # 5 variants at positions 20, 40, 60, 80, 100 — all SNPs
        df = pd.DataFrame(
            {
                "CHR_ID": ["1"] * 5,
                "CHR_POS": [20, 40, 60, 80, 100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-C", "rs2-A", "rs3-T", "rs4-G", "rs5-C"],
                "SNPS": [f"rs{i}" for i in range(1, 6)],
                "DISEASE/TRAIT": ["trait"] * 5,
            }
        )
        df.to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path, **{"variant_effects.max_variants": 3})
        run_variant_effects(conv_model, cfg, tmp_path)
        out_df = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        assert len(out_df) <= 3

    def test_missing_required_column_raises(self, conv_model, tmp_path, fasta_path):
        """A ValueError is raised when a required column is absent from the GWAS file."""
        gwas_path = tmp_path / "gwas_bad.tsv"
        pd.DataFrame({"CHR_ID": ["1"], "CHR_POS": [100]}).to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(tmp_path, fasta_path, gwas_path)
        with pytest.raises(ValueError, match="STRONGEST SNP-RISK ALLELE"):
            run_variant_effects(conv_model, cfg, tmp_path)

    def test_prioritization_files_created_multi_track(self, conv_model, tmp_path, fasta_path):
        """When multiple tracks are specified, prioritization files should be created."""
        gwas_path = tmp_path / "gwas_multi.tsv"
        df = pd.DataFrame(
            {
                "CHR_ID": ["1"] * 5,
                "CHR_POS": [20, 40, 60, 80, 100],
                "STRONGEST SNP-RISK ALLELE": ["rs1-C", "rs2-A", "rs3-T", "rs4-G", "rs5-C"],
                "SNPS": [f"rs{i}" for i in range(1, 6)],
                "DISEASE/TRAIT": ["trait"] * 5,
            }
        )
        df.to_csv(gwas_path, sep="\t", index=False)
        cfg = self._make_cfg(
            tmp_path,
            fasta_path,
            gwas_path,
            **{
                "variant_effects.target_idx": [0, 1],
                "variant_effects.per_variant_ranking.enabled": True,
                "variant_effects.per_celltype_selection.enabled": True,
                "variant_effects.per_celltype_selection.method": "top_k",
                "variant_effects.per_celltype_selection.top_k": 3,
                "variant_effects.per_celltype_selection.save_plots": False,
            },
        )
        run_variant_effects(conv_model, cfg, tmp_path)

        # Check main output exists
        assert (tmp_path / "variant_effects.tsv").exists()

        # Check ranking file exists
        assert (tmp_path / "variant_rankings.tsv").exists()
        rankings_df = pd.read_csv(tmp_path / "variant_rankings.tsv", sep="\t")
        assert "rank_track_0" in rankings_df.columns
        assert "rank_track_1" in rankings_df.columns
        assert "percentile_track_0" in rankings_df.columns
        assert "n_tracks_significant" in rankings_df.columns

        # Check per-track files exist
        track_dir = tmp_path / "top_variants_by_track"
        assert track_dir.exists()
        assert (track_dir / "track_0_top_variants.tsv").exists()
        assert (track_dir / "track_1_top_variants.tsv").exists()

        # Check per-track files have expected columns
        track0_df = pd.read_csv(track_dir / "track_0_top_variants.tsv", sep="\t")
        assert "abs_delta" in track0_df.columns
        assert "threshold_used" in track0_df.columns
        assert "delta_percentile" in track0_df.columns

    def test_prioritization_disabled_single_track(self, conv_model, tmp_path, fasta_path, gwas_tsv):
        """Prioritization files should NOT be created when only one track is used."""
        cfg = self._make_cfg(
            tmp_path,
            fasta_path,
            gwas_tsv,
            **{
                "variant_effects.target_idx": 0,
                "variant_effects.per_variant_ranking.enabled": True,
                "variant_effects.per_celltype_selection.enabled": True,
            },
        )
        run_variant_effects(conv_model, cfg, tmp_path)

        # Main file should exist
        assert (tmp_path / "variant_effects.tsv").exists()

        # Prioritization files should NOT exist (single track)
        assert not (tmp_path / "variant_rankings.tsv").exists()
        assert not (tmp_path / "top_variants_by_track").exists()


# ---------------------------------------------------------------------------
# Prioritization helper functions
# ---------------------------------------------------------------------------


class TestComputeVariantRankings:
    """Tests for _compute_variant_rankings helper function."""

    def test_basic_ranking(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _compute_variant_rankings

        df = pd.DataFrame(
            {
                "SNP": ["rs1", "rs2", "rs3"],
                "delta_K562": [0.5, 0.1, 0.3],
                "delta_HepG2": [0.2, 0.8, 0.1],
            }
        )
        cfg = OmegaConf.create(
            {
                "include_percentiles": True,
                "include_binary_flags": True,
                "flag_threshold_k": 2,
            }
        )
        result = _compute_variant_rankings(df, ["K562", "HepG2"], cfg)

        # Check ranking columns
        assert "rank_K562" in result.columns
        assert "rank_HepG2" in result.columns
        assert result.loc[0, "rank_K562"] == 1  # rs1 has largest |delta| for K562
        assert result.loc[1, "rank_HepG2"] == 1  # rs2 has largest |delta| for HepG2

        # Check percentile columns
        assert "percentile_K562" in result.columns
        assert "percentile_HepG2" in result.columns

        # Check binary flags
        assert "is_top2_K562" in result.columns
        assert result.loc[0, "is_top2_K562"]  # rank 1 <= 2

        # Check n_tracks_significant
        assert "n_tracks_significant" in result.columns

    def test_ranking_uses_absolute_values(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _compute_variant_rankings

        df = pd.DataFrame(
            {
                "SNP": ["rs1", "rs2"],
                "delta_track": [-0.9, 0.3],  # Negative delta should rank first
            }
        )
        cfg = OmegaConf.create({"include_percentiles": False, "include_binary_flags": False})
        result = _compute_variant_rankings(df, ["track"], cfg)

        assert result.loc[0, "rank_track"] == 1  # |-0.9| > |0.3|
        assert result.loc[1, "rank_track"] == 2


class TestSelectTopVariantsForTrack:
    """Tests for _select_top_variants_for_track helper function."""

    def test_top_k_method(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame(
            {
                "SNP": ["rs1", "rs2", "rs3", "rs4", "rs5"],
                "delta_track": [0.9, 0.3, 0.7, 0.1, 0.5],
            }
        )
        cfg = OmegaConf.create({"method": "top_k", "top_k": 3, "min_effect_size": 0.0})
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        assert len(result) == 3
        assert threshold == 0.5  # 3rd largest value
        assert result.iloc[0]["SNP"] == "rs1"  # Sorted by abs_delta descending

    def test_fixed_threshold_method(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame(
            {
                "SNP": ["rs1", "rs2", "rs3"],
                "delta_track": [0.9, 0.05, 0.3],
            }
        )
        cfg = OmegaConf.create({"method": "fixed_threshold", "fixed_threshold": 0.2, "min_effect_size": 0.0})
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        assert len(result) == 2  # Only rs1 and rs3 have |delta| >= 0.2
        assert threshold == 0.2

    def test_percentile_method(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame({"SNP": [f"rs{i}" for i in range(100)], "delta_track": [i / 100.0 for i in range(100)]})
        cfg = OmegaConf.create({"method": "percentile", "percentile": 90, "min_effect_size": 0.0})
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        assert len(result) == 10  # Top 10%

    def test_adaptive_threshold_mad(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame(
            {"SNP": [f"rs{i}" for i in range(10)], "delta_track": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 1.0]}
        )
        cfg = OmegaConf.create(
            {
                "method": "adaptive_threshold",
                "adaptive_threshold": {"method": "mad", "n_mad": 2.0},
                "min_effect_size": 0.0,
            }
        )
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        # Median is 0.1, MAD is small, so threshold should be low
        # Only the outliers (0.9, 1.0) should be selected
        assert len(result) >= 2

    def test_adaptive_threshold_iqr(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame({"SNP": [f"rs{i}" for i in range(10)], "delta_track": [i / 10.0 for i in range(10)]})
        cfg = OmegaConf.create(
            {
                "method": "adaptive_threshold",
                "adaptive_threshold": {"method": "iqr", "n_iqr": 1.5},
                "min_effect_size": 0.0,
            }
        )
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        # Should select outliers beyond Q3 + 1.5*IQR
        assert isinstance(threshold, float)

    def test_adaptive_threshold_zscore(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame({"SNP": [f"rs{i}" for i in range(10)], "delta_track": [i / 10.0 for i in range(10)]})
        cfg = OmegaConf.create(
            {
                "method": "adaptive_threshold",
                "adaptive_threshold": {"method": "zscore", "n_std": 1.0},
                "min_effect_size": 0.0,
            }
        )
        result, threshold = _select_top_variants_for_track(df, "track", cfg)

        # Should select values beyond mean + 1*std
        assert len(result) < len(df)

    def test_min_effect_size_filter(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame(
            {
                "SNP": ["rs1", "rs2", "rs3"],
                "delta_track": [0.05, 0.03, 0.01],
            }
        )
        cfg = OmegaConf.create({"method": "top_k", "top_k": 10, "min_effect_size": 0.02})
        result, _ = _select_top_variants_for_track(df, "track", cfg)

        # Only rs1 and rs2 meet the minimum effect size
        assert len(result) == 2

    def test_output_columns(self):
        from omegaconf import OmegaConf

        from regrex.inference_tasks.variant_effects import _select_top_variants_for_track

        df = pd.DataFrame({"SNP": ["rs1", "rs2"], "delta_track": [0.9, 0.3]})
        cfg = OmegaConf.create({"method": "top_k", "top_k": 2, "min_effect_size": 0.0})
        result, _ = _select_top_variants_for_track(df, "track", cfg)

        # Check expected output columns
        assert "abs_delta" in result.columns
        assert "threshold_used" in result.columns
        assert "delta_percentile" in result.columns
        assert result["abs_delta"].iloc[0] >= result["abs_delta"].iloc[1]  # Sorted descending


# ---------------------------------------------------------------------------
# run_marginalization_analysis — regression tests
# ---------------------------------------------------------------------------


class TestRunMarginalization:
    def test_method_motifs_and_positions_are_used(self, conv_model: ConvScalarModel, tmp_path: Path) -> None:
        from omegaconf import OmegaConf

        method_cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "conf" / "method" / "marginalization.yaml")
        method_cfg.motifs = ["GATAA"]
        method_cfg.batch_size = 1
        method_cfg.position_testing.enabled = True
        cfg = OmegaConf.create({"method": method_cfg, "species": None})
        seq_data = SequenceData.from_model(["ACGT" * (SEQ_LEN // 4)], model=conv_model)

        run_marginalization(conv_model, seq_data, cfg, "cpu", tmp_path)

        results = torch.load(tmp_path / "marginalization_results.pt", weights_only=False)
        assert set(results) == {"GATAA"}
        assert results["GATAA"]["predictions_before"].shape[0] == 1
        positions = results["GATAA"]["position_effects"]
        assert set(positions) == {"left_quarter", "center", "right_quarter"}
        assert [positions[name]["fraction"] for name in positions] == [0.25, 0.5, 0.75]


class TestRunMarginalizationAnalysis:
    """Regression tests for the marginalization task."""

    def _make_seq_data(self, seq_len: int, padding_frac: float = 0.0) -> SequenceData:
        """Build a SequenceData where a fraction of each sequence is padding."""
        from regrex.utils.sequence_encoding import PADDING_INDEX

        seqs = ["ACGT" * (seq_len // 4) + "A" * (seq_len % 4)]
        seq_data = SequenceData(seqs, input_length=seq_len)

        if padding_frac > 0:
            n_pad = int(seq_len * padding_frac)
            seq_data._integer_encoded[:, -n_pad:] = PADDING_INDEX  # type: ignore[attr-defined]

        return seq_data

    def test_padded_sequences_do_not_raise(self, tmp_path: Path):
        """Regression: padded sequences are accepted; padding is held fixed and reaches the model as encoded."""
        from regrex.interpretation.marginalization_analysis import run_marginalization_analysis
        from tests.interpretation.conftest import ConvScalarModel

        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
        model.eval()

        # Half of each sequence is padding — almost all positions are 0.25 in one-hot.
        seq_data = self._make_seq_data(SEQ_LEN, padding_frac=0.5)

        results = run_marginalization_analysis(
            model=model,
            seq_data=seq_data,
            motifs=["GATAA"],
            device="cpu",
            batch_size=2,
            output_dir=tmp_path,
        )
        assert "GATAA" in results
        with torch.no_grad():
            expected = model.forward_onehot(seq_data.one_hot)
        torch.testing.assert_close(results["GATAA"]["predictions_before"], expected)

    def test_iupac_n_motif_does_not_raise(self, tmp_path: Path):
        """Regression: motifs containing N (IUPAC wildcard) should be accepted, not error."""
        from regrex.interpretation.marginalization_analysis import run_marginalization_analysis
        from tests.interpretation.conftest import ConvScalarModel

        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
        model.eval()

        seq_data = self._make_seq_data(SEQ_LEN)

        results = run_marginalization_analysis(
            model=model,
            seq_data=seq_data,
            motifs=["CANNTG"],
            device="cpu",
            batch_size=2,
            output_dir=tmp_path,
        )
        assert "CANNTG" in results
