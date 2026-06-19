"""Tests for marginalization analysis."""

import random
import tempfile
from pathlib import Path

import pytest
import torch

from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.interpretation.marginalization_analysis import (
    compare_motif_effects,
    run_marginalization_analysis,
)

SEQ_LEN = 1000


@pytest.fixture
def simple_model():
    """Create a simple mock model for testing."""

    class SimpleModel(torch.nn.Module):
        """Simple model that returns constant predictions."""

        input_length = SEQ_LEN
        bin_size = 1

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 16, kernel_size=3, padding=1)
            self.fc = torch.nn.Linear(16, 10)  # 10 output tracks

        def forward(self, x):
            # x shape: (batch, 4, length) — channels-first one-hot from tangermeme
            features = self.conv(x)  # (batch, 16, length)
            pooled = features.mean(dim=2)  # (batch, 16)
            out = self.fc(pooled)  # (batch, 10)
            return out.unsqueeze(1)

    return SimpleModel()


@pytest.fixture
def test_seq_data():
    """Create test sequences as SequenceData."""
    seqs = ["".join(random.choice("ACGT") for _ in range(SEQ_LEN)) for _ in range(4)]
    return SequenceData(seqs, input_length=SEQ_LEN)


class TestMarginalizationAnalysis:
    """Test marginalization analysis functions."""

    def test_basic_marginalization(self, simple_model, test_seq_data):
        """Test basic marginalization with a single motif."""
        results = run_marginalization_analysis(
            model=simple_model,
            seq_data=test_seq_data,
            motifs=["GATAA"],
            device="cpu",
            batch_size=2,
        )

        assert "GATAA" in results
        assert "mean_effect" in results["GATAA"]
        assert "max_effect" in results["GATAA"]
        assert "predictions_before" in results["GATAA"]
        assert "predictions_after" in results["GATAA"]

    def test_multiple_motifs(self, simple_model, test_seq_data):
        """Test marginalization with multiple motifs."""
        motifs = ["GATAA", "CACGTG", "CAGCTG"]

        results = run_marginalization_analysis(model=simple_model, seq_data=test_seq_data, motifs=motifs, device="cpu")

        assert len(results) == len(motifs)
        for motif in motifs:
            assert motif in results
            assert isinstance(results[motif]["mean_effect"], float)
            assert isinstance(results[motif]["max_effect"], float)

    def test_position_testing(self, simple_model, test_seq_data):
        """Test position-specific marginalization."""
        position_config = {
            "enabled": True,
            "motif_index": 0,
            "positions": [
                {"name": "left", "fraction": 0.25},
                {"name": "center", "fraction": 0.5},
                {"name": "right", "fraction": 0.75},
            ],
        }

        results = run_marginalization_analysis(
            model=simple_model,
            seq_data=test_seq_data,
            motifs=["GATAA", "CACGTG"],
            device="cpu",
            position_testing=position_config,
        )

        assert "position_effects" in results["GATAA"]
        pos_effects = results["GATAA"]["position_effects"]

        assert "left" in pos_effects
        assert "center" in pos_effects
        assert "right" in pos_effects

        for pos_name in ["left", "center", "right"]:
            assert "position" in pos_effects[pos_name]
            assert "fraction" in pos_effects[pos_name]
            assert "mean_effect" in pos_effects[pos_name]

    def test_output_directory_creation(self, simple_model, test_seq_data):
        """Test that output files are created when output_dir is provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            run_marginalization_analysis(
                model=simple_model,
                seq_data=test_seq_data,
                motifs=["GATAA", "CACGTG"],
                device="cpu",
                output_dir=output_dir,
            )

            assert (output_dir / "marginalization_summary.txt").exists()

    def test_position_plot_creation(self, simple_model, test_seq_data):
        """Test that position effect plots are created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            position_config = {
                "enabled": True,
                "positions": [
                    {"name": "left", "fraction": 0.25},
                    {"name": "right", "fraction": 0.75},
                ],
            }

            run_marginalization_analysis(
                model=simple_model,
                seq_data=test_seq_data,
                motifs=["GATAA"],
                device="cpu",
                position_testing=position_config,
                output_dir=output_dir,
            )

            assert (output_dir / "marginalization_position_effects_GATAA.png").exists()

    def test_compare_motif_effects(self, simple_model, test_seq_data):
        """Test motif effects comparison visualization."""
        results = run_marginalization_analysis(
            model=simple_model,
            seq_data=test_seq_data,
            motifs=["GATAA", "CACGTG", "CAGCTG", "TATA", "CAAT"],
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            compare_motif_effects(results, top_k=3, output_dir=output_dir)

            assert (output_dir / "motif_effects_comparison.png").exists()

    def test_empty_motif_list(self, simple_model, test_seq_data):
        """Test handling of empty motif list."""
        results = run_marginalization_analysis(model=simple_model, seq_data=test_seq_data, motifs=[], device="cpu")

        assert len(results) == 0

    def test_ambiguous_motif_validation(self, simple_model, test_seq_data):
        """Test that motifs with ambiguous IUPAC bases other than N are rejected."""
        with pytest.raises(ValueError, match="ambiguous or invalid bases"):
            run_marginalization_analysis(
                model=simple_model,
                seq_data=test_seq_data,
                motifs=["CARGTG"],  # R is ambiguous (A or G)
                device="cpu",
            )

        with pytest.raises(ValueError, match="ambiguous or invalid bases"):
            run_marginalization_analysis(
                model=simple_model,
                seq_data=test_seq_data,
                motifs=["GATAA", "CACGTG", "RCGY"],  # R and Y are ambiguous bases
                device="cpu",
            )
