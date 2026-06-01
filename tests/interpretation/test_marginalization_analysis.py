"""Tests for marginalization analysis."""

import tempfile
from pathlib import Path

import pytest
import torch

from enhancerdesigner.interpretation.marginalization_analysis import (
    compare_motif_effects,
    run_marginalization_analysis,
)


@pytest.fixture
def simple_model():
    """Create a simple mock model for testing."""

    class SimpleModel(torch.nn.Module):
        """Simple model that returns constant predictions."""

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 16, kernel_size=3, padding=1)
            self.fc = torch.nn.Linear(16, 10)  # 10 output tracks

        def forward(self, x):
            # x shape: (batch, 4, length)
            # Simple convolution
            features = self.conv(x)  # (batch, 16, length)

            # Global average pooling
            pooled = features.mean(dim=2)  # (batch, 16)

            # Output predictions
            out = self.fc(pooled)  # (batch, 10)

            # Reshape to (batch, 1, 10) for compatibility
            return out.unsqueeze(1)

    return SimpleModel()


@pytest.fixture
def test_sequences():
    """Create test sequences as proper one-hot encoded."""
    # Create proper one-hot sequences: (batch=4, channels=4, length=1000)
    batch_size, length = 4, 1000
    sequences = torch.zeros(batch_size, 4, length)

    # For each position, randomly select one nucleotide channel to be 1
    for i in range(batch_size):
        for j in range(length):
            channel = torch.randint(0, 4, (1,)).item()
            sequences[i, channel, j] = 1.0

    return sequences


class TestMarginalizationAnalysis:
    """Test marginalization analysis functions."""

    def test_basic_marginalization(self, simple_model, test_sequences):
        """Test basic marginalization with a single motif."""
        results = run_marginalization_analysis(
            model=simple_model,
            sequences=test_sequences,
            motifs=["GATAA"],
            device="cpu",
            batch_size=2,
        )

        assert "GATAA" in results
        assert "mean_effect" in results["GATAA"]
        assert "max_effect" in results["GATAA"]
        assert "predictions_before" in results["GATAA"]
        assert "predictions_after" in results["GATAA"]

    def test_multiple_motifs(self, simple_model, test_sequences):
        """Test marginalization with multiple motifs."""
        motifs = ["GATAA", "CACGTG", "CAGCTG"]

        results = run_marginalization_analysis(
            model=simple_model, sequences=test_sequences, motifs=motifs, device="cpu"
        )

        assert len(results) == len(motifs)
        for motif in motifs:
            assert motif in results
            assert isinstance(results[motif]["mean_effect"], float)
            assert isinstance(results[motif]["max_effect"], float)

    def test_position_testing(self, simple_model, test_sequences):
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
            sequences=test_sequences,
            motifs=["GATAA", "CACGTG"],
            device="cpu",
            position_testing=position_config,
        )

        # First motif should have position effects
        assert "position_effects" in results["GATAA"]
        pos_effects = results["GATAA"]["position_effects"]

        assert "left" in pos_effects
        assert "center" in pos_effects
        assert "right" in pos_effects

        for pos_name in ["left", "center", "right"]:
            assert "position" in pos_effects[pos_name]
            assert "fraction" in pos_effects[pos_name]
            assert "mean_effect" in pos_effects[pos_name]

    def test_output_directory_creation(self, simple_model, test_sequences):
        """Test that output files are created when output_dir is provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            run_marginalization_analysis(
                model=simple_model,
                sequences=test_sequences,
                motifs=["GATAA", "CACGTG"],
                device="cpu",
                output_dir=output_dir,
            )

            # Check that summary file was created
            assert (output_dir / "marginalization_summary.txt").exists()

    def test_position_plot_creation(self, simple_model, test_sequences):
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
                sequences=test_sequences,
                motifs=["GATAA"],
                device="cpu",
                position_testing=position_config,
                output_dir=output_dir,
            )

            # Check that position plot was created
            assert (output_dir / "marginalization_position_effects_GATAA.png").exists()

    def test_channels_last_conversion(self, simple_model):
        """Test that channels_last sequences are converted correctly."""
        # Create proper one-hot sequences in channels_last format: (batch, length, channels)
        batch_size, length = 4, 1000
        sequences_cl = torch.zeros(batch_size, length, 4)

        # For each position, randomly select one nucleotide channel to be 1
        for i in range(batch_size):
            for j in range(length):
                channel = torch.randint(0, 4, (1,)).item()
                sequences_cl[i, j, channel] = 1.0

        results = run_marginalization_analysis(
            model=simple_model, sequences=sequences_cl, motifs=["GATAA"], device="cpu"
        )

        # Should work without errors
        assert "GATAA" in results

    def test_compare_motif_effects(self, simple_model, test_sequences):
        """Test motif effects comparison visualization."""
        results = run_marginalization_analysis(
            model=simple_model,
            sequences=test_sequences,
            motifs=["GATAA", "CACGTG", "CAGCTG", "TATA", "CAAT"],
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            compare_motif_effects(results, top_k=3, output_dir=output_dir)

            # Check that comparison plot was created
            assert (output_dir / "motif_effects_comparison.png").exists()

    def test_empty_motif_list(self, simple_model, test_sequences):
        """Test handling of empty motif list."""
        # Should handle gracefully
        results = run_marginalization_analysis(model=simple_model, sequences=test_sequences, motifs=[], device="cpu")

        assert len(results) == 0

    def test_ambiguous_motif_validation(self, simple_model, test_sequences):
        """Test that motifs with ambiguous bases are rejected with a clear error."""
        with pytest.raises(ValueError, match="ambiguous or invalid bases"):
            run_marginalization_analysis(
                model=simple_model,
                sequences=test_sequences,
                motifs=["CANNTG"],  # Contains N's
                device="cpu",
            )

        with pytest.raises(ValueError, match="ambiguous or invalid bases"):
            run_marginalization_analysis(
                model=simple_model,
                sequences=test_sequences,
                motifs=["GATAA", "CACGTG", "RCGY"],  # RCGY contains ambiguous bases
                device="cpu",
            )
