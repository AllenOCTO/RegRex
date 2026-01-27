"""
Tests for EnformerWrapper model properties and predict_on_sequence functionality.

Test coverage includes:
- Model properties (input_length, bin_size, output_bins, etc.)
- Input validation
- predict_on_sequence method (single and multi-species)
- Signal extraction with metadata
- Error handling
"""

import pytest
import torch
from unittest.mock import Mock, patch, MagicMock

from enhancerdesigner.models.enformer import EnformerWrapper


@pytest.fixture
def mock_enformer_from_hparams():
    """Mock Enformer.from_hparams to avoid loading actual model."""
    with patch('enhancerdesigner.models.enformer.Enformer.from_hparams') as mock:
        # Create a mock model that returns predictable outputs
        mock_model = Mock()
        mock_model.use_checkpointing = False
        
        # Make the mock callable and return a dict
        mock_model.side_effect = lambda seq: {
            "human": torch.randn(seq.shape[0], 896, 5313)
        }
        
        mock.return_value = mock_model
        yield mock


@pytest.fixture
def mock_enformer_multi_species():
    """Mock Enformer for multi-species models."""
    with patch('enhancerdesigner.models.enformer.Enformer.from_hparams') as mock:
        mock_model = Mock()
        mock_model.use_checkpointing = False
        
        # Make the mock callable and return multi-species dict
        mock_model.side_effect = lambda seq: {
            "human": torch.randn(seq.shape[0], 896, 5313),
            "mouse": torch.randn(seq.shape[0], 896, 5313),
        }
        
        mock.return_value = mock_model
        yield mock


class TestModelProperties:
    """Test model property accessors."""

    def test_input_length_property(self, mock_enformer_from_hparams):
        """Test input_length property."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        assert wrapper.input_length == 196608

    def test_bin_size_property(self, mock_enformer_from_hparams):
        """Test bin_size property."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        assert wrapper.bin_size == 128

    def test_output_bins_property(self, mock_enformer_from_hparams):
        """Test output_bins property."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        assert wrapper.output_bins == 896

    def test_output_length_bp_property(self, mock_enformer_from_hparams):
        """Test output_length_bp computed property."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        # output_bins * bin_size
        assert wrapper.output_length_bp == 896 * 128
        assert wrapper.output_length_bp == 114688

    def test_receptive_field_property(self, mock_enformer_from_hparams):
        """Test receptive_field property."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        # Should equal input_length for Enformer
        assert wrapper.receptive_field == 196608

    def test_default_bin_size(self, mock_enformer_from_hparams):
        """Test default bin_size when not specified."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            output_bins=896
        )
        assert wrapper.bin_size == 128  # Default

    def test_default_output_bins(self, mock_enformer_from_hparams):
        """Test default output_bins when not specified."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128
        )
        assert wrapper.output_bins == 896  # Default

    def test_custom_parameters(self, mock_enformer_from_hparams):
        """Test custom bin_size and output_bins."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=131072,
            bin_size=64,
            output_bins=2048
        )
        assert wrapper.input_length == 131072
        assert wrapper.bin_size == 64
        assert wrapper.output_bins == 2048
        assert wrapper.output_length_bp == 2048 * 64


class TestForwardPass:
    """Test forward pass and input validation."""

    def test_basic_forward_pass(self, mock_enformer_from_hparams):
        """Test basic forward pass with correct input size."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(2, 196608, 4)  # [B, L, 4]
        output = wrapper.forward(seq)
        
        # Should return single-species output (not dict)
        assert isinstance(output, torch.Tensor)
        assert output.shape == (2, 896, 5313)

    def test_forward_pass_multi_species(self, mock_enformer_multi_species):
        """Test forward pass with multi-species output."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},  # Multi-species output_heads
            input_length=196608,
            bin_size=128,
            output_bins=896,
            heads={"human": dict(human=5313), "mouse": dict(mouse=5313)}
        )
        
        seq = torch.randn(2, 196608, 4)
        output = wrapper.forward(seq)
        
        # Should return dict for multi-species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (2, 896, 5313)
        assert output["mouse"].shape == (2, 896, 5313)

    def test_input_length_validation(self, mock_enformer_from_hparams):
        """Test input length validation."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        # Wrong input length
        seq = torch.randn(2, 100000, 4)
        
        with pytest.raises(ValueError, match="Input sequence length .* does not match"):
            wrapper.forward(seq)

    def test_forward_with_correct_input(self, mock_enformer_from_hparams):
        """Test that correct input length passes validation."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        output = wrapper.forward(seq)
        
        assert output.shape == (1, 896, 5313)


class TestPredictOnSequence:
    """Test predict_on_sequence method."""

    def test_predict_without_extraction(self, mock_enformer_from_hparams):
        """Test predict_on_sequence without signal extraction."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {
            "original_length": 256,
            "left_pad": 98176,
            "right_pad": 98176
        }
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=False
        )
        
        # Should return full output
        assert output.shape == (1, 896, 5313)
        assert info["extracted_design"] is False
        assert "bin_mapping" in info
        assert "metadata" in info

    def test_predict_with_extraction(self, mock_enformer_from_hparams):
        """Test predict_on_sequence with signal extraction."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        # 256bp region = 2 bins at 128bp/bin
        metadata = {
            "original_length": 256,
            "left_pad": 98176,  # Centered and aligned
            "right_pad": 98176
        }
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # Should extract only 2 bins
        assert output.shape == (1, 2, 5313)
        assert info["extracted_design"] is True
        assert info["bin_mapping"]["design_bins_count"] == 2

    def test_predict_multi_species_without_species_arg(self, mock_enformer_multi_species):
        """Test multi-species prediction returning all species."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},  # Multi-species output_heads
            input_length=196608,
            bin_size=128,
            output_bins=896,
            heads={"human": dict(human=5313), "mouse": dict(mouse=5313)}
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 98176}
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, species=None, extract_design=True
        )
        
        # Should return dict with all species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (1, 2, 5313)
        assert output["mouse"].shape == (1, 2, 5313)

    def test_predict_multi_species_specific_species(self, mock_enformer_multi_species):
        """Test multi-species prediction for specific species."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},  # Multi-species output_heads
            input_length=196608,
            bin_size=128,
            output_bins=896,
            heads={"human": dict(human=5313), "mouse": dict(mouse=5313)}
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 98176}
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, species="human", extract_design=True
        )
        
        # Should return tensor for single species
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, 2, 5313)

    def test_predict_invalid_species(self, mock_enformer_multi_species):
        """Test error when requesting invalid species."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},  # Multi-species output_heads
            input_length=196608,
            bin_size=128,
            output_bins=896,
            heads={"human": dict(human=5313), "mouse": dict(mouse=5313)}
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 98176}
        
        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.predict_on_sequence(
                seq, metadata, species="dog", extract_design=True
            )

    def test_predict_batch(self, mock_enformer_from_hparams):
        """Test prediction on batch of sequences."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        batch_size = 5
        seq = torch.randn(batch_size, 196608, 4)
        metadata = {"original_length": 512, "left_pad": 98048}
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # 512bp = 4 bins
        assert output.shape == (batch_size, 4, 5313)

    def test_predict_different_sequence_lengths(self, mock_enformer_from_hparams):
        """Test prediction with different sequence lengths."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        
        # Test with different original_length values
        test_cases = [
            (128, 1),   # 1 bin
            (256, 2),   # 2 bins
            (512, 4),   # 4 bins
            (1024, 8),  # 8 bins
            (2048, 16), # 16 bins
        ]
        
        for original_length, expected_bins in test_cases:
            # Align padding to bin boundaries to get exact bin counts
            left_pad = (196608 - original_length) // 2
            left_pad = (left_pad // 128) * 128  # Align to bin size
            
            metadata = {
                "original_length": original_length,
                "left_pad": left_pad
            }
            
            output, info = wrapper.predict_on_sequence(
                seq, metadata, extract_design=True
            )
            
            assert output.shape == (1, expected_bins, 5313)
            assert info["bin_mapping"]["design_bins_count"] == expected_bins


class TestBinMapping:
    """Test bin mapping information."""

    def test_bin_mapping_returned(self, mock_enformer_from_hparams):
        """Test that bin mapping info is returned."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 98176}
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        bin_mapping = info["bin_mapping"]
        assert "design_bin_start" in bin_mapping
        assert "design_bin_end" in bin_mapping
        assert "design_bins_count" in bin_mapping
        assert "bin_size" in bin_mapping
        assert "total_bins" in bin_mapping

    def test_bin_mapping_calculations(self, mock_enformer_from_hparams):
        """Test bin mapping calculations are correct."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        # 2048bp centered = 16 bins
        left_pad = (196608 - 2048) // 2
        left_pad = (left_pad // 128) * 128  # Align to bins
        
        metadata = {"original_length": 2048, "left_pad": left_pad}
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        bin_mapping = info["bin_mapping"]
        assert bin_mapping["design_bins_count"] == 16
        assert bin_mapping["bin_size"] == 128
        assert bin_mapping["total_bins"] == 896
        
        # Check that bins are reasonably positioned (not at edges)
        bin_start = bin_mapping["design_bin_start"]
        bin_end = bin_mapping["design_bin_end"]
        # Should be within the output range
        assert 0 <= bin_start < bin_end <= 896
        # Should occupy a reasonable portion near center
        assert bin_start > 100  # Not too close to start
        assert bin_end < 796    # Not too close to end


class TestMetadata:
    """Test metadata handling."""

    def test_metadata_preserved(self, mock_enformer_from_hparams):
        """Test that original metadata is preserved in output."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {
            "original_length": 256,
            "left_pad": 98176,
            "right_pad": 98176,
            "original_chrom": "chr9",
            "original_start": 72898724,
            "original_end": 72898980,
        }
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # Original metadata should be in info
        assert info["metadata"] == metadata
        assert info["metadata"]["original_chrom"] == "chr9"

    def test_minimal_metadata(self, mock_enformer_from_hparams):
        """Test with minimal metadata (only required fields)."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256}  # Minimal metadata
        
        output, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # Should work with minimal metadata (assumes left_pad=0)
        assert output.shape[1] == 2  # 256bp = 2 bins


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""

    def test_typical_inference_workflow(self, mock_enformer_from_hparams):
        """Test typical inference workflow."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        # Simulate getting a padded sequence
        original_length = 217  # Some odd length
        adjusted_length = 256  # Rounded to bin multiple
        left_pad = 98176
        
        seq = torch.randn(1, 196608, 4)
        metadata = {
            "original_length": adjusted_length,
            "left_pad": left_pad,
            "right_pad": 196608 - adjusted_length - left_pad
        }
        
        # Run inference
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # Should extract 2 bins (256bp / 128)
        assert predictions.shape == (1, 2, 5313)
        assert info["extracted_design"] is True
        assert info["bin_mapping"]["design_bins_count"] == 2

    def test_multiple_regions_batch(self, mock_enformer_from_hparams):
        """Test inference on multiple regions in a batch."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        batch_size = 10
        seq = torch.randn(batch_size, 196608, 4)
        
        # All sequences have same padding (common case)
        metadata = {"original_length": 512, "left_pad": 98048}
        
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # 512bp = 4 bins
        assert predictions.shape == (batch_size, 4, 5313)

    def test_full_output_without_extraction(self, mock_enformer_from_hparams):
        """Test getting full output for visualization/analysis."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 98176}
        
        # Get full output
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=False
        )
        
        # Should return all 896 bins
        assert predictions.shape == (1, 896, 5313)
        assert info["extracted_design"] is False


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_bin_sequence(self, mock_enformer_from_hparams):
        """Test extraction of single bin."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        # Align padding to bin boundaries for exact single-bin extraction
        left_pad = (196608 - 128) // 2
        left_pad = (left_pad // 128) * 128  # Align to bin size
        metadata = {"original_length": 128, "left_pad": left_pad}
        
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        assert predictions.shape == (1, 1, 5313)

    def test_large_sequence_many_bins(self, mock_enformer_from_hparams):
        """Test extraction of many bins."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        # Large sequence: 10240bp = 80 bins
        metadata = {"original_length": 10240, "left_pad": 93184}
        
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        assert predictions.shape == (1, 80, 5313)

    def test_zero_left_pad(self, mock_enformer_from_hparams):
        """Test when sequence starts at position 0."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896
        )
        
        seq = torch.randn(1, 196608, 4)
        metadata = {"original_length": 256, "left_pad": 0}
        
        predictions, info = wrapper.predict_on_sequence(
            seq, metadata, extract_design=True
        )
        
        # Should extract from the beginning
        assert predictions.shape == (1, 2, 5313)
        assert info["bin_mapping"]["design_bin_start"] == 0
