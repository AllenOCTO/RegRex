"""
Tests for BorzoiWrapper model properties and predict_on_sequence functionality.

Test coverage includes:
- Model properties (input_length, bin_size, output_bins, etc.)
- Input validation
- predict_on_sequence method (single and multi-species)
- Signal extraction with metadata
- Error handling
"""

from unittest.mock import Mock, patch

import pytest
import torch

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.models.borzoi import BorzoiWrapper


@pytest.fixture
def mock_borzoi_from_hparams():
    """Mock Borzoi.from_hparams to avoid loading actual model."""
    with patch("enhancerdesigner.models.borzoi.Borzoi.from_hparams") as mock:
        # Create a mock model that returns predictable outputs
        mock_model = Mock()
        mock_model.use_checkpointing = False

        # Make the mock callable and return a tensor (not dict)
        # Borzoi returns (B, tracks, T) which gets transposed to (B, T, tracks)
        def mock_forward(seq, head="human"):
            # Return (B, tracks, bins) format - Borzoi native format
            # Preserve requires_grad if input has it
            output = torch.randn(seq.shape[0], 7611, 1024)
            if seq.requires_grad:
                output = output.requires_grad_(True)
            return output

        mock_model.side_effect = mock_forward

        mock.return_value = mock_model
        yield mock


@pytest.fixture
def mock_borzoi_multi_species():
    """Mock Borzoi for multi-species models."""
    with patch("enhancerdesigner.models.borzoi.Borzoi.from_hparams") as mock:
        mock_model = Mock()
        mock_model.use_checkpointing = False

        # Make the mock callable and return a tensor based on head parameter
        # The wrapper will call this multiple times with different head values
        def mock_forward(seq, head="human"):
            # Return (B, tracks, bins) format - Borzoi native format
            # Preserve requires_grad if input has it
            output = torch.randn(seq.shape[0], 7611, 1024)
            if seq.requires_grad:
                output = output.requires_grad_(True)
            return output

        mock_model.side_effect = mock_forward

        mock.return_value = mock_model
        yield mock


class TestModelProperties:
    """Test model property accessors."""

    def test_input_length_property(self, mock_borzoi_from_hparams):
        """Test input_length property."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)
        assert wrapper.input_length == 524288

    def test_bin_size_property(self, mock_borzoi_from_hparams):
        """Test bin_size property."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)
        assert wrapper.bin_size == 32

    def test_output_bins_property(self, mock_borzoi_from_hparams):
        """Test output_bins property."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)
        assert wrapper.output_bins == 1024

    def test_output_length_bp_property(self, mock_borzoi_from_hparams):
        """Test output_length_bp computed property."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)
        # output_bins * bin_size
        assert wrapper.output_length_bp == 1024 * 32
        assert wrapper.output_length_bp == 32768

    def test_receptive_field_property(self, mock_borzoi_from_hparams):
        """Test receptive_field property."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)
        # Should equal input_length for Borzoi
        assert wrapper.receptive_field == 524288

    def test_default_bin_size(self, mock_borzoi_from_hparams):
        """Test default bin_size when not specified."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, output_bins=1024)
        assert wrapper.bin_size == 32  # Default

    def test_default_output_bins(self, mock_borzoi_from_hparams):
        """Test default output_bins when not specified."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=196608, bin_size=32)
        assert wrapper.output_bins == 6144  # Default for Borzoi

    def test_custom_parameters(self, mock_borzoi_from_hparams):
        """Test custom bin_size and output_bins."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=262144, bin_size=64, output_bins=4096)
        assert wrapper.input_length == 262144
        assert wrapper.bin_size == 64
        assert wrapper.output_bins == 4096
        assert wrapper.output_length_bp == 4096 * 64


class TestForwardPass:
    """Test forward pass and input validation."""

    def test_basic_forward_pass(self, mock_borzoi_from_hparams):
        """Test basic forward pass with correct input size."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(2, 524288, 4)  # [B, L, 4]
        output = wrapper.forward(seq)

        # Should return single-species output (not dict)
        assert isinstance(output, torch.Tensor)
        assert output.shape == (2, 1024, 7611)

    def test_forward_pass_multi_species(self, mock_borzoi_multi_species):
        """Test forward pass with multi-species output."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},  # Multi-species output_heads
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(2, 524288, 4)
        output = wrapper.forward(seq)

        # Should return dict for multi-species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (2, 1024, 7611)
        assert output["mouse"].shape == (2, 1024, 7611)

    def test_input_length_validation(self, mock_borzoi_from_hparams):
        """Test input length validation."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        # Wrong input length
        seq = torch.randn(2, 100000, 4)

        with pytest.raises(ValueError, match="Input sequence length .* does not match"):
            wrapper.forward(seq)

    def test_forward_with_correct_input(self, mock_borzoi_from_hparams):
        """Test that correct input length passes validation."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        output = wrapper.forward(seq)

        assert output.shape == (1, 1024, 7611)

    def test_integer_input_conversion(self, mock_borzoi_from_hparams):
        """Test that integer-encoded input is converted to one-hot."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        # Integer-encoded input [B, L]
        seq = torch.randint(0, 4, (2, 524288))
        output = wrapper.forward(seq)

        assert output.shape == (2, 1024, 7611)


class TestPredictOnSequence:
    """Test predict_on_sequence method."""

    def test_predict_without_extraction(self, mock_borzoi_from_hparams):
        """Test predict_on_sequence without signal extraction."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        # For Borzoi: output covers 1024 * 32 = 32768bp
        # Use left_pad within valid range for output bins
        metadata = {"original_length": 256, "left_pad": 16256, "right_pad": 16256}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=False)

        # Should return full output
        assert output.shape == (1, 1024, 7611)
        assert info["extracted_design"] is False
        assert "bin_mapping" in info
        assert "metadata" in info

    def test_predict_with_extraction(self, mock_borzoi_from_hparams):
        """Test predict_on_sequence with signal extraction."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        # 256bp region = 8 bins at 32bp/bin (Borzoi output covers 32768bp)
        # Center the region: left_pad = (32768 - 256) / 2 ≈ 16256
        metadata = {
            "original_length": 256,
            "left_pad": 16256,  # Centered within output range
            "right_pad": 16256,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Should extract only 8 bins
        assert output.shape == (1, 8, 7611)
        assert info["extracted_design"] is True
        assert info["bin_mapping"]["design_bins_count"] == 8

    def test_predict_multi_species_without_species_arg(self, mock_borzoi_multi_species):
        """Test multi-species prediction returning all species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},  # Multi-species output_heads
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(1, 524288, 4)
        metadata = {"original_length": 256, "left_pad": 16256}

        output, info = wrapper.predict_on_sequence(seq, metadata, species=None, extract_design=True)

        # Should return dict with all species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (1, 8, 7611)
        assert output["mouse"].shape == (1, 8, 7611)

    def test_predict_multi_species_specific_species(self, mock_borzoi_multi_species):
        """Test multi-species prediction for specific species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},  # Multi-species output_heads
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(1, 524288, 4)
        metadata = {"original_length": 256, "left_pad": 16256}

        output, info = wrapper.predict_on_sequence(seq, metadata, species="human", extract_design=True)

        # Should return tensor for single species
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, 8, 7611)

    def test_predict_invalid_species(self, mock_borzoi_multi_species):
        """Test error when requesting invalid species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},  # Multi-species output_heads
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(1, 524288, 4)
        metadata = {"original_length": 256, "left_pad": 16256}

        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.predict_on_sequence(seq, metadata, species="dog", extract_design=True)

    def test_predict_batch(self, mock_borzoi_from_hparams):
        """Test prediction on batch of sequences."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        batch_size = 5
        seq = torch.randn(batch_size, 524288, 4)
        # Left pad within valid output range
        metadata = {"original_length": 512, "left_pad": 16128}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # 512bp = 16 bins at 32bp/bin
        assert output.shape == (batch_size, 16, 7611)

    def test_predict_different_sequence_lengths(self, mock_borzoi_from_hparams):
        """Test prediction with different sequence lengths."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)

        # Test with different original_length values
        # left_pad aligned to bin boundaries for exact bin counts
        test_cases = [
            (32, 16384, 1),  # 1 bin - bin 512
            (64, 16352, 2),  # 2 bins - bins 511-512
            (128, 16320, 4),  # 4 bins - bins 510-513
            (256, 16256, 8),  # 8 bins - bins 508-515
            (512, 16128, 16),  # 16 bins - bins 504-519
        ]

        for original_length, left_pad, expected_bins in test_cases:
            metadata = {"original_length": original_length, "left_pad": left_pad}

            output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

            assert output.shape == (1, expected_bins, 7611), (
                f"Failed for length {original_length}: got {output.shape}, expected (1, {expected_bins}, 7611)"
            )
            assert info["bin_mapping"]["design_bins_count"] == expected_bins


class TestBinMapping:
    """Test bin mapping information."""

    def test_bin_mapping_returned(self, mock_borzoi_from_hparams):
        """Test that bin mapping info is returned."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        metadata = {"original_length": 256, "left_pad": 16256}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        bin_mapping = info["bin_mapping"]
        assert "design_bin_start" in bin_mapping
        assert "design_bin_end" in bin_mapping
        assert "design_bins_count" in bin_mapping
        assert "bin_size" in bin_mapping
        assert "total_bins" in bin_mapping

    def test_bin_mapping_calculations(self, mock_borzoi_from_hparams):
        """Test bin mapping calculations are correct."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        # 2048bp centered = 64 bins at 32bp/bin
        # Center within output range (32768bp): left_pad = (32768 - 2048) / 2 = 15360
        left_pad = (32768 - 2048) // 2
        left_pad = (left_pad // 32) * 32  # Align to bins

        metadata = {"original_length": 2048, "left_pad": left_pad}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        bin_mapping = info["bin_mapping"]
        assert bin_mapping["design_bins_count"] == 64
        assert bin_mapping["bin_size"] == 32
        assert bin_mapping["total_bins"] == 1024

        # Check that bins are reasonably positioned (not at edges)
        bin_start = bin_mapping["design_bin_start"]
        bin_end = bin_mapping["design_bin_end"]
        # Should be within the output range
        assert 0 <= bin_start < bin_end <= 1024
        # Should occupy a reasonable portion near center
        assert bin_start > 100  # Not too close to start
        assert bin_end < 924  # Not too close to end


class TestMetadata:
    """Test metadata handling."""

    def test_metadata_preserved(self, mock_borzoi_from_hparams):
        """Test that original metadata is preserved in output."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        metadata = {
            "original_length": 256,
            "left_pad": 16256,
            "right_pad": 16256,
            "region": "chr1:1000-1256",
            "strand": "+",
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Original metadata should be preserved
        assert info["metadata"] == metadata
        assert info["metadata"]["region"] == "chr1:1000-1256"
        assert info["metadata"]["strand"] == "+"

    def test_metadata_with_custom_fields(self, mock_borzoi_from_hparams):
        """Test that custom metadata fields are preserved."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(1, 524288, 4)
        metadata = {
            "original_length": 256,
            "left_pad": 16256,
            "custom_field": "custom_value",
            "another_field": 42,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        assert info["metadata"]["custom_field"] == "custom_value"
        assert info["metadata"]["another_field"] == 42


class TestForwardOnehot:
    """Test forward_onehot method for differentiable generation."""

    def test_forward_onehot_single_species(self, mock_borzoi_from_hparams):
        """Test forward_onehot for single-species model."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        seq = torch.randn(2, 524288, 4, requires_grad=True)
        output = wrapper.forward_onehot(seq)

        assert output.shape == (2, 1024, 7611)
        assert output.requires_grad  # Should preserve gradient

    def test_forward_onehot_multi_species(self, mock_borzoi_multi_species):
        """Test forward_onehot for multi-species model."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(2, 524288, 4, requires_grad=True)
        output = wrapper.forward_onehot(seq, species="human")

        assert output.shape == (2, 1024, 7611)
        assert output.requires_grad

    def test_forward_onehot_multi_species_no_species_arg(self, mock_borzoi_multi_species):
        """Test that forward_onehot raises error when species not specified for multi-species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(2, 524288, 4)

        with pytest.raises(ValueError, match="Multi-species model requires 'species' argument"):
            wrapper.forward_onehot(seq)

    def test_forward_onehot_invalid_species(self, mock_borzoi_multi_species):
        """Test error when specifying invalid species."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        seq = torch.randn(2, 524288, 4)

        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.forward_onehot(seq, species="dog")


class TestTargetNames:
    """Test target_names property."""

    def test_target_names_single_species(self, mock_borzoi_from_hparams):
        """Test target_names for single-species model."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        target_names = ["track1", "track2", "track3"]
        wrapper.target_names = target_names

        assert wrapper.target_names == target_names
        assert isinstance(wrapper.target_names, list)

    def test_target_names_multi_species(self, mock_borzoi_multi_species):
        """Test target_names for multi-species model."""
        wrapper = BorzoiWrapper(
            output_heads={"human": 7611, "mouse": 7611},
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        target_names = {
            "human": ["h_track1", "h_track2"],
            "mouse": ["m_track1", "m_track2"],
        }
        wrapper.target_names = target_names

        assert wrapper.target_names == target_names
        assert isinstance(wrapper.target_names, dict)
        assert "human" in wrapper.target_names
        assert "mouse" in wrapper.target_names


class TestInheritance:
    """Test that BorzoiWrapper properly inherits from BaseModel."""

    def test_inherits_from_base_model(self, mock_borzoi_from_hparams):
        """Test that BorzoiWrapper inherits from BaseModel."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        assert isinstance(wrapper, BaseModel)

    def test_required_properties_exist(self, mock_borzoi_from_hparams):
        """Test that all required BaseModel properties are implemented."""
        wrapper = BorzoiWrapper(output_heads={"human": 7611}, input_length=524288, bin_size=32, output_bins=1024)

        # All these properties should exist and be accessible
        assert hasattr(wrapper, "input_length")
        assert hasattr(wrapper, "bin_size")
        assert hasattr(wrapper, "output_bins")
        assert hasattr(wrapper, "target_names")
        assert hasattr(wrapper, "receptive_field")

        # Test they return valid values
        assert wrapper.input_length == 524288
        assert wrapper.bin_size == 32
        assert wrapper.output_bins == 1024
        assert wrapper.receptive_field == 524288


class TestCreateBorzoi:
    """Test the create_borzoi factory function."""

    def test_create_borzoi_single_species(self, mock_borzoi_from_hparams):
        """Test creating single-species Borzoi model."""
        from enhancerdesigner.models.borzoi import create_borzoi

        target_names = ["track1", "track2", "track3"]
        wrapper = create_borzoi(
            target_names=target_names,
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        assert isinstance(wrapper, BorzoiWrapper)
        assert wrapper.target_names == target_names
        assert wrapper.output_heads == {"head": 3}

    def test_create_borzoi_multi_species(self, mock_borzoi_multi_species):
        """Test creating multi-species Borzoi model."""
        from enhancerdesigner.models.borzoi import create_borzoi

        target_names = {
            "human": ["h1", "h2", "h3"],
            "mouse": ["m1", "m2", "m3", "m4"],
        }
        wrapper = create_borzoi(
            target_names=target_names,
            species_list=["human", "mouse"],
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        assert isinstance(wrapper, BorzoiWrapper)
        assert wrapper.target_names == target_names
        assert wrapper.output_heads == {"human": 3, "mouse": 4}

    def test_create_borzoi_infers_species_list(self, mock_borzoi_multi_species):
        """Test that create_borzoi infers species_list from target_names dict."""
        from enhancerdesigner.models.borzoi import create_borzoi

        target_names = {
            "human": ["h1", "h2"],
            "mouse": ["m1", "m2"],
        }
        wrapper = create_borzoi(
            target_names=target_names,
            input_length=524288,
            bin_size=32,
            output_bins=1024,
        )

        assert wrapper.output_heads == {"human": 2, "mouse": 2}


class TestModelDimParameter:
    """Test the model_dim parameter that controls transformer feature dimension."""

    def test_model_dim_defaults_to_1536(self, mock_borzoi_from_hparams):
        """Test that model_dim defaults to 1536 when not specified."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 100},
            dim=16384,  # This is output_bins (sequence length)
            input_length=524288,
            bin_size=32,
            output_bins=16384,
        )

        # Check that Borzoi.from_hparams was called with dim=1536 (feature dimension)
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 1536, "Should default to 1536 feature dimension"

    def test_model_dim_explicit_value(self, mock_borzoi_from_hparams):
        """Test that model_dim can be set explicitly."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 100},
            dim=16384,  # Output bins
            model_dim=2048,  # Explicit feature dimension
            input_length=524288,
            bin_size=32,
            output_bins=16384,
        )

        # Check that Borzoi.from_hparams was called with the explicit model_dim
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 2048, "Should use explicit model_dim value"

    def test_dim_parameter_not_passed_to_borzoi(self, mock_borzoi_from_hparams):
        """Test that the config's dim (output_bins) is not passed as feature dim."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 100},
            dim=16384,  # Large value that would cause OOM if used as feature dim
            input_length=524288,
            bin_size=32,
            output_bins=16384,
        )

        # Verify dim=16384 was NOT passed to borzoi-pytorch
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] != 16384, "Config dim should not be passed to borzoi-pytorch"
        assert call_kwargs["dim"] == 1536, "Should use default model_dim instead"

    def test_backward_compatibility_small_dim(self, mock_borzoi_from_hparams):
        """Test backward compatibility when dim matches expected feature dimension."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 100},
            dim=1536,  # Old configs might have this
            input_length=196608,
            bin_size=128,
            output_bins=1536,
        )

        # Should still default to 1536 for feature dimension
        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["dim"] == 1536

    def test_bins_to_return_uses_output_bins(self, mock_borzoi_from_hparams):
        """Test that bins_to_return is set from output_bins, not dim."""
        _wrapper = BorzoiWrapper(
            output_heads={"head": 100},
            dim=16384,
            input_length=524288,
            bin_size=32,
            output_bins=16384,
        )

        call_kwargs = mock_borzoi_from_hparams.call_args[1]
        assert call_kwargs["bins_to_return"] == 16384, "bins_to_return should match output_bins"
