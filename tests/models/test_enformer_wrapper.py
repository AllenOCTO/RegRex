"""
Tests for EnformerWrapper model properties and predict_on_sequence functionality.

Test coverage includes:
- Model properties (input_length, bin_size, output_bins, etc.)
- Input validation
- predict_on_sequence method (single and multi-species)
- Signal extraction with metadata
- Error handling
"""

import pickle
from unittest.mock import Mock, patch

import pytest
import torch

from regrex.models.base import BaseModel
from regrex.models.enformer import EnformerWrapper, _trunk_checkpointed_non_reentrant
from regrex.utils.sequence_encoding import NUM_BASES


def _mock_upstream_enformer() -> Mock:
    """A Mock upstream Enformer with the trunk layout the wrapper replaces the crop in."""
    from enformer_pytorch.modeling_enformer import TargetLengthCrop

    mock_model = Mock()
    mock_model.use_checkpointing = False
    mock_model._trunk = torch.nn.Sequential(torch.nn.Identity(), TargetLengthCrop(896), torch.nn.Identity())
    return mock_model


@pytest.fixture
def mock_enformer_from_hparams():
    """Mock Enformer.from_hparams to avoid loading actual model."""
    with patch("regrex.models.enformer.Enformer.from_hparams") as mock:
        # Create a mock model that returns predictable outputs
        mock_model = _mock_upstream_enformer()

        # Make the mock callable and return a dict
        mock_model.side_effect = lambda seq: {"human": torch.randn(seq.shape[0], 896, 5313)}

        mock.return_value = mock_model
        yield mock


@pytest.fixture
def mock_enformer_multi_species():
    """Mock Enformer for multi-species models."""
    with patch("regrex.models.enformer.Enformer.from_hparams") as mock:
        mock_model = _mock_upstream_enformer()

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
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.input_length == 196608

    def test_bin_size_property(self, mock_enformer_from_hparams):
        """Test bin_size property."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.bin_size == 128

    def test_output_bins_property(self, mock_enformer_from_hparams):
        """Test output_bins property."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.output_bins == 896

    def test_output_length_bp_property(self, mock_enformer_from_hparams):
        """Test output_length_bp computed property."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        # output_bins * bin_size
        assert wrapper.output_length_bp == 896 * 128
        assert wrapper.output_length_bp == 114688

    def test_receptive_field_property(self, mock_enformer_from_hparams):
        """Test receptive_field property."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        # Should equal input_length for Enformer
        assert wrapper.receptive_field == 196608

    def test_default_bin_size(self, mock_enformer_from_hparams):
        """Test default bin_size when not specified."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, output_bins=896)
        assert wrapper.bin_size == 128  # Default

    def test_default_output_bins(self, mock_enformer_from_hparams):
        """Test default output_bins when not specified."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128)
        assert wrapper.output_bins == 896  # Default

    def test_custom_parameters(self, mock_enformer_from_hparams):
        """Test custom bin_size and output_bins."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=131072, bin_size=64, output_bins=2048)
        assert wrapper.input_length == 131072
        assert wrapper.bin_size == 64
        assert wrapper.output_bins == 2048
        assert wrapper.output_length_bp == 2048 * 64

    def test_checkpointing_uses_non_reentrant_variant(self) -> None:
        model = Mock()
        model.stem.side_effect = lambda x: x
        model.conv_tower.side_effect = lambda x: x
        model.transformer = [Mock()]
        model.crop_final.side_effect = lambda x: x
        model.final_pointwise.side_effect = lambda x: x
        x = torch.randn(2, 8, 4)

        with patch("regrex.models.enformer.checkpoint_sequential", return_value=x) as checkpoint:
            _trunk_checkpointed_non_reentrant(model, x)

        assert checkpoint.call_args.kwargs["use_reentrant"] is False


class TestForwardPass:
    """Test forward pass and input validation."""

    def test_basic_forward_pass(self, mock_enformer_from_hparams):
        """Test basic forward pass with correct input size."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(2, 196608, NUM_BASES)  # [B, L, NUM_BASES]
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
            heads={"human": {"human": 5313}, "mouse": {"mouse": 5313}},
        )

        seq = torch.randn(2, 196608, NUM_BASES)
        output = wrapper.forward(seq)

        # Should return dict for multi-species
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output
        assert output["human"].shape == (2, 896, 5313)
        assert output["mouse"].shape == (2, 896, 5313)

    def test_input_length_validation(self, mock_enformer_from_hparams):
        """Test input length validation."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        # Wrong input length
        seq = torch.randn(2, 100000, NUM_BASES)

        with pytest.raises(ValueError, match="Input sequence length .* does not match"):
            wrapper.forward(seq)

    def test_forward_with_correct_input(self, mock_enformer_from_hparams):
        """Test that correct input length passes validation."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        output = wrapper.forward(seq)

        assert output.shape == (1, 896, 5313)


class TestPredictOnSequence:
    """Test predict_on_sequence method."""

    def test_predict_without_extraction(self, mock_enformer_from_hparams):
        """Test predict_on_sequence without signal extraction."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 0, "right_pad": 196352}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=False)

        # Full-output mode does not slice, even when the design lies outside output coverage.
        assert output.shape == (1, 896, 5313)
        assert info["bin_mapping"]["design_bin_start"] == -320
        assert info["extracted_design"] is False
        assert "bin_mapping" in info
        assert "metadata" in info

    def test_predict_with_extraction(self, mock_enformer_from_hparams):
        """Test predict_on_sequence with signal extraction."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        # 256bp region = 2 bins at 128bp/bin
        metadata = {
            "original_length": 256,
            "left_pad": 98176,  # Centered and aligned
            "right_pad": 98176,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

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
            heads={"human": {"human": 5313}, "mouse": {"mouse": 5313}},
        )

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 98176}

        output, info = wrapper.predict_on_sequence(seq, metadata, species=None, extract_design=True)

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
            heads={"human": {"human": 5313}, "mouse": {"mouse": 5313}},
        )

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 98176}

        output, info = wrapper.predict_on_sequence(seq, metadata, species="human", extract_design=True)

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
            heads={"human": {"human": 5313}, "mouse": {"mouse": 5313}},
        )

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 98176}

        with pytest.raises(ValueError, match="Species .* not in model outputs"):
            wrapper.predict_on_sequence(seq, metadata, species="dog", extract_design=True)

    def test_predict_batch(self, mock_enformer_from_hparams):
        """Test prediction on batch of sequences."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        batch_size = 5
        seq = torch.randn(batch_size, 196608, NUM_BASES)
        metadata = {"original_length": 512, "left_pad": 98048}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # 512bp = 4 bins
        assert output.shape == (batch_size, 4, 5313)

    def test_predict_different_sequence_lengths(self, mock_enformer_from_hparams):
        """Test prediction with different sequence lengths."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)

        # Test with different original_length values
        test_cases = [
            (128, 1),  # 1 bin
            (256, 2),  # 2 bins
            (512, 4),  # 4 bins
            (1024, 8),  # 8 bins
            (2048, 16),  # 16 bins
        ]

        for original_length, expected_bins in test_cases:
            # Align padding to bin boundaries to get exact bin counts
            left_pad = (196608 - original_length) // 2
            left_pad = (left_pad // 128) * 128  # Align to bin size

            metadata = {"original_length": original_length, "left_pad": left_pad}

            output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

            assert output.shape == (1, expected_bins, 5313)
            assert info["bin_mapping"]["design_bins_count"] == expected_bins


class TestBinMapping:
    """Test bin mapping information."""

    def test_bin_mapping_returned(self, mock_enformer_from_hparams):
        """Test that bin mapping info is returned."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 98176}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        bin_mapping = info["bin_mapping"]
        assert "design_bin_start" in bin_mapping
        assert "design_bin_end" in bin_mapping
        assert "design_bins_count" in bin_mapping
        assert "bin_size" in bin_mapping
        assert "total_bins" in bin_mapping

    def test_bin_mapping_calculations(self, mock_enformer_from_hparams):
        """Test bin mapping calculations are correct."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        # 2048bp centered = 16 bins
        left_pad = (196608 - 2048) // 2
        left_pad = (left_pad // 128) * 128  # Align to bins

        metadata = {"original_length": 2048, "left_pad": left_pad}

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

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
        assert bin_end < 796  # Not too close to end


class TestMetadata:
    """Test metadata handling."""

    def test_metadata_preserved(self, mock_enformer_from_hparams):
        """Test that original metadata is preserved in output."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {
            "original_length": 256,
            "left_pad": 98176,
            "right_pad": 98176,
            "original_chrom": "chr9",
            "original_start": 72898724,
            "original_end": 72898980,
        }

        output, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Original metadata should be in info
        assert info["metadata"] == metadata
        assert info["metadata"]["original_chrom"] == "chr9"

    def test_minimal_metadata_outside_output_coverage(self, mock_enformer_from_hparams):
        """Test that minimal metadata cannot select cropped-away input bins."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256}  # Minimal metadata

        with pytest.raises(ValueError, match="outside the available range"):
            wrapper.predict_on_sequence(seq, metadata, extract_design=True)


class TestIntegrationScenarios:
    """Test realistic integration scenarios."""

    def test_typical_inference_workflow(self, mock_enformer_from_hparams):
        """Test typical inference workflow."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        # Simulate getting a padded sequence
        adjusted_length = 256  # Rounded to bin multiple
        left_pad = 98176

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {
            "original_length": adjusted_length,
            "left_pad": left_pad,
            "right_pad": 196608 - adjusted_length - left_pad,
        }

        # Run inference
        predictions, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # Should extract 2 bins (256bp / 128)
        assert predictions.shape == (1, 2, 5313)
        assert info["extracted_design"] is True
        assert info["bin_mapping"]["design_bins_count"] == 2

    def test_multiple_regions_batch(self, mock_enformer_from_hparams):
        """Test inference on multiple regions in a batch."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        batch_size = 10
        seq = torch.randn(batch_size, 196608, NUM_BASES)

        # All sequences have same padding (common case)
        metadata = {"original_length": 512, "left_pad": 98048}

        predictions, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        # 512bp = 4 bins
        assert predictions.shape == (batch_size, 4, 5313)

    def test_full_output_without_extraction(self, mock_enformer_from_hparams):
        """Test getting full output for visualization/analysis."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 98176}

        # Get full output
        predictions, info = wrapper.predict_on_sequence(seq, metadata, extract_design=False)

        # Should return all 896 bins
        assert predictions.shape == (1, 896, 5313)
        assert info["extracted_design"] is False


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_bin_sequence(self, mock_enformer_from_hparams):
        """Test extraction of single bin."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        # Align padding to bin boundaries for exact single-bin extraction
        left_pad = (196608 - 128) // 2
        left_pad = (left_pad // 128) * 128  # Align to bin size
        metadata = {"original_length": 128, "left_pad": left_pad}

        predictions, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        assert predictions.shape == (1, 1, 5313)

    def test_large_sequence_many_bins(self, mock_enformer_from_hparams):
        """Test extraction of many bins."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        # Large sequence: 10240bp = 80 bins
        metadata = {"original_length": 10240, "left_pad": 93184}

        predictions, info = wrapper.predict_on_sequence(seq, metadata, extract_design=True)

        assert predictions.shape == (1, 80, 5313)

    def test_zero_left_pad_outside_output_coverage(self, mock_enformer_from_hparams):
        """Test that cropped-away leading input bins cannot be extracted."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)

        seq = torch.randn(1, 196608, NUM_BASES)
        metadata = {"original_length": 256, "left_pad": 0}

        with pytest.raises(ValueError, match="outside the available range"):
            wrapper.predict_on_sequence(seq, metadata, extract_design=True)


class TestBaseModelInterface:
    """Test that EnformerWrapper implements the BaseModel interface."""

    def test_is_base_model(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert isinstance(wrapper, BaseModel)

    def test_input_length_via_base(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.input_length == 196608

    def test_bin_size_via_base(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.bin_size == 128

    def test_output_bins_via_base(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.output_bins == 896

    def test_output_length_bp_from_base(self, mock_enformer_from_hparams):
        """output_length_bp is inherited from BaseModel."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        assert wrapper.output_length_bp == 896 * 128

    def test_target_names_settable(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        wrapper.target_names = ["track_a", "track_b"]
        assert wrapper.target_names == ["track_a", "track_b"]

    def test_target_names_dict(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(
            output_heads={"human": 2, "mouse": 3}, input_length=196608, bin_size=128, output_bins=896
        )
        wrapper.target_names = {"human": ["h1", "h2"], "mouse": ["m1", "m2", "m3"]}
        assert wrapper.num_tracks == {"human": 2, "mouse": 3}

    def test_num_tracks_single_species(self, mock_enformer_from_hparams):
        wrapper = EnformerWrapper(output_heads={"human": 3}, input_length=196608, bin_size=128, output_bins=896)
        wrapper.target_names = ["a", "b", "c"]
        assert wrapper.num_tracks == 3


class TestPredictOnDesign:
    """Test predict_on_design for EnformerWrapper."""

    def test_output_shape_with_reduce(self, mock_enformer_from_hparams):
        """Short design sequence -> reduced output (B, n_tracks)."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        # 2048 bp design, channels-first one-hot
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )  # (1, NUM_BASES, 2048)

        y = wrapper.predict_on_design(x, reduce="mean")
        # 2048 / 128 = 16 design bins, reduced -> (1, 5313)
        assert y.shape == (1, 5313)

    def test_output_shape_no_reduce(self, mock_enformer_from_hparams):
        """Short design sequence -> full bins (B, design_bins, n_tracks)."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = wrapper.predict_on_design(x, reduce=None)
        assert y.shape == (1, 16, 5313)  # 2048/128 = 16 bins

    def test_target_tracks_subset(self, mock_enformer_from_hparams):
        """Selecting specific tracks reduces the last dimension."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = wrapper.predict_on_design(x, target_tracks=[0, 100, 500], reduce="mean")
        assert y.shape == (1, 3)

    def test_multi_species_selects_species(self, mock_enformer_multi_species):
        """Multi-species model uses species parameter."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896,
        )
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = wrapper.predict_on_design(x, species="human", reduce="mean")
        assert y.shape == (1, 5313)

    def test_multi_species_no_species_raises(self, mock_enformer_multi_species):
        """Multi-species model without species kwarg raises ValueError."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896,
        )
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="requires 'species'"):
            wrapper.predict_on_design(x, reduce="mean")

    def test_multi_species_invalid_species_raises(self, mock_enformer_multi_species):
        """Multi-species model with invalid species raises ValueError."""
        wrapper = EnformerWrapper(
            output_heads={"human": 5313, "mouse": 5313},
            input_length=196608,
            bin_size=128,
            output_bins=896,
        )
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="not in model outputs"):
            wrapper.predict_on_design(x, species="dog", reduce="mean")

    def test_reduce_modes(self, mock_enformer_from_hparams):
        """All reduce modes produce correct shapes."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        for mode in ["mean", "sum", "max"]:
            y = wrapper.predict_on_design(x, reduce=mode)
            assert y.shape == (1, 5313), f"Failed for reduce={mode}"

    def test_invalid_reduce_raises(self, mock_enformer_from_hparams):
        """Invalid reduce mode raises ValueError."""
        wrapper = EnformerWrapper(output_heads={"human": 10}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="Unknown reduce mode"):
            wrapper.predict_on_design(x, reduce="median")

    def test_design_too_large_raises(self, mock_enformer_from_hparams):
        """Design sequence exceeding input_length raises ValueError."""
        wrapper = EnformerWrapper(output_heads={"human": 10}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 200_000)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        with pytest.raises(ValueError, match="exceeds target length"):
            wrapper.predict_on_design(x)

    def test_batch_dimension(self, mock_enformer_from_hparams):
        """Works with batch_size > 1."""
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        x = (
            torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (4, 2048)), num_classes=NUM_BASES)
            .float()
            .permute(0, 2, 1)
        )

        y = wrapper.predict_on_design(x, reduce="mean")
        assert y.shape == (4, 5313)


class TestLoadPretrainedTargetNames:
    """Tests for load_pretrained_target_names TSV parsing."""

    def test_enformer_format(self, tmp_path):
        """Standard format with named index column (Enformer targets)."""
        from regrex.models.enformer import load_pretrained_target_names

        tsv = tmp_path / "targets.txt"
        tsv.write_text(
            "index\tgenome\tidentifier\tfile\tclip\tscale\tsum_stat\tdescription\n"
            "0\t0\tENCSR000A\t/path/a.w5\t32\t2\tmean\tDNASE:cerebellum\n"
            "1\t0\tENCSR000B\t/path/b.w5\t32\t2\tmean\tDNASE:cortex\n"
        )
        result = load_pretrained_target_names(tsv)
        assert result == ["DNASE_cerebellum__ENCSR000A", "DNASE_cortex__ENCSR000B"]

    def test_borzoi_format_with_unnamed_index(self, tmp_path):
        """Borzoi format: leading tab → unnamed index column.

        Regression test: strip() used to remove the leading tab, shifting
        column indices by 1, so 'description' resolved to 'strand_pair'.
        """
        from regrex.models.enformer import load_pretrained_target_names

        tsv = tmp_path / "targets.txt"
        tsv.write_text(
            "\tidentifier\tfile\tclip\tclip_soft\tscale\tsum_stat\tstrand_pair\tdescription\n"
            "0\tCNhs10608+\t/path/a.w5\t768\t384\t1.0\tsum\t1\tCAGE:sample one\n"
            "1\tCNhs10608-\t/path/b.w5\t768\t384\t1.0\tsum\t0\tCAGE:sample two\n"
        )
        result = load_pretrained_target_names(tsv)
        assert result == ["CAGE_sample_one__CNhs10608+", "CAGE_sample_two__CNhs10608-"]

    def test_missing_description_column_raises(self, tmp_path):
        from regrex.models.enformer import load_pretrained_target_names

        tsv = tmp_path / "bad.txt"
        tsv.write_text("identifier\tfile\n0\t/path\n")
        with pytest.raises(ValueError, match="description"):
            load_pretrained_target_names(tsv)

    def test_missing_identifier_column_raises(self, tmp_path):
        from regrex.models.enformer import load_pretrained_target_names

        tsv = tmp_path / "bad.txt"
        tsv.write_text("description\tfile\nDNASE:brain\t/path\n")
        with pytest.raises(ValueError, match="identifier"):
            load_pretrained_target_names(tsv)


class TestGradientCheckpointing:
    """Test disable_gradient_checkpointing()."""

    def test_disables_use_checkpointing(self, mock_enformer_from_hparams) -> None:
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        wrapper.model.use_checkpointing = True
        wrapper.model._trunk._transformer = []  # no transformer blocks in the mock
        wrapper.disable_gradient_checkpointing()
        assert wrapper.model.use_checkpointing is False

    def test_setting_round_trips_and_is_reported(self, mock_enformer_from_hparams) -> None:
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        wrapper.model.use_checkpointing = True
        wrapper.model._trunk._transformer = []
        assert wrapper.gradient_checkpointing is True
        wrapper.set_gradient_checkpointing(False)
        assert wrapper.gradient_checkpointing is False and wrapper.model.use_checkpointing is False
        wrapper.set_gradient_checkpointing(True)
        assert wrapper.gradient_checkpointing is True and wrapper.model.use_checkpointing is True

    @pytest.mark.parametrize(("enabled", "reported"), [(True, "enabled"), (False, "disabled")])
    def test_log_reports_the_state_that_was_set(self, mock_enformer_from_hparams, caplog, enabled, reported) -> None:
        wrapper = EnformerWrapper(output_heads={"human": 5313}, input_length=196608, bin_size=128, output_bins=896)
        wrapper.model.use_checkpointing = not enabled
        wrapper.model._trunk._transformer = []
        with caplog.at_level("INFO", logger="regrex.models.enformer"):
            wrapper.set_gradient_checkpointing(enabled)
        messages = [record.getMessage().lower() for record in caplog.records]
        assert messages, "the change must be logged"
        other = "disabled" if enabled else "enabled"
        assert all(reported in message and other not in message for message in messages), messages


class TestFreezingStructure:
    """Validate that freezing_structure paths match actual submodule names."""

    @pytest.mark.slow
    @pytest.mark.heavy("downloads the pretrained Enformer weights from the Hugging Face Hub")
    def test_freezing_structure_names_are_valid(self):
        wrapper = EnformerWrapper.from_pretrained()
        named = dict(wrapper.named_modules())
        for group, patterns in wrapper.freezing_structure.items():
            for pattern in patterns:
                assert any(name == pattern or name.startswith(pattern + ".") for name in named), (
                    f"freezing_structure group '{group}' pattern '{pattern}' matches no submodule"
                )


# A real (tiny) upstream Enformer, so the crop is exercised rather than mocked.
TINY_ENFORMER = {"dim": 48, "dim_divisible_by": 8, "depth": 1, "heads": 2, "attn_dim_key": 8}


class TestOutputBinsSetTheCrop:
    """``output_bins`` is the upstream ``target_length`` crop: the forward output has that many bins."""

    # 2048 bp / 128 bp = 16 bins before the crop; odd counts and 1 differ in parity from 16.
    @pytest.mark.parametrize("output_bins", [16, 15, 8, 7, 4, 1])
    @pytest.mark.slow
    def test_forward_output_has_the_declared_bins(self, output_bins: int) -> None:
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        model = create_enformer(
            target_names=["a", "b"], input_length=2048, output_bins=output_bins, **TINY_ENFORMER
        ).eval()
        x = torch.randint(0, NUM_BASES, (2, 2048))
        onehot = torch.nn.functional.one_hot(x, NUM_BASES).float()
        with torch.no_grad():
            out = model(x)
            assert out.shape == (2, model.output_bins, 2) == (2, output_bins, 2)
            assert model.forward_onehot(onehot).shape == (2, output_bins, 2)

    def test_forward_onehot_keeps_gradients_through_the_crop(self) -> None:
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        model = create_enformer(target_names=["a"], input_length=2048, output_bins=1, **TINY_ENFORMER).eval()
        onehot = torch.nn.functional.one_hot(torch.randint(0, NUM_BASES, (1, 2048)), NUM_BASES).float()
        onehot.requires_grad_(True)
        model.forward_onehot(onehot).sum().backward()
        assert onehot.grad is not None and torch.isfinite(onehot.grad).all()

    def test_crop_keeps_the_central_bins(self) -> None:
        """The cropped output equals the central slice of the uncropped one; an odd difference drops the last bin."""
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        full = create_enformer(target_names=["a", "b"], input_length=2048, output_bins=16, **TINY_ENFORMER).eval()
        x = torch.randint(0, NUM_BASES, (2, 2048))
        with torch.no_grad():
            reference = full(x)
            for output_bins, start in [(8, 4), (7, 4), (1, 7)]:
                torch.manual_seed(0)
                model = create_enformer(
                    target_names=["a", "b"], input_length=2048, output_bins=output_bins, **TINY_ENFORMER
                ).eval()
                torch.testing.assert_close(model(x), reference[:, start : start + output_bins])

    def test_more_bins_than_the_trunk_produces_fails_with_geometry(self) -> None:
        from regrex.models.enformer import create_enformer

        with pytest.raises(ValueError, match="output_bins=17 exceeds input_length // bin_size = 16"):
            create_enformer(target_names=["a"], input_length=2048, output_bins=17, **TINY_ENFORMER)

    def test_zero_output_bins_fails_before_building(self) -> None:
        from regrex.models.enformer import ExactOutputCrop

        with pytest.raises(ValueError, match="target_length must be at least 1"):
            ExactOutputCrop(0)

    @pytest.mark.slow
    def test_matching_target_length_is_accepted(self) -> None:
        from regrex.models.enformer import create_enformer

        model = create_enformer(target_names=["a"], input_length=2048, output_bins=8, target_length=8, **TINY_ENFORMER)
        with torch.no_grad():
            assert model(torch.randint(0, NUM_BASES, (1, 2048))).shape == (1, 8, 1)

    def test_contradicting_target_length_fails_before_building(self) -> None:
        from regrex.models.enformer import create_enformer

        with patch("regrex.models.enformer.Enformer.from_hparams") as build:
            with pytest.raises(ValueError, match="target_length=896 contradicts output_bins=8"):
                create_enformer(target_names=["a"], input_length=2048, output_bins=8, target_length=896)
        build.assert_not_called()

    @pytest.mark.parametrize("output_bins", [8, 7, 1])
    def test_from_pretrained_crops_to_output_bins(self, tmp_path, output_bins: int) -> None:
        from enformer_pytorch import Enformer

        torch.manual_seed(0)
        upstream = Enformer.from_hparams(output_heads={"human": 3}, **TINY_ENFORMER)  # default 896-bin crop
        with patch("enformer_pytorch.modeling_enformer.from_pretrained", return_value=upstream):
            model = EnformerWrapper.from_pretrained(targets_dir=tmp_path, input_length=2048, output_bins=output_bins)
        with torch.no_grad():
            out = model(torch.randint(0, NUM_BASES, (1, 2048)))
        assert out.shape == (1, output_bins, 3) and model.output_bins == output_bins


class TestOutputCropState:
    """The shared crop keeps the wrapper's geometry and the adapter's runtime target length consistent."""

    @pytest.mark.parametrize("use_checkpointing", [False, True])
    def test_serialized_wrapper_preserves_heads_outputs_and_gradients(self, use_checkpointing: bool) -> None:
        from regrex.models.enformer import create_enformer
        from regrex.utils.sequence_encoding import indices_to_onehot

        torch.manual_seed(0)
        model = create_enformer(
            target_names={"human": ["h0", "h1"], "mouse": ["m0"]},
            input_length=2048,
            output_bins=7,
            use_checkpointing=use_checkpointing,
            **(TINY_ENFORMER | {"depth": 2}),
        ).eval()
        restored = pickle.loads(pickle.dumps(model))
        assert restored.target_names == model.target_names
        inputs = torch.randint(0, NUM_BASES, (1, model.input_length))
        with torch.no_grad():
            expected = model(inputs)
        onehot = indices_to_onehot(inputs).requires_grad_()
        actual = {species: restored.forward_onehot(onehot, species=species) for species in model.target_names}
        for species, prediction in actual.items():
            assert prediction.shape == (1, model.output_bins, len(model.target_names[species]))
            torch.testing.assert_close(prediction, expected[species])
        sum(prediction.sum() for prediction in actual.values()).backward()
        assert onehot.grad is not None and torch.isfinite(onehot.grad).all()

    def test_trunk_and_checkpoint_paths_share_one_crop_instance(self) -> None:
        from regrex.models.enformer import create_enformer
        from regrex.models.output_crop import ExactOutputCrop

        model = create_enformer(target_names=["a"], input_length=2048, output_bins=7, **TINY_ENFORMER)
        crop = model.model.crop_final
        assert isinstance(crop, ExactOutputCrop)
        assert model.model._trunk[-2] is crop
        assert crop.target_length == 7

    @pytest.mark.slow
    def test_checkpointed_forward_onehot_keeps_exact_crop_and_gradients(self) -> None:
        from regrex.models.enformer import create_enformer
        from regrex.utils.sequence_encoding import indices_to_onehot

        torch.manual_seed(0)
        model = create_enformer(
            target_names=["a"], input_length=2048, output_bins=7, use_checkpointing=True, **TINY_ENFORMER
        ).eval()
        onehot = indices_to_onehot(torch.randint(0, NUM_BASES, (1, 2048))).requires_grad_()
        out = model.forward_onehot(onehot)
        assert out.shape == (1, 7, 1)
        out.sum().backward()
        assert onehot.grad is not None and torch.isfinite(onehot.grad).all()

    def test_finetuning_adapter_sets_a_shorter_exact_target_length(self) -> None:
        """An eight-bin model trained through the adapter with four-bin targets gets four bins exactly."""
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        model = create_enformer(target_names=["a"], input_length=2048, output_bins=8, **TINY_ENFORMER).eval()
        adapter = model.get_finetuning_wrapper(num_tracks=1).eval()
        x = torch.randint(0, NUM_BASES, (1, 2048))
        with torch.no_grad():
            preds = adapter(x, target=None)
            assert preds.shape == (1, 8, 1)
            loss = adapter(x, target=torch.ones(1, 4, 1))
            assert torch.isfinite(loss)
            assert model.model.crop_final.target_length == 4
            # The adapter's prediction for one-bin targets really is one bin (no silent broadcast).
            adapter.auto_set_target_length = True
            model.model.set_target_length(1)
            assert adapter(x).shape == (1, 1, 1)

    def test_wrapper_forward_reasserts_output_bins_after_adapter_use(self) -> None:
        from regrex.models.enformer import create_enformer

        torch.manual_seed(0)
        model = create_enformer(target_names=["a"], input_length=2048, output_bins=8, **TINY_ENFORMER).eval()
        adapter = model.get_finetuning_wrapper(num_tracks=1).eval()
        x = torch.randint(0, NUM_BASES, (1, 2048))
        with torch.no_grad():
            adapter(x, target=torch.ones(1, 4, 1))
            assert model.model.crop_final.target_length == 4
            assert model(x).shape == (1, 8, 1)
            assert model.model.crop_final.target_length == model.output_bins == 8


class TestInputLengthContract:
    """A profile model's input must cover whole bins; a partial trailing bin has no shared grid."""

    @pytest.mark.parametrize("input_length", [2047, 2049])
    def test_input_not_covering_whole_bins_fails_before_building(self, input_length: int) -> None:
        from regrex.models.enformer import create_enformer

        with pytest.raises(ValueError, match="not a multiple of bin_size=128"):
            create_enformer(target_names=["a"], input_length=input_length, output_bins=7, **TINY_ENFORMER)

    def test_whole_bin_input_builds_and_matches_the_shared_grid(self) -> None:
        """2048 bp gives 16 trunk bins; the model's 7 kept bins start where the shared helper says (bp 512)."""
        from regrex.models.enformer import create_enformer
        from regrex.utils.crop_geometry import center_crop_bins_to_bp

        torch.manual_seed(0)
        full = create_enformer(target_names=["a"], input_length=2048, output_bins=16, **TINY_ENFORMER).eval()
        torch.manual_seed(0)
        cropped = create_enformer(target_names=["a"], input_length=2048, output_bins=7, **TINY_ENFORMER).eval()
        x = torch.randint(0, NUM_BASES, (1, 2048))
        bp_start, bp_end = center_crop_bins_to_bp(2048, 128, 7)
        with torch.no_grad():
            torch.testing.assert_close(cropped(x), full(x)[:, bp_start // 128 : bp_end // 128])

    def test_pretrained_loader_checks_the_contract_first(self) -> None:
        with pytest.raises(ValueError, match="not a multiple of bin_size=128"):
            EnformerWrapper.from_pretrained(input_length=196609, bin_size=128, output_bins=896)
