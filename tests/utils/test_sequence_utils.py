"""Tests for sequence padding and signal extraction utilities."""

import pytest
import torch

from enhancerdesigner.utils.sequence_utils import (
    calculate_output_bins,
    calculate_padding,
    compute_output_bin_mapping,
    extract_sequence_signal,
    pad_sequence,
    validate_bin_divisibility,
)


class TestCalculatePadding:
    """Tests for calculate_padding function."""

    def test_padding_rounds_up_to_bin_multiple(self):
        """Test that sequence length is rounded UP to nearest bin multiple."""
        # 200 bp should round up to 256 bp (2 bins of 128)
        adjusted, left, right = calculate_padding(200, 196608, 128, align_to_bins=True)
        assert adjusted == 256, f"Expected 256, got {adjusted}"
        assert adjusted + left + right == 196608

    def test_padding_already_divisible(self):
        """Test when sequence length is already divisible by bin_size."""
        adjusted, left, right = calculate_padding(256, 196608, 128, align_to_bins=True)
        assert adjusted == 256
        assert adjusted + left + right == 196608

    def test_left_padding_aligned_to_bins(self):
        """Test that left padding is aligned to bin boundaries."""
        _, left, _ = calculate_padding(200, 196608, 128, align_to_bins=True)
        assert left % 128 == 0, f"Left padding {left} not divisible by 128"

    def test_no_alignment_symmetric_padding(self):
        """Test padding without bin alignment."""
        adjusted, left, right = calculate_padding(500, 1000, 128, align_to_bins=False)
        # Should round up to 512 but padding might not be aligned
        assert adjusted == 512
        assert adjusted + left + right == 1000

    def test_bin_size_one(self):
        """Test with bin_size=1 (base-pair resolution)."""
        adjusted, left, right = calculate_padding(500, 1000, 1, align_to_bins=True)
        assert adjusted == 500
        assert left == 250
        assert right == 250

    def test_small_bin_sizes(self):
        """Test with various small bin sizes."""
        # bin_size=10
        adjusted, left, right = calculate_padding(123, 1000, 10, align_to_bins=True)
        assert adjusted == 130  # rounds up to nearest 10
        assert left % 10 == 0

    def test_large_sequence_error(self):
        """Test that error is raised if sequence exceeds target."""
        with pytest.raises(ValueError, match="exceeds target length"):
            calculate_padding(200000, 196608, 128, align_to_bins=True)

    def test_exact_fit_no_padding(self):
        """Test when sequence equals target length and is bin-aligned."""
        # 896 bp is already divisible by 128, so no rounding needed
        adjusted, left, right = calculate_padding(896, 896, 128, align_to_bins=True)
        assert adjusted == 896
        assert left == 0
        assert right == 0
        
        # Also test with larger matching sizes
        adjusted, left, right = calculate_padding(1024, 1024, 128, align_to_bins=True)
        assert adjusted == 1024
        assert left == 0
        assert right == 0


class TestExtractSequenceSignal:
    """Tests for extract_sequence_signal function."""

    def test_extract_centered_signal(self):
        """Test extracting signal from centered sequence."""
        # Mock model output: [1, 896, 5313]
        model_output = torch.randn(1, 896, 5313)

        # Metadata for 256bp region (2 bins) centered in 196608bp input
        metadata = {
            "original_length": 256,
            "left_pad": 98176,  # divisible by 128
        }

        signal = extract_sequence_signal(model_output, metadata, bin_size=128)

        # Should extract 2 bins (256 / 128 = 2)
        expected_bins = 2
        assert signal.shape == (1, expected_bins, 5313)

    def test_extract_single_bin(self):
        """Test extracting signal for single bin."""
        model_output = torch.randn(1, 896, 5313)
        metadata = {"original_length": 128, "left_pad": 98176}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128)
        assert signal.shape == (1, 1, 5313)

    def test_extract_multiple_bins(self):
        """Test extracting signal for multiple bins."""
        model_output = torch.randn(2, 896, 100)
        metadata = {"original_length": 512, "left_pad": 98048}  # 4 bins

        signal = extract_sequence_signal(model_output, metadata, bin_size=128)
        assert signal.shape == (2, 4, 100)

    def test_extract_without_left_pad(self):
        """Test extraction when sequence starts at beginning."""
        model_output = torch.randn(1, 896, 10)
        metadata = {"original_length": 256, "left_pad": 0}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128)
        # Should extract first 2 bins
        assert signal.shape == (1, 2, 10)
        # Verify it's actually the first bins
        torch.testing.assert_close(signal, model_output[:, 0:2, :])

    def test_partial_bin_coverage(self):
        """Test when sequence doesn't align perfectly to bin boundaries."""
        model_output = torch.randn(1, 896, 5313)
        # 200bp region should cover 2 bins (ceiling division)
        metadata = {"original_length": 200, "left_pad": 98176}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128)
        # Ceiling division: (200 + 127) // 128 = 2
        assert signal.shape == (1, 2, 5313)

    def test_bin_clamping_at_edges(self):
        """Test that extraction doesn't exceed model output dimensions."""
        model_output = torch.randn(1, 10, 100)  # Small output
        metadata = {"original_length": 1000, "left_pad": 5}

        # Should clamp to available bins
        signal = extract_sequence_signal(model_output, metadata, bin_size=128)
        assert signal.shape[1] <= 10


class TestComputeOutputBinMapping:
    """Tests for compute_output_bin_mapping function."""

    def test_basic_mapping(self):
        """Test basic bin mapping computation."""
        metadata = {"original_length": 256, "left_pad": 98176}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896)

        assert mapping["design_bin_start"] == 767  # 98176 // 128
        assert mapping["design_bin_end"] == 769  # ceiling of (98176 + 256) / 128
        assert mapping["design_bins_count"] == 2
        assert mapping["bin_size"] == 128
        assert mapping["total_bins"] == 896

    def test_mapping_at_start(self):
        """Test mapping when sequence is at the start."""
        metadata = {"original_length": 128, "left_pad": 0}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896)

        assert mapping["design_bin_start"] == 0
        assert mapping["design_bin_end"] == 1
        assert mapping["design_bp_start"] == 0
        assert mapping["design_bp_end"] == 128

    def test_mapping_with_partial_bins(self):
        """Test mapping with non-aligned sequence."""
        metadata = {"original_length": 200, "left_pad": 100}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896)

        # 100 // 128 = 0
        assert mapping["design_bin_start"] == 0
        # (100 + 200) = 300, ceiling division: (300 + 127) // 128 = 3
        assert mapping["design_bin_end"] == 3
        assert mapping["design_bins_count"] == 3


class TestPadSequence:
    """Tests for pad_sequence function."""

    def test_random_padding(self):
        """Test random DNA padding."""
        seq = torch.randn(1, 4, 100).softmax(dim=1)  # [B, 4, L]
        padded = pad_sequence(seq, left_pad=50, right_pad=50, mode="random")

        assert padded.shape == (1, 200, 4)  # [B, L, 4] channels-last
        # Check middle region matches original
        torch.testing.assert_close(padded[:, 50:150, :], seq.permute(0, 2, 1))

    def test_n_padding(self):
        """Test N-padding (all zeros)."""
        seq = torch.randn(1, 4, 100).softmax(dim=1)
        padded = pad_sequence(seq, left_pad=50, right_pad=50, mode="N")

        assert padded.shape == (1, 200, 4)
        # Check left padding is zeros
        assert torch.allclose(padded[:, :50, :], torch.zeros(1, 50, 4))
        # Check right padding is zeros
        assert torch.allclose(padded[:, 150:, :], torch.zeros(1, 50, 4))

    def test_no_padding(self):
        """Test when no padding is needed."""
        seq = torch.randn(1, 4, 100).softmax(dim=1)
        padded = pad_sequence(seq, left_pad=0, right_pad=0, mode="random")

        assert padded.shape == (1, 100, 4)
        torch.testing.assert_close(padded, seq.permute(0, 2, 1))

    def test_asymmetric_padding(self):
        """Test asymmetric padding."""
        seq = torch.randn(2, 4, 50).softmax(dim=1)
        padded = pad_sequence(seq, left_pad=100, right_pad=50, mode="random")

        assert padded.shape == (2, 200, 4)

    def test_batch_padding(self):
        """Test padding works with batches."""
        seq = torch.randn(5, 4, 100).softmax(dim=1)
        padded = pad_sequence(seq, left_pad=50, right_pad=50, mode="N")

        assert padded.shape == (5, 200, 4)


class TestCalculateOutputBins:
    """Tests for calculate_output_bins function."""

    def test_single_bin(self):
        """Test calculation for single bin."""
        bins, start, end = calculate_output_bins(128, 128)
        assert bins == 1
        assert end - start == 1

    def test_multiple_bins(self):
        """Test calculation for multiple bins."""
        bins, start, end = calculate_output_bins(512, 128)
        assert bins == 4
        assert end - start == 4

    def test_base_pair_resolution(self):
        """Test with bin_size=1."""
        bins, start, end = calculate_output_bins(1000, 1)
        assert bins == 1000


class TestValidateBinDivisibility:
    """Tests for validate_bin_divisibility function."""

    def test_valid_divisibility(self):
        """Test when length is divisible."""
        # Should not raise
        validate_bin_divisibility(256, 128, "test")
        validate_bin_divisibility(1024, 128, "test")

    def test_invalid_divisibility(self):
        """Test when length is not divisible."""
        with pytest.raises(ValueError, match="not divisible"):
            validate_bin_divisibility(200, 128, "test")

    def test_bin_size_one(self):
        """Test with bin_size=1 (always passes)."""
        validate_bin_divisibility(12345, 1, "test")


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_full_padding_and_extraction_pipeline(self):
        """Test complete workflow from padding calculation to signal extraction."""
        # Setup: 200bp sequence, need to pad to 1000bp with 128bp bins
        sequence_length = 200
        target_length = 1000
        bin_size = 128

        # Step 1: Calculate padding
        adjusted_length, left_pad, right_pad = calculate_padding(
            sequence_length, target_length, bin_size, align_to_bins=True
        )

        # Adjusted should be 256 (rounded up)
        assert adjusted_length == 256
        assert left_pad % bin_size == 0  # Aligned

        # Step 2: Create mock sequence and pad it
        seq = torch.randn(1, 4, adjusted_length).softmax(dim=1)
        padded = pad_sequence(seq, left_pad, right_pad, mode="N")
        assert padded.shape[1] == target_length

        # Step 3: Mock model forward pass
        # Model takes 1000bp input, outputs bins based on target_length/bin_size
        output_bins = target_length // bin_size
        model_output = torch.randn(1, output_bins, 100)

        # Step 4: Extract signal for original sequence
        metadata = {"original_length": adjusted_length, "left_pad": left_pad}
        extracted = extract_sequence_signal(model_output, metadata, bin_size)

        # Should extract 2 bins (256 / 128)
        assert extracted.shape == (1, 2, 100)

        # Step 5: Verify bin mapping
        mapping = compute_output_bin_mapping(metadata, bin_size, output_bins)
        assert mapping["design_bins_count"] == 2
        assert mapping["design_bin_start"] == left_pad // bin_size
        assert mapping["design_bin_end"] == mapping["design_bin_start"] + 2

    def test_enformer_scale_scenario(self):
        """Test with Enformer-scale parameters."""
        sequence_length = 500
        target_length = 196608  # Enformer input
        bin_size = 128  # Enformer bin size

        # Calculate padding
        adjusted, left, right = calculate_padding(
            sequence_length, target_length, bin_size, align_to_bins=True
        )

        # 500 rounds up to 512 (4 bins)
        assert adjusted == 512
        assert adjusted + left + right == target_length
        assert left % bin_size == 0

        # Mock Enformer output
        model_output = torch.randn(1, 896, 5313)

        # Extract signal
        metadata = {"original_length": adjusted, "left_pad": left}
        signal = extract_sequence_signal(model_output, metadata, bin_size)

        # Should extract 4 bins
        assert signal.shape == (1, 4, 5313)
