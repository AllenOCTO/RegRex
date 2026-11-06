"""Tests for sequence padding and signal extraction utilities."""

import numpy as np
import pytest
import torch

from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX, seq_to_indices, to_one_hot
from regrex.utils.sequence_utils import (
    calculate_output_bins,
    calculate_padding,
    center_pad_or_crop,
    compute_output_bin_mapping,
    compute_sequence_stats,
    content_mask_for_length,
    content_mask_for_padding,
    extract_sequence_signal,
    fetch_sequence,
    pad_sequence,
    parse_region,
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

    # Enformer geometry: 196608 bp input, 896 output bins of 128 bp, so the outputs start 320 bins in.
    @pytest.mark.parametrize(
        "original_length, left_pad, bins",
        [
            (256, 98176, (447, 449)),  # input bins 767-768
            (128, 98176, (447, 448)),
            (512, 98048, (446, 450)),
            (200, 98176, (447, 449)),  # a partly covered bin is included
        ],
    )
    def test_extracts_the_output_bins_under_the_region(self, original_length, left_pad, bins):
        model_output = torch.arange(2 * 896 * 3, dtype=torch.float32).view(2, 896, 3)
        expected = model_output[:, bins[0] : bins[1]].clone()
        metadata = {"original_length": original_length, "left_pad": left_pad}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128, input_length=196608)

        torch.testing.assert_close(signal, expected)

    def test_borzoi_center_crop_offset(self):
        """Test that Borzoi input bins map to center-cropped output bins."""
        model_output = torch.arange(6144).reshape(1, 6144)
        metadata = {"original_length": 64, "left_pad": 262112}

        signal = extract_sequence_signal(model_output, metadata, bin_size=32, input_length=524288)
        mapping = compute_output_bin_mapping(metadata, 32, 6144, 524288)

        torch.testing.assert_close(signal, torch.tensor([[3071, 3072]]))
        assert mapping["design_bin_start"] == 3071
        assert mapping["design_bin_end"] == 3073

    def test_extract_without_left_pad(self):
        """Test extraction when sequence starts at beginning."""
        model_output = torch.randn(1, 896, 10)
        metadata = {"original_length": 256, "left_pad": 0}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128, input_length=114688)
        # Should extract first 2 bins
        assert signal.shape == (1, 2, 10)
        # Verify it's actually the first bins
        torch.testing.assert_close(signal, model_output[:, 0:2, :])

    def test_missing_left_pad_means_no_left_padding(self):
        model_output = torch.randn(1, 896, 10)
        metadata = {"original_length": 256}

        signal = extract_sequence_signal(model_output, metadata, bin_size=128, input_length=114688)

        torch.testing.assert_close(signal, model_output[:, 0:2, :])

    def test_rejects_region_outside_output_coverage(self):
        """Test that extraction rejects regions removed by center cropping."""
        model_output = torch.randn(1, 10, 100)
        metadata = {"original_length": 1000, "left_pad": 5}

        with pytest.raises(ValueError, match="outside the available range"):
            extract_sequence_signal(model_output, metadata, bin_size=128, input_length=2560)


class TestComputeOutputBinMapping:
    """Tests for compute_output_bin_mapping function."""

    def test_basic_mapping(self):
        """Test basic bin mapping computation."""
        metadata = {"original_length": 256, "left_pad": 98176}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896, input_length=196608)

        assert mapping["design_bin_start"] == 447  # 767 input bin - 320-bin crop offset
        assert mapping["design_bin_end"] == 449
        assert mapping["design_bins_count"] == 2
        assert mapping["bin_size"] == 128
        assert mapping["total_bins"] == 896

    def test_mapping_at_start(self):
        """Test mapping when sequence is at the start."""
        metadata = {"original_length": 128, "left_pad": 0}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896, input_length=114688)

        assert mapping["design_bin_start"] == 0
        assert mapping["design_bin_end"] == 1
        assert mapping["design_bp_start"] == 0
        assert mapping["design_bp_end"] == 128

    def test_mapping_with_partial_bins(self):
        """Test mapping with non-aligned sequence."""
        metadata = {"original_length": 200, "left_pad": 100}
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896, input_length=114688)

        # 100 // 128 = 0
        assert mapping["design_bin_start"] == 0
        # (100 + 200) = 300, ceiling division: (300 + 127) // 128 = 3
        assert mapping["design_bin_end"] == 3
        assert mapping["design_bins_count"] == 3


class TestPadSequence:
    """Tests for pad_sequence function."""

    def test_random_padding(self):
        """Test random DNA padding."""
        seq = torch.randn(1, 100, 4).softmax(dim=2)  # [B, L, 4]
        padded = pad_sequence(seq, left_pad=50, right_pad=50, mode="random")

        assert padded.shape == (1, 200, 4)  # [B, L, 4] channels-last
        # Check middle region matches original
        torch.testing.assert_close(padded[:, 50:150, :], seq)

    def test_n_padding(self):
        """Test N-padding (all zeros)."""
        seq = torch.randn(1, 100, 4).softmax(dim=2)
        padded = pad_sequence(seq, left_pad=50, right_pad=50, mode="N")

        assert padded.shape == (1, 200, 4)
        # Check left padding is zeros
        assert torch.allclose(padded[:, :50, :], torch.zeros(1, 50, 4))
        # Check right padding is zeros
        assert torch.allclose(padded[:, 150:, :], torch.zeros(1, 50, 4))

    def test_no_padding(self):
        """Test when no padding is needed."""
        seq = torch.randn(1, 100, 4).softmax(dim=2)
        padded = pad_sequence(seq, left_pad=0, right_pad=0, mode="random")

        assert padded.shape == (1, 100, 4)
        torch.testing.assert_close(padded, seq)

    @pytest.mark.parametrize("mode", ["random", "N"])
    @pytest.mark.parametrize("left_pad, right_pad", [(100, 50), (1000, 10), (10, 1000)])
    def test_asymmetric_padding_keeps_each_side(self, mode, left_pad, right_pad):
        """Each side gets its own pad width; the sequence sits between them unchanged."""
        seq = torch.randn(3, 50, 4).softmax(dim=2)
        padded = pad_sequence(seq, left_pad=left_pad, right_pad=right_pad, mode=mode)

        assert padded.shape == (3, left_pad + 50 + right_pad, 4)
        torch.testing.assert_close(padded[:, left_pad : left_pad + 50], seq)
        pads = torch.cat([padded[:, :left_pad], padded[:, left_pad + 50 :]], dim=1)
        if mode == "N":
            torch.testing.assert_close(pads, torch.zeros_like(pads))
        else:  # random bases: every position is exactly one base
            torch.testing.assert_close(pads.sum(dim=2), torch.ones(pads.shape[:2]))
            assert set(pads.unique().tolist()) == {0.0, 1.0}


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
        # Setup: 200bp sequence, need to pad to 1024bp (eight 128bp bins)
        sequence_length = 200
        target_length = 1024
        bin_size = 128

        # Step 1: Calculate padding
        adjusted_length, left_pad, right_pad = calculate_padding(
            sequence_length, target_length, bin_size, align_to_bins=True
        )

        # Adjusted should be 256 (rounded up)
        assert adjusted_length == 256
        assert left_pad % bin_size == 0  # Aligned

        # Step 2: Create mock sequence and pad it
        seq = torch.randn(1, adjusted_length, 4).softmax(dim=2)
        padded = pad_sequence(seq, left_pad, right_pad, mode="N")
        assert padded.shape[1] == target_length

        # Step 3: Mock model forward pass
        # Model takes 1000bp input, outputs bins based on target_length/bin_size
        output_bins = target_length // bin_size
        model_output = torch.randn(1, output_bins, 100)

        # Step 4: Extract signal for original sequence
        metadata = {"original_length": adjusted_length, "left_pad": left_pad}
        extracted = extract_sequence_signal(model_output, metadata, bin_size, target_length)

        # Should extract 2 bins (256 / 128)
        assert extracted.shape == (1, 2, 100)

        # Step 5: Verify bin mapping
        mapping = compute_output_bin_mapping(metadata, bin_size, output_bins, target_length)
        assert mapping["design_bins_count"] == 2
        assert mapping["design_bin_start"] == left_pad // bin_size
        assert mapping["design_bin_end"] == mapping["design_bin_start"] + 2

    def test_enformer_scale_scenario(self):
        """Test with Enformer-scale parameters."""
        sequence_length = 500
        target_length = 196608  # Enformer input
        bin_size = 128  # Enformer bin size

        # Calculate padding
        adjusted, left, right = calculate_padding(sequence_length, target_length, bin_size, align_to_bins=True)

        # 500 rounds up to 512 (4 bins)
        assert adjusted == 512
        assert adjusted + left + right == target_length
        assert left % bin_size == 0

        # Mock Enformer output
        model_output = torch.randn(1, 896, 5313)

        # Extract signal
        metadata = {"original_length": adjusted, "left_pad": left}
        signal = extract_sequence_signal(model_output, metadata, bin_size, target_length)

        # Should extract 4 bins
        assert signal.shape == (1, 4, 5313)


class TestAdjustSequenceToLength:
    """Tests for adjust_sequence_to_length function."""

    def test_no_adjustment_needed(self):
        """Test when sequence is already correct length."""
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length(
            chrom="chr1", start=100, end=200, target_length=100, chrom_length=1000
        )

        assert success
        assert new_start == 100
        assert new_end == 200
        assert left_pad == 0
        assert right_pad == 0

    def test_extend_centered(self):
        """Test extending sequence centered on original."""
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        # 100bp region at 400-500, extend to 200bp
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length(
            chrom="chr1", start=400, end=500, target_length=200, chrom_length=1000
        )

        assert success
        # Should center at 450, so 450-100=350 to 450+100=550
        assert new_start == 350
        assert new_end == 550
        assert left_pad == 0
        assert right_pad == 0

    def test_left_boundary_padding(self):
        """Test padding when hitting left chromosome boundary."""
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        # Region at start, need to pad left
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length(
            chrom="chr1", start=10, end=60, target_length=200, chrom_length=1000
        )

        assert success
        assert new_start == 0
        assert left_pad > 0
        assert new_end - new_start + left_pad + right_pad == 200

    def test_right_boundary_padding(self):
        """Test padding when hitting right chromosome boundary."""
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        # Region near end
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length(
            chrom="chr1", start=940, end=990, target_length=200, chrom_length=1000
        )

        assert success
        assert new_end == 1000
        assert right_pad > 0
        assert new_end - new_start + left_pad + right_pad == 200

    def test_both_boundaries_padding(self):
        """Test padding when chromosome is shorter than target."""
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        # Small chromosome
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length(
            chrom="chr1", start=20, end=30, target_length=100, chrom_length=50
        )

        assert success
        assert new_start == 0
        assert new_end == 50
        assert left_pad + right_pad > 0
        assert new_end - new_start + left_pad + right_pad == 100


class TestGenomicPadding:
    """Tests for genomic padding mode in pad_sequence."""

    def test_genomic_padding_requires_genome(self):
        """Test that genomic padding mode requires genome parameter."""
        seq = torch.randn(1, 100, 4).softmax(dim=2)

        with pytest.raises(ValueError, match="Genomic padding mode requires"):
            pad_sequence(seq, left_pad=50, right_pad=50, mode="genomic")

    def test_genomic_padding_with_mock_genome(self):
        """Test genomic padding with a mock genome object."""
        from pathlib import Path
        from tempfile import NamedTemporaryFile

        from pyfaidx import Fasta

        # Create a temporary FASTA file
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">chr1\n")
            f.write("ACGT" * 50 + "\n")  # 200 bp
            genome_path = f.name

        try:
            genome = Fasta(genome_path)
            seq = torch.randn(1, 50, 4).softmax(dim=2)

            # Pad with genomic sequence
            padded = pad_sequence(
                seq,
                left_pad=25,
                right_pad=25,
                mode="genomic",
                genome=genome,
                chrom="chr1",
                start=50,
                end=100,
                chrom_length=200,
            )

            assert padded.shape == (1, 100, 4)
            # Check that padding is valid one-hot
            assert torch.allclose(padded.sum(dim=2), torch.ones(1, 100))
        finally:
            Path(genome_path).unlink()
            fai_path = Path(genome_path + ".fai")
            if fai_path.exists():
                fai_path.unlink()

    def test_genomic_padding_at_chromosome_boundary(self):
        """Flanks overhanging either chromosome end are filled with padding on the outer side."""
        from pathlib import Path
        from tempfile import NamedTemporaryFile

        from pyfaidx import Fasta

        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">chr1\n")
            f.write("A" * 10 + "C" * 10 + "G" * 10 + "T" * 10 + "\n")  # 40 bp
            genome_path = f.name

        try:
            genome = Fasta(genome_path)
            seq = torch.randn(1, 20, 4).softmax(dim=2)

            # Both flanks need more bases than the chromosome has beyond [10, 30).
            padded = pad_sequence(
                seq,
                left_pad=30,
                right_pad=20,
                mode="genomic",
                genome=genome,
                chrom="chr1",
                start=10,
                end=30,
                chrom_length=40,
            )

            assert padded.shape == (1, 70, 4)
            left = torch.from_numpy(to_one_hot(seq_to_indices("." * 20 + "A" * 10)))
            right = torch.from_numpy(to_one_hot(seq_to_indices("T" * 10 + "." * 10)))
            torch.testing.assert_close(padded[0, :30], left)
            torch.testing.assert_close(padded[:, 30:50], seq)
            torch.testing.assert_close(padded[0, 50:], right)
        finally:
            Path(genome_path).unlink()
            fai_path = Path(genome_path + ".fai")
            if fai_path.exists():
                fai_path.unlink()


class TestPaddingModeConsistency:
    """Tests to ensure all padding modes produce valid sequences."""

    def test_all_modes_produce_valid_onehot(self):
        """Test that all padding modes produce valid one-hot encoding."""
        seq = torch.randn(1, 100, 4).softmax(dim=2)

        for mode in ["random", "N"]:
            padded = pad_sequence(seq, left_pad=50, right_pad=50, mode=mode)

            # Check shape
            assert padded.shape == (1, 200, 4)

            # For random mode, all positions should sum to 1
            # For N mode, padding positions sum to 0, but middle sums to 1
            if mode == "random":
                assert torch.allclose(padded.sum(dim=2), torch.ones(1, 200))
            elif mode == "N":
                # Middle region (original sequence) should sum to 1
                middle = padded[:, 50:150, :]
                assert torch.allclose(middle.sum(dim=2), torch.ones(1, 100))


class TestBackwardCompatibility:
    """Tests for backward compatibility aliases."""

    def test_extract_design_signal_alias(self):
        """Test that extract_design_signal is an alias for extract_sequence_signal."""
        from regrex.utils.sequence_utils import extract_design_signal, extract_sequence_signal

        assert extract_design_signal is extract_sequence_signal


class TestSequenceUtilsEdgeCases:
    """Test edge cases across all sequence utils functions."""

    def test_calculate_padding_bin_size_one(self):
        """Test calculate_padding with bin_size=1 (no rounding)."""
        adjusted, left, right = calculate_padding(123, 1000, bin_size=1, align_to_bins=True)

        assert adjusted == 123  # No rounding
        assert left + right == 877


class TestRealWorldScenarios:
    """Tests based on real-world usage scenarios."""

    def test_typical_design_workflow(self):
        """Test a typical sequence design workflow."""
        # Step 1: Calculate padding for 2048bp design
        design_length = 2048
        model_input = 196608
        bin_size = 128

        adjusted, left, right = calculate_padding(design_length, model_input, bin_size, align_to_bins=True)

        assert adjusted == 2048  # Already bin-aligned
        assert left % bin_size == 0

        # Step 2: Create mock design sequence
        design_seq = torch.randn(1, adjusted, 4).softmax(dim=2)

        # Step 3: Pad sequence
        padded = pad_sequence(design_seq, left, right, mode="random")
        assert padded.shape == (1, model_input, 4)

        # Step 4: Mock model output
        model_output = torch.randn(1, 896, 5313)

        # Step 5: Extract design signal
        metadata = {"original_length": adjusted, "left_pad": left}
        design_signal = extract_sequence_signal(model_output, metadata, bin_size, model_input)

        expected_bins = adjusted // bin_size
        assert design_signal.shape == (1, expected_bins, 5313)

    def test_short_sequence_inference(self):
        """Test inference on a short genomic sequence."""
        # Short sequence (200bp)
        sequence_length = 200
        target_length = 196608
        bin_size = 128

        # Calculate padding (should round up to 256)
        adjusted, left, right = calculate_padding(sequence_length, target_length, bin_size, align_to_bins=True)

        assert adjusted == 256
        assert adjusted + left + right == target_length

        # Simulate extracting the signal
        metadata = {"original_length": adjusted, "left_pad": left}
        model_output = torch.randn(1, 896, 5313)
        signal = extract_sequence_signal(model_output, metadata, bin_size, target_length)

        assert signal.shape == (1, 2, 5313)  # 256bp = 2 bins

    def test_multiple_sequence_batch_processing(self):
        """Test processing multiple sequences in a batch."""
        # Process 10 different short sequences
        batch_size = 10
        sequence_length = 500
        bin_size = 128

        adjusted, left, right = calculate_padding(sequence_length, 196608, bin_size, align_to_bins=True)

        # 500 rounds to 512
        assert adjusted == 512

        # Create batch of sequences
        seqs = torch.randn(batch_size, adjusted, 4).softmax(dim=2)
        padded = pad_sequence(seqs, left, right, mode="random")

        assert padded.shape == (batch_size, 196608, 4)

        # Extract signals
        model_output = torch.randn(batch_size, 896, 5313)
        metadata = {"original_length": adjusted, "left_pad": left}
        signals = extract_sequence_signal(model_output, metadata, bin_size, 196608)

        assert signals.shape == (batch_size, 4, 5313)


class TestParseRegion:
    """Tests for parse_region function."""

    def test_basic_region(self):
        chrom, start, end = parse_region("chr9:72898724-72898941")
        assert chrom == "chr9"
        assert start == 72898724
        assert end == 72898941

    def test_commas_stripped(self):
        chrom, start, end = parse_region("chr9:72,898,724-72,898,941")
        assert chrom == "chr9"
        assert start == 72898724
        assert end == 72898941

    def test_non_standard_chrom(self):
        chrom, start, end = parse_region("chrUn_gl000220:100-200")
        assert chrom == "chrUn_gl000220"
        assert start == 100
        assert end == 200

    def test_missing_colon_raises(self):
        with pytest.raises(ValueError, match="Invalid region format"):
            parse_region("chr9_72898724-72898941")

    def test_missing_dash_raises(self):
        with pytest.raises(ValueError, match="Invalid region format"):
            parse_region("chr9:7289872472898941")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="Invalid region format"):
            parse_region("")

    def test_non_integer_coords_raises(self):
        with pytest.raises(ValueError):
            parse_region("chr9:abc-def")


class TestFetchSequence:
    """Tests for fetch_sequence function with a minimal FASTA."""

    @pytest.fixture()
    def tiny_fasta(self, tmp_path):
        """Create a minimal FASTA file and return an open pyfaidx.Fasta."""
        from pyfaidx import Fasta

        fa_path = tmp_path / "test.fa"
        fa_path.write_text(">chr1\nACGTACGTNN\n")
        genome = Fasta(str(fa_path))
        yield genome
        genome.close()

    def test_roundtrip(self, tiny_fasta):
        """Fetch known sequence and verify integer encoding."""
        result = fetch_sequence(tiny_fasta, "chr1", 0, 10)
        # A=0, C=1, G=2, T=3, N=4
        expected = [0, 1, 2, 3, 0, 1, 2, 3, 4, 4]
        assert list(result) == expected

    def test_subsequence(self, tiny_fasta):
        result = fetch_sequence(tiny_fasta, "chr1", 2, 6)
        # GTAC → G=2, T=3, A=0, C=1
        assert list(result) == [2, 3, 0, 1]

    def test_length_matches(self, tiny_fasta):
        result = fetch_sequence(tiny_fasta, "chr1", 0, 5)
        assert len(result) == 5

    def test_dtype_is_int8(self, tiny_fasta):
        result = fetch_sequence(tiny_fasta, "chr1", 0, 4)
        assert result.dtype == np.int8


class TestCenterPadOrCrop:
    """Tests for center_pad_or_crop function."""

    def test_no_change_when_equal(self):
        arr = np.array([0, 1, 2, 3], dtype=np.int8)
        result = center_pad_or_crop(arr, 4)
        assert list(result) == [0, 1, 2, 3]

    def test_center_pad_even(self):
        arr = np.array([0, 1], dtype=np.int8)
        result = center_pad_or_crop(arr, 6)
        assert len(result) == 6
        assert result[0] == PADDING_INDEX
        assert result[1] == PADDING_INDEX
        assert result[2] == 0
        assert result[3] == 1
        assert result[4] == PADDING_INDEX
        assert result[5] == PADDING_INDEX

    def test_center_pad_odd(self):
        """Odd total padding: left gets floor, right gets ceil."""
        arr = np.array([0, 1, 2], dtype=np.int8)
        result = center_pad_or_crop(arr, 6)
        assert len(result) == 6
        # pad_total=3, pad_left=1, pad_right=2
        assert result[0] == PADDING_INDEX
        assert list(result[1:4]) == [0, 1, 2]
        assert result[4] == PADDING_INDEX
        assert result[5] == PADDING_INDEX

    def test_center_crop(self):
        arr = np.array([0, 1, 2, 3, 4, 5], dtype=np.int8)
        result = center_pad_or_crop(arr, 2)
        assert len(result) == 2
        # start = (6 - 2) // 2 = 2 → [2, 3]
        assert list(result) == [2, 3]

    def test_center_crop_odd(self):
        """Odd-length input cropped to even target."""
        arr = np.array([0, 1, 2, 3, 4], dtype=np.int8)
        result = center_pad_or_crop(arr, 2)
        # start = (5 - 2) // 2 = 1 → [1, 2]
        assert list(result) == [1, 2]

    def test_output_dtype_is_int64(self):
        arr = np.array([0, 1], dtype=np.int8)
        result = center_pad_or_crop(arr, 4)
        assert result.dtype == np.int64

    def test_single_element_padded(self):
        arr = np.array([2], dtype=np.int8)
        result = center_pad_or_crop(arr, 3)
        assert len(result) == 3
        assert result[0] == PADDING_INDEX
        assert result[1] == 2
        assert result[2] == PADDING_INDEX

    def test_pad_total_one_pads_right(self):
        """pad_total==1 gives pad_left=0, pad_right=1 (must still pad, not return as-is)."""
        arr = np.array([0, 1, 2], dtype=np.int8)
        result = center_pad_or_crop(arr, 4)
        assert list(result) == [0, 1, 2, PADDING_INDEX]

    def test_crop_to_one(self):
        arr = np.array([0, 1, 2, 3, 4], dtype=np.int8)
        result = center_pad_or_crop(arr, 1)
        # start = (5 - 1) // 2 = 2 → [2]
        assert list(result) == [2]

    def test_preserves_n_encoding(self):
        """N-bases (encoded as 4) survive round-trip."""
        arr = np.array([0, 4, 2, 4], dtype=np.int8)
        result = center_pad_or_crop(arr, 4)
        assert list(result) == [0, 4, 2, 4]

    def test_pad_value_n(self):
        """pad_value=N_INDEX fills padding with N instead of PADDING_INDEX."""
        arr = np.array([0, 1], dtype=np.int8)
        result = center_pad_or_crop(arr, 6, pad_value=N_INDEX)
        assert list(result) == [N_INDEX, N_INDEX, 0, 1, N_INDEX, N_INDEX]

    def test_2d_input_raises(self):
        arr = np.array([[0, 1], [2, 3]], dtype=np.int8)
        with pytest.raises(ValueError, match="1-D"):
            center_pad_or_crop(arr, 2)

    def test_zero_target_length_raises(self):
        arr = np.array([0, 1, 2], dtype=np.int8)
        with pytest.raises(ValueError, match="positive"):
            center_pad_or_crop(arr, 0)

    def test_negative_target_length_raises(self):
        arr = np.array([0, 1, 2], dtype=np.int8)
        with pytest.raises(ValueError, match="positive"):
            center_pad_or_crop(arr, -1)


class TestContentMaskForLength:
    """Tests for content_mask_for_length (polarity: True=content, False=fill)."""

    def test_dtype_is_bool(self):
        assert content_mask_for_length(2, 6).dtype == bool

    def test_short_input_is_padded_centered(self):
        # len 2 -> length 6: 2 left pads, 2 right pads, content in the middle
        assert content_mask_for_length(2, 6).tolist() == [False, False, True, True, False, False]

    def test_odd_padding_left_floor_right_ceil(self):
        # len 3 -> 6: pad_total=3, left=1, right=2
        assert content_mask_for_length(3, 6).tolist() == [False, True, True, True, False, False]

    def test_equal_length_all_content(self):
        assert content_mask_for_length(4, 4).tolist() == [True, True, True, True]

    def test_long_input_cropped_all_content(self):
        # cropping never removes real content from the retained window
        assert content_mask_for_length(8, 4).tolist() == [True, True, True, True]

    def test_matches_center_pad_or_crop_geometry(self):
        # the mask must align with where center_pad_or_crop places the real bases
        original = np.arange(3, dtype=np.int64)  # values 0, 1, 2 (all real)
        padded = center_pad_or_crop(original, 7, pad_value=PADDING_INDEX)
        assert content_mask_for_length(3, 7).tolist() == (padded != PADDING_INDEX).tolist()


class TestSharedCentering:
    """Sequence and genomic-window centring select the same positions."""

    def test_genomic_crop_matches_sequence_crop(self):
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        values = np.arange(16)
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length("chr1", 0, 16, 7, 100)
        assert (new_start, new_end, left_pad, right_pad, success) == (4, 11, 0, 0, True)
        assert center_pad_or_crop(values, 7).tolist() == values[new_start:new_end].tolist() == list(range(4, 11))

    def test_genomic_extension_matches_sequence_padding(self):
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        # Extending chr1:10-17 (7 bp) to 16 bp puts the region at window offset 4, as centre padding does.
        new_start, new_end, left_pad, right_pad, success = adjust_sequence_to_length("chr1", 10, 17, 16, 100)
        assert (new_start, new_end, left_pad, right_pad, success) == (6, 22, 0, 0, True)
        assert 10 - new_start == calculate_padding(7, 16, 1, align_to_bins=False)[1] == 4
        assert content_mask_for_length(7, 16).nonzero()[0].tolist() == list(range(4, 11))

    def test_extension_over_the_chromosome_start_pads_instead_of_shifting(self):
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        assert adjust_sequence_to_length("chr1", 0, 7, 16, 100) == (0, 12, 4, 0, True)

    def test_extension_over_both_ends_of_a_short_chromosome(self):
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        assert adjust_sequence_to_length("chr1", 20, 30, 100, 50) == (0, 50, 25, 25, True)

    def test_window_outside_the_chromosome_fails_softly(self, caplog):
        from regrex.utils.sequence_utils import adjust_sequence_to_length

        assert adjust_sequence_to_length("chr1", 500, 510, 20, 100) == (500, 510, 0, 0, False)
        assert "cannot be adjusted" in caplog.text

    def test_pad_and_crop_round_trip_keeps_positions(self):
        values = np.arange(7)
        padded = center_pad_or_crop(values, 16)
        assert padded[4:11].tolist() == values.tolist()
        assert center_pad_or_crop(np.arange(16), 7).tolist() == list(range(4, 11))


def test_content_mask_for_padding_marks_fill_at_both_ends():
    mask = content_mask_for_padding(np.array([2, 0, 0]), np.array([1, 0, 5]), 5)
    np.testing.assert_array_equal(
        mask,
        [[False, False, True, True, False], [True] * 5, [False] * 5],
    )


@pytest.mark.parametrize(("left", "right"), [([-1], [0]), ([3], [3]), ([0, 1], [0])])
def test_content_mask_for_padding_rejects_invalid_fill(left, right):
    with pytest.raises(ValueError, match="left_pad and right_pad"):
        content_mask_for_padding(np.array(left), np.array(right), 5)


class TestComputeSequenceStats:
    """Test the compute_sequence_stats helper."""

    def test_all_a(self):
        """All A's: GC=0, frac_A=1."""
        x = torch.zeros(4, 100)
        x[0, :] = 1.0  # A channel
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(0.0)
        assert stats["frac_A"] == pytest.approx(1.0)
        assert stats["frac_C"] == pytest.approx(0.0)
        assert stats["frac_G"] == pytest.approx(0.0)
        assert stats["frac_T"] == pytest.approx(0.0)

    def test_all_gc(self):
        """Half G, half C: GC=1."""
        x = torch.zeros(4, 100)
        x[1, :50] = 1.0  # C
        x[2, 50:] = 1.0  # G
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(1.0)
        assert stats["frac_C"] == pytest.approx(0.5)
        assert stats["frac_G"] == pytest.approx(0.5)

    def test_equal_composition(self):
        """25% each nucleotide: GC=0.5."""
        x = torch.zeros(4, 100)
        x[0, :25] = 1.0  # A
        x[1, 25:50] = 1.0  # C
        x[2, 50:75] = 1.0  # G
        x[3, 75:] = 1.0  # T
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(0.5)
        assert stats["frac_A"] == pytest.approx(0.25)
        assert stats["frac_C"] == pytest.approx(0.25)
        assert stats["frac_G"] == pytest.approx(0.25)
        assert stats["frac_T"] == pytest.approx(0.25)

    def test_batched_input(self):
        """3D input uses first sample only."""
        x = torch.zeros(2, 4, 100)
        x[0, 0, :] = 1.0  # first sample: all A
        x[1, 3, :] = 1.0  # second sample: all T
        stats = compute_sequence_stats(x)
        assert stats["frac_A"] == pytest.approx(1.0)
        assert stats["frac_T"] == pytest.approx(0.0)

    def test_fractions_sum_to_one(self):
        """Fractions should sum to 1."""
        x = torch.randn(4, 200)
        x = torch.softmax(x, dim=0)  # valid one-hot-ish
        stats = compute_sequence_stats(x)
        total = stats["frac_A"] + stats["frac_C"] + stats["frac_G"] + stats["frac_T"]
        assert total == pytest.approx(1.0)
