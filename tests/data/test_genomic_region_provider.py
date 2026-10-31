"""
Tests for GenomicRegionProvider.

Test coverage includes:
- Sequence extraction from genome
- Coordinate parsing (string and dict formats)
- Chromosome name translation (chr/nochr variants)
- Automatic padding with bin alignment
- Different padding modes (genomic, random, N)
- Edge cases (chromosome boundaries, invalid regions)
- Metadata generation
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
import torch

from regrex.data.inputs.sequences import GenomicRegionProvider
from regrex.utils.sequence_encoding import one_hot_to_seq_torch, seq_to_indices, to_one_hot


def assert_onehot_equals(seq: torch.Tensor, expected: str) -> None:
    """Compare a ``(1, L, 4)`` one-hot batch of one window with a string, where ``.`` is padding."""
    torch.testing.assert_close(seq, torch.from_numpy(to_one_hot(seq_to_indices(expected))).unsqueeze(0))


@pytest.fixture
def test_genome():
    """Create a temporary FASTA file for testing."""
    with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
        # Create a simple test genome with known sequences
        f.write(">chr1\n")
        f.write("A" * 50 + "C" * 50 + "G" * 50 + "T" * 50 + "\n")  # 200 bp total
        f.write(">chr2\n")
        f.write("ACGT" * 25 + "\n")  # 100 bp total
        f.write(">1\n")  # Test chromosome without "chr" prefix
        f.write("GGGG" * 25 + "\n")  # 100 bp total
        genome_path = f.name

    yield genome_path

    # Cleanup
    Path(genome_path).unlink()
    fai_path = Path(genome_path + ".fai")
    if fai_path.exists():
        fai_path.unlink()


class TestBasicInitialization:
    """Test basic initialization and setup."""

    def test_basic_init(self, test_genome):
        """Test basic initialization."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        assert provider.genome_path == test_genome
        assert len(provider.regions) == 0
        assert provider.default_padding == "genomic"

    def test_init_with_regions(self, test_genome):
        """Test initialization with predefined regions."""
        regions = [
            {"chrom": "chr1", "start": 0, "end": 100},
            {"chrom": "chr2", "start": 10, "end": 60},
        ]
        provider = GenomicRegionProvider(genome_path=test_genome, regions=regions)
        assert len(provider.regions) == 2

    def test_init_with_parameters(self, test_genome):
        """Test initialization with sequence_length and bin_size."""
        provider = GenomicRegionProvider(
            genome_path=test_genome, sequence_length=1000, bin_size=128, default_padding="random"
        )
        assert provider.sequence_length == 1000
        assert provider.bin_size == 128
        assert provider.default_padding == "random"

    def test_chromosome_lengths_loaded(self, test_genome):
        """Test that chromosome lengths are loaded correctly."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        assert "chr1" in provider.chrom_lengths
        assert provider.chrom_lengths["chr1"] == 200
        assert provider.chrom_lengths["chr2"] == 100


class TestRegionParsing:
    """Test region parsing from different formats."""

    def test_parse_dict_region(self, test_genome):
        """Test parsing region from dict."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        region = {"chrom": "chr1", "start": 10, "end": 50}
        parsed = provider._parse_region(region)
        assert parsed == region

    def test_parse_string_region(self, test_genome):
        """Test parsing region from string format."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        region_str = "chr1:10-50"
        parsed = provider._parse_region(region_str)
        assert parsed == {"chrom": "chr1", "start": 10, "end": 50}

    def test_parse_string_with_commas(self, test_genome):
        """Test parsing region string with comma separators."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        region_str = "chr1:1,000-2,000"
        parsed = provider._parse_region(region_str)
        assert parsed == {"chrom": "chr1", "start": 1000, "end": 2000}

    def test_invalid_region_format(self, test_genome):
        """Test error handling for invalid region format."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        with pytest.raises(ValueError, match="Invalid region format"):
            provider._parse_region("invalid_format")

    def test_missing_colon(self, test_genome):
        """Test error when colon is missing."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        with pytest.raises(ValueError, match="Invalid region format"):
            provider._parse_region("chr1-10-50")


class TestChromosomeTranslation:
    """Test chromosome name translation."""

    def test_direct_match(self, test_genome):
        """Test when chromosome name matches directly."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        assert provider._translate_chrom_name("chr1") == "chr1"
        assert provider._translate_chrom_name("chr2") == "chr2"

    def test_chr_to_nochr_translation(self, test_genome):
        """Test translation from chr1 to 1."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        # "chr1" exists, but "1" also exists - should prefer direct match
        assert provider._translate_chrom_name("1") == "1"

    def test_nochr_to_chr_translation(self, test_genome):
        """Test translation from 1 to chr1."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        # When trying to access "2", should fall back to "chr2"
        assert provider._translate_chrom_name("2") == "chr2"

    def test_unknown_chromosome_error(self, test_genome):
        """Test error for unknown chromosome."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        with pytest.raises(ValueError, match="Chromosome .* not found"):
            provider._translate_chrom_name("chrX")


class TestSequenceExtraction:
    """Test sequence extraction without padding."""

    def test_basic_sequence_extraction(self, test_genome):
        """Test extracting a basic sequence."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        seq, metadata = provider.get_sequence("chr1:0-50")

        # Should get 50 A's (channels-last format)
        assert seq.shape == (1, 50, 4)
        # Check that it's all A's (index 0 in one-hot)
        assert torch.all(seq[0, :, 0] == 1.0)

    def test_sequence_from_middle(self, test_genome):
        """Test extracting sequence from middle of chromosome."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        # chr1: A*50 + C*50 + G*50 + T*50
        # Extract from position 50-60 (should be C's)
        seq, metadata = provider.get_sequence("chr1:50-60")

        assert seq.shape == (1, 10, 4)
        # Check that it's all C's (index 1 in one-hot)
        assert torch.all(seq[0, :, 1] == 1.0)

    def test_sequence_metadata_without_padding(self, test_genome):
        """Test metadata when no padding is applied."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        seq, metadata = provider.get_sequence("chr1:10-50")

        assert metadata["original_chrom"] == "chr1"
        assert metadata["original_start"] == 10
        assert metadata["original_end"] == 50
        assert metadata["original_length"] == 40
        assert metadata.get("left_pad", 0) == 0
        assert metadata.get("right_pad", 0) == 0


class TestPaddingModes:
    """Test different padding modes."""

    def test_genomic_padding(self, test_genome):
        """Test genomic padding mode."""
        provider = GenomicRegionProvider(
            genome_path=test_genome, sequence_length=200, bin_size=128, default_padding="genomic"
        )
        # Extract 50bp region from middle of chr1
        seq, metadata = provider.get_sequence("chr1:75-125", sequence_length=200, bin_size=128)

        assert seq.shape == (1, 200, 4)
        assert metadata["original_length"] == 128  # Rounded up to bin multiple (50 -> 128)
        assert metadata["left_pad"] % 128 == 0  # Aligned to bins
        assert metadata["padding_mode"] == "genomic"

    def test_genomic_bin_alignment_and_final_padding_are_contiguous(self, tmp_path):
        """Test that two-stage genomic padding fetches one contiguous window."""
        genome_sequence = "A" * 50 + "C" * 50 + "G" * 50 + "T" * 50
        genome_sequence *= 2
        genome_path = tmp_path / "patterned.fasta"
        genome_path.write_text(f">chr1\n{genome_sequence}\n")
        provider = GenomicRegionProvider(
            genome_path=str(genome_path),
            sequence_length=256,
            bin_size=128,
            default_padding="genomic",
        )

        sequence, metadata = provider.get_sequence("chr1:150-200")

        assert metadata["original_length"] == 128
        assert metadata["left_pad"] == 0
        assert metadata["right_pad"] == 128
        assert one_hot_to_seq_torch(sequence.squeeze(0), channels_first=False) == genome_sequence[111:367]

    def test_random_padding(self, test_genome):
        """Test random padding mode."""
        provider = GenomicRegionProvider(genome_path=test_genome, sequence_length=200, default_padding="random")
        seq, metadata = provider.get_sequence("chr1:10-60", sequence_length=200)

        assert seq.shape == (1, 200, 4)
        assert metadata["padding_mode"] == "random"
        # Check one-hot validity (all positions should sum to 1)
        assert torch.allclose(seq.sum(dim=2), torch.ones(1, 200))

    def test_n_padding(self, test_genome):
        """Test N-padding mode."""
        provider = GenomicRegionProvider(genome_path=test_genome, sequence_length=200, default_padding="N")
        seq, metadata = provider.get_sequence("chr1:50-100", sequence_length=200)

        assert seq.shape == (1, 200, 4)
        assert metadata["padding_mode"] == "N"


class TestBinAlignment:
    """Test bin alignment functionality."""

    def test_sequence_length_adjusted_to_bin_multiple(self, test_genome):
        """Test that sequence length is adjusted to bin multiple."""
        provider = GenomicRegionProvider(genome_path=test_genome, sequence_length=1000, bin_size=128)
        # Request 50bp sequence (not divisible by 128)
        seq, metadata = provider.get_sequence("chr1:0-50", sequence_length=1000, bin_size=128)

        # Should be adjusted to 128bp (next bin multiple)
        assert metadata["original_length"] == 128
        assert metadata["original_length"] % 128 == 0

    def test_left_padding_aligned_to_bins(self, test_genome):
        """Test that left padding is aligned to bin boundaries."""
        provider = GenomicRegionProvider(genome_path=test_genome, sequence_length=500, bin_size=128)
        seq, metadata = provider.get_sequence("chr1:0-50", sequence_length=500, bin_size=128)

        # Left padding should be divisible by bin_size
        assert metadata["left_pad"] % 128 == 0

    def test_no_alignment_when_disabled(self, test_genome):
        """Test that alignment can be disabled."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        seq, metadata = provider.get_sequence("chr1:0-50", sequence_length=500, bin_size=128, align_to_bins=False)

        # With align_to_bins=False, sequence length is NOT adjusted
        assert metadata["original_length"] == 50  # Not rounded
        # And padding is just centered, not aligned to bins
        assert seq.shape == (1, 500, 4)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_sequence_at_chromosome_start(self, test_genome):
        """Test extracting sequence at chromosome start."""
        provider = GenomicRegionProvider(genome_path=test_genome, default_padding="genomic")
        seq, metadata = provider.get_sequence("chr1:0-50", sequence_length=200)

        # 75 bp of left flank lie before the chromosome start and become padding.
        assert_onehot_equals(seq, "." * 75 + "A" * 50 + "C" * 50 + "G" * 25)
        assert metadata["original_start"] == 0

    def test_sequence_at_chromosome_end(self, test_genome):
        """Test extracting sequence at chromosome end."""
        provider = GenomicRegionProvider(genome_path=test_genome, default_padding="genomic")
        # chr1 is 200bp total, extract last 50bp
        seq, metadata = provider.get_sequence("chr1:150-200", sequence_length=300)

        # The whole right flank lies past the chromosome end and becomes padding.
        assert_onehot_equals(seq, "A" * 25 + "C" * 50 + "G" * 50 + "T" * 50 + "." * 125)

    def test_sequence_exceeds_chromosome(self, test_genome):
        """Test requesting sequence longer than chromosome."""
        provider = GenomicRegionProvider(genome_path=test_genome, bin_size=128)
        # chr2 is only 100bp, when rounded to 128bp it will exceed 50bp target
        with pytest.raises(ValueError, match="exceeds target length"):
            provider.get_sequence("chr2:0-100", sequence_length=50, bin_size=128)

    def test_small_sequence_large_target(self, test_genome):
        """Test small sequence with large target length."""
        provider = GenomicRegionProvider(
            genome_path=test_genome, sequence_length=300, bin_size=128, default_padding="random"
        )
        # Use random padding to avoid chromosome boundary issues
        seq, metadata = provider.get_sequence("chr1:50-60", sequence_length=300, bin_size=128, padding_type="random")

        # 10bp should be rounded up to 128bp (nearest bin multiple)
        assert metadata["original_length"] == 128
        assert seq.shape == (1, 300, 4)
        assert metadata["padding_mode"] == "random"

    def test_invalid_coordinates(self, test_genome):
        """Test error handling for invalid coordinates."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        # Start > end will result in negative length extraction - pyfaidx will handle this
        seq, metadata = provider.get_sequence("chr1:100-50")
        # This actually works in pyfaidx but returns empty sequence
        assert seq.shape[1] == 0 or metadata["original_length"] <= 0

    def test_negative_coordinates(self, test_genome):
        """Test error handling for negative coordinates."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        with pytest.raises(ValueError):
            provider.get_sequence("chr1:-10-50")


class TestMultipleSequences:
    """Test handling multiple sequences."""

    def test_get_sequences_batch(self, test_genome):
        """Test getting multiple sequences."""
        regions = [
            {"chrom": "chr1", "start": 0, "end": 50},
            {"chrom": "chr1", "start": 50, "end": 100},
            {"chrom": "chr2", "start": 0, "end": 50},
        ]
        provider = GenomicRegionProvider(genome_path=test_genome, regions=regions)
        sequences = provider.get_sequences(batch_size=3)

        assert sequences.shape == (3, 4, 50)

    def test_cycling_regions(self, test_genome):
        """Test that regions cycle when batch_size exceeds available regions."""
        regions = [
            {"chrom": "chr1", "start": 0, "end": 50},
        ]
        provider = GenomicRegionProvider(genome_path=test_genome, regions=regions)
        sequences = provider.get_sequences(batch_size=3)

        # Should cycle the same region 3 times
        assert sequences.shape == (3, 4, 50)
        assert torch.allclose(sequences[0], sequences[1])
        assert torch.allclose(sequences[0], sequences[2])


class TestMetadata:
    """Test metadata generation."""

    def test_metadata_contains_all_fields(self, test_genome):
        """Test that metadata contains all expected fields."""
        provider = GenomicRegionProvider(genome_path=test_genome)
        seq, metadata = provider.get_sequence("chr1:10-60", sequence_length=200)

        required_fields = [
            "original_chrom",
            "original_start",
            "original_end",
            "original_length",
            "left_pad",
            "right_pad",
        ]
        for field in required_fields:
            assert field in metadata

    def test_get_metadata_method(self, test_genome):
        """Test the get_metadata() method."""
        regions = [
            {"chrom": "chr1", "start": 0, "end": 50},
            {"chrom": "chr2", "start": 0, "end": 30},
        ]
        provider = GenomicRegionProvider(genome_path=test_genome, regions=regions, sequence_length=1000, bin_size=128)
        metadata = provider.get_metadata()

        assert metadata["source"] == "genomic"
        assert metadata["genome_path"] == test_genome
        assert metadata["num_regions"] == 2
        assert metadata["sequence_length"] == 1000
        assert metadata["bin_size"] == 128


class TestIntegrationWithEnformer:
    """Test integration scenarios with Enformer-scale parameters."""

    def test_enformer_scale_extraction(self, test_genome):
        """Test extraction with Enformer-scale parameters."""
        provider = GenomicRegionProvider(
            genome_path=test_genome,
            sequence_length=196608,  # Enformer input
            bin_size=128,
            default_padding="random",
        )

        # Extract small region
        seq, metadata = provider.get_sequence("chr1:75-100", sequence_length=196608, bin_size=128)

        assert seq.shape == (1, 196608, 4)
        # 25bp should round to 128bp
        assert metadata["original_length"] == 128
        assert metadata["left_pad"] % 128 == 0

    def test_bin_mapping_calculation(self, test_genome):
        """Test that bin mapping can be calculated from metadata."""
        from regrex.utils.sequence_utils import compute_output_bin_mapping

        provider = GenomicRegionProvider(
            genome_path=test_genome,
            sequence_length=896 * 128,  # Enformer output bins * bin_size
            bin_size=128,
        )

        seq, metadata = provider.get_sequence("chr1:50-150", sequence_length=896 * 128, bin_size=128)

        # Compute bin mapping
        mapping = compute_output_bin_mapping(metadata, bin_size=128, model_output_bins=896, input_length=seq.shape[1])

        assert mapping["design_bins_count"] == 1  # 100bp rounds to 128bp = 1 bin
        assert mapping["bin_size"] == 128
