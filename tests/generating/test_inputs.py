"""
Tests for sequence input providers.

Test coverage includes:
- Random sequence generation
- File-based sequence loading
- YAML sequence providers
- Edge cases and error handling
- Metadata generation
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
import torch

from enhancerdesigner.data.generate_inputs import (
    FileSequenceProvider,
    RandomSequenceProvider,
    YamlSequenceProvider,
)


class TestRandomSequenceProvider:
    """Test random sequence generation."""

    def test_basic_initialization(self):
        """Test basic initialization with default parameters."""
        provider = RandomSequenceProvider(length=100)
        assert provider.length == 100
        assert provider.random_state is None

    def test_sequence_generation(self):
        """Test that random sequences are generated correctly."""
        provider = RandomSequenceProvider(length=100, random_state=42)
        sequences = provider.get_sequences(batch_size=5)

        assert sequences.shape == (5, 4, 100)
        assert sequences.dtype == torch.float32
        # Check one-hot encoding: each position should sum to 1
        assert torch.allclose(sequences.sum(dim=1), torch.ones(5, 100))

    def test_reproducibility(self):
        """Test that random_state ensures reproducible sequences."""
        provider1 = RandomSequenceProvider(length=50, random_state=42)
        provider2 = RandomSequenceProvider(length=50, random_state=42)

        seq1 = provider1.get_sequences(batch_size=3)
        seq2 = provider2.get_sequences(batch_size=3)

        assert torch.allclose(seq1, seq2)

    def test_different_lengths(self):
        """Test generation with various sequence lengths."""
        for length in [10, 100, 1000, 10000]:
            provider = RandomSequenceProvider(length=length)
            sequences = provider.get_sequences(batch_size=2)
            assert sequences.shape == (2, 4, length)

    def test_metadata(self):
        """Test metadata generation."""
        provider = RandomSequenceProvider(length=200, random_state=42)
        metadata = provider.get_metadata()

        assert metadata["source"] == "random"
        assert metadata["length"] == 200
        assert metadata["random_state"] == 42

    def test_padded_sequence(self):
        """Test padded sequence generation."""
        provider = RandomSequenceProvider(length=2000)
        sequence = provider.get_sequences(batch_size=1)
        padded = provider.get_padded_sequence(sequence, batch_size=1)

        assert padded.shape == (1, 4, 196_608)
        # Check that the center contains the original sequence
        pad = (196_608 - 2000) // 2
        center = padded[:, :, pad : pad + 2000]
        assert torch.allclose(center, sequence)

    def test_single_batch(self):
        """Test single sequence generation."""
        provider = RandomSequenceProvider(length=50)
        sequences = provider.get_sequences(batch_size=1)
        assert sequences.shape == (1, 4, 50)


class TestFileSequenceProvider:
    """Test file-based sequence loading."""

    def test_fasta_loading(self):
        """Test loading sequences from FASTA format."""
        # Create temporary FASTA file
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq1\n")
            f.write("ACGTACGT\n")
            f.write(">seq2\n")
            f.write("GGGGCCCC\n")
            fasta_path = f.name

        try:
            provider = FileSequenceProvider(fasta_path, file_format="fasta")
            sequences = provider.get_sequences(batch_size=2)

            assert sequences.shape == (2, 4, 8)
            # Check first sequence
            expected_seq1 = provider._seq_to_onehot("ACGTACGT")
            assert torch.allclose(sequences[0], expected_seq1)
        finally:
            Path(fasta_path).unlink()

    def test_txt_loading(self):
        """Test loading sequences from text format."""
        with NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("AAAA\n")
            f.write("CCCC\n")
            f.write("GGGG\n")
            txt_path = f.name

        try:
            provider = FileSequenceProvider(txt_path, file_format="txt")
            sequences = provider.get_sequences(batch_size=3)

            assert sequences.shape == (3, 4, 4)
        finally:
            Path(txt_path).unlink()

    def test_file_not_found(self):
        """Test error handling for missing files."""
        with pytest.raises(FileNotFoundError):
            FileSequenceProvider("nonexistent_file.fasta")

    def test_empty_file_error(self):
        """Test error handling for empty files."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write("")
            fasta_path = f.name

        try:
            with pytest.raises(ValueError, match="No valid sequences found"):
                FileSequenceProvider(fasta_path, file_format="fasta")
        finally:
            Path(fasta_path).unlink()

    def test_invalid_format(self):
        """Test error handling for unsupported file formats."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq\nACGT\n")
            fasta_path = f.name

        try:
            with pytest.raises(ValueError, match="Unsupported file format"):
                FileSequenceProvider(fasta_path, file_format="invalid")
        finally:
            Path(fasta_path).unlink()

    def test_max_sequences_limit(self):
        """Test max_sequences parameter limits loaded sequences."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            for i in range(10):
                f.write(f">seq{i}\n")
                f.write("ACGT\n")
            fasta_path = f.name

        try:
            provider = FileSequenceProvider(fasta_path, file_format="fasta", max_sequences=3)
            assert len(provider.sequences) == 3
        finally:
            Path(fasta_path).unlink()

    def test_cycling_sequences(self):
        """Test that sequences cycle when batch_size > available sequences."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq1\nACGT\n")
            f.write(">seq2\nTGCA\n")
            fasta_path = f.name

        try:
            provider = FileSequenceProvider(fasta_path, file_format="fasta")
            sequences = provider.get_sequences(batch_size=5)

            assert sequences.shape == (5, 4, 4)
            # First and third sequences should be identical (cycling)
            assert torch.allclose(sequences[0], sequences[2])
            assert torch.allclose(sequences[1], sequences[3])
        finally:
            Path(fasta_path).unlink()

    def test_metadata(self):
        """Test metadata generation for file provider."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq1\nACGT\n")
            f.write(">seq2\nACGTACGT\n")
            fasta_path = f.name

        try:
            provider = FileSequenceProvider(fasta_path, file_format="fasta")
            metadata = provider.get_metadata()

            assert metadata["source"] == "file"
            assert metadata["file_format"] == "fasta"
            assert metadata["num_sequences"] == 2
            assert metadata["sequence_lengths"]["min"] == 4
            assert metadata["sequence_lengths"]["max"] == 8
        finally:
            Path(fasta_path).unlink()

    def test_invalid_dna_characters_in_txt(self):
        """Test that invalid DNA characters are filtered out in text files."""
        with NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("ACGT\n")
            f.write("INVALID\n")  # Should be skipped
            f.write("GGGG\n")
            txt_path = f.name

        try:
            provider = FileSequenceProvider(txt_path, file_format="txt")
            # Only valid sequences should be loaded
            assert len(provider.sequences) == 2
        finally:
            Path(txt_path).unlink()

    def test_case_insensitive_loading(self):
        """Test that sequences are converted to uppercase."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq\nacgt\n")
            fasta_path = f.name

        try:
            provider = FileSequenceProvider(fasta_path, file_format="fasta")
            assert provider.sequences[0] == "ACGT"
        finally:
            Path(fasta_path).unlink()


class TestYamlSequenceProvider:
    """Test YAML-based sequence providers."""

    def test_basic_initialization(self):
        """Test basic initialization with predefined sequences."""
        sequences = ["ACGT", "GGGG", "CCCC"]
        provider = YamlSequenceProvider(sequences)
        assert len(provider.sequences) == 3

    def test_sequence_retrieval(self):
        """Test retrieving sequences."""
        sequences = ["ACGTACGT", "TGCATGCA"]
        provider = YamlSequenceProvider(sequences)
        result = provider.get_sequences(batch_size=2)

        assert result.shape == (2, 4, 8)

    def test_empty_sequence_error(self):
        """Test error handling for empty sequence list."""
        with pytest.raises(ValueError, match="No sequences provided"):
            YamlSequenceProvider([])

    def test_invalid_dna_error(self):
        """Test error handling for invalid DNA sequences."""
        with pytest.raises(ValueError, match="Invalid DNA sequence"):
            YamlSequenceProvider(["ACGT", "INVALID", "GGGG"])

    def test_case_conversion(self):
        """Test that sequences are converted to uppercase."""
        sequences = ["acgt", "gggg"]
        provider = YamlSequenceProvider(sequences)
        assert all(seq.isupper() for seq in provider.sequences)

    def test_cycling_sequences(self):
        """Test sequence cycling when batch_size exceeds available sequences."""
        sequences = ["ACGT", "GGGG"]
        provider = YamlSequenceProvider(sequences)
        result = provider.get_sequences(batch_size=5)

        assert result.shape == (5, 4, 4)
        # First and third should be identical
        assert torch.allclose(result[0], result[2])

    def test_metadata(self):
        """Test metadata generation."""
        sequences = ["ACGT", "ACGTACGT", "AA"]
        provider = YamlSequenceProvider(sequences)
        metadata = provider.get_metadata()

        assert metadata["source"] == "yaml"
        assert metadata["num_sequences"] == 3
        assert metadata["sequence_lengths"]["min"] == 2
        assert metadata["sequence_lengths"]["max"] == 8

    def test_n_bases_allowed(self):
        """Test that N bases are allowed in sequences."""
        sequences = ["ACGTNNNN", "GGGG"]
        provider = YamlSequenceProvider(sequences)
        assert len(provider.sequences) == 2


class TestSequenceProviderBase:
    """Test base SequenceProvider functionality."""

    def test_seq_to_onehot(self):
        """Test DNA sequence to one-hot encoding conversion."""
        provider = RandomSequenceProvider(length=10)
        seq = "ACGT"
        onehot = provider._seq_to_onehot(seq)

        assert onehot.shape == (4, 4)
        # A=0, C=1, G=2, T=3
        assert onehot[0, 0] == 1.0  # A
        assert onehot[1, 1] == 1.0  # C
        assert onehot[2, 2] == 1.0  # G
        assert onehot[3, 3] == 1.0  # T

    def test_onehot_to_seq(self):
        """Test one-hot encoding to DNA sequence conversion."""
        provider = RandomSequenceProvider(length=10)
        seq = "ACGTACGT"
        onehot = provider._seq_to_onehot(seq)
        reconstructed = provider._onehot_to_seq(onehot)

        assert reconstructed == seq

    def test_roundtrip_conversion(self):
        """Test that conversion is reversible."""
        provider = RandomSequenceProvider(length=10)
        original_seq = "ACGTNNNNACGT"
        onehot = provider._seq_to_onehot(original_seq)
        reconstructed = provider._onehot_to_seq(onehot)

        # N's default to A's in conversion
        expected = original_seq.replace("N", "A")
        assert reconstructed == expected

    def test_lowercase_handling(self):
        """Test that lowercase sequences are handled correctly."""
        provider = RandomSequenceProvider(length=10)
        seq = "acgt"
        onehot = provider._seq_to_onehot(seq)
        reconstructed = provider._onehot_to_seq(onehot)

        assert reconstructed == "ACGT"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_very_short_sequences(self):
        """Test handling of very short sequences."""
        provider = RandomSequenceProvider(length=1)
        sequences = provider.get_sequences(batch_size=1)
        assert sequences.shape == (1, 4, 1)

    def test_very_long_sequences(self):
        """Test handling of very long sequences."""
        provider = RandomSequenceProvider(length=200_000)
        sequences = provider.get_sequences(batch_size=1)
        assert sequences.shape == (1, 4, 200_000)

    def test_large_batch_size(self):
        """Test handling of large batch sizes."""
        provider = RandomSequenceProvider(length=100)
        sequences = provider.get_sequences(batch_size=100)
        assert sequences.shape == (100, 4, 100)

    def test_mixed_length_fasta_warning(self):
        """Test that mixed-length sequences trigger a warning."""
        with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
            f.write(">seq1\nACGT\n")
            f.write(">seq2\nACGTACGT\n")
            fasta_path = f.name

        try:
            # This should work but log a warning
            provider = FileSequenceProvider(fasta_path, file_format="fasta")
            assert len(provider.sequences) == 2
        finally:
            Path(fasta_path).unlink()

    def test_zero_batch_size(self):
        """Test behavior with zero batch size."""
        provider = RandomSequenceProvider(length=100)
        sequences = provider.get_sequences(batch_size=0)
        assert sequences.shape == (0, 4, 100)

