"""Tests for synthetic sequence generation."""

import torch

from enhancerdesigner.data.synthetic import (
    generate_synthetic_sequence,
    generate_synthetic_sequences_batch,
    load_synthetic_sequences,
)


class TestSyntheticSequenceGeneration:
    """Test synthetic sequence generation with motif embedding."""

    def test_basic_generation(self):
        """Test basic random sequence generation."""
        seq = generate_synthetic_sequence(length=1000, random_seed=42)

        assert len(seq) == 1000
        assert all(base in "ACGT" for base in seq)

    def test_motif_embedding(self):
        """Test that motifs are correctly embedded at specified positions."""
        motifs = {"GATAA": [100, 500], "CACGTG": [300]}

        seq = generate_synthetic_sequence(length=1000, motifs=motifs, random_seed=42)

        # Check that motifs appear at correct positions
        assert seq[100:105] == "GATAA"
        assert seq[500:505] == "GATAA"
        assert seq[300:306] == "CACGTG"

    def test_uniform_background(self):
        """Test uniform background generation."""
        seq = generate_synthetic_sequence(length=100, background="uniform", random_seed=42)

        # Should follow ACGT pattern
        expected_pattern = "ACGT" * 25
        assert seq == expected_pattern

    def test_motif_embedding_with_uniform_background(self):
        """Test motif embedding on uniform background."""
        motifs = {"GATAA": [10]}

        seq = generate_synthetic_sequence(length=50, motifs=motifs, background="uniform", random_seed=42)

        assert seq[10:15] == "GATAA"
        # Rest should follow pattern (where not overwritten by motif)
        assert seq[0:10] == "ACGTACGTAC"

    def test_motif_boundary_check(self):
        """Test that motifs extending beyond sequence are skipped."""
        motifs = {"GATAA": [996]}  # Would extend to position 1001

        seq = generate_synthetic_sequence(length=1000, motifs=motifs, random_seed=42)

        # Motif should not be embedded (too close to end)
        # Sequence should still be random
        assert len(seq) == 1000

    def test_reproducibility(self):
        """Test that same seed produces same sequence."""
        seq1 = generate_synthetic_sequence(length=500, random_seed=42)
        seq2 = generate_synthetic_sequence(length=500, random_seed=42)

        assert seq1 == seq2

    def test_different_seeds(self):
        """Test that different seeds produce different sequences."""
        seq1 = generate_synthetic_sequence(length=500, random_seed=42)
        seq2 = generate_synthetic_sequence(length=500, random_seed=43)

        assert seq1 != seq2


class TestBatchGeneration:
    """Test batch synthetic sequence generation."""

    def test_batch_shape(self):
        """Test that batch has correct shape."""
        batch = generate_synthetic_sequences_batch(batch_size=8, length=1000, random_seed=42, channels_first=True)

        assert batch.shape == (8, 4, 1000)
        assert isinstance(batch, torch.Tensor)

    def test_batch_channels_last(self):
        """Test batch with channels_last format."""
        batch = generate_synthetic_sequences_batch(batch_size=8, length=1000, random_seed=42, channels_first=False)

        assert batch.shape == (8, 1000, 4)

    def test_batch_with_motifs(self):
        """Test that all sequences in batch have motifs at same positions."""
        motifs = {"GATAA": [100]}

        batch = generate_synthetic_sequences_batch(
            batch_size=4, length=500, motifs=motifs, random_seed=42, channels_first=True
        )

        # Convert back to sequences and check motif
        for i in range(4):
            # Check that position 100-105 has high probability for GATAA
            # In one-hot: A=[1,0,0,0], C=[0,1,0,0], G=[0,0,1,0], T=[0,0,0,1]
            # GATAA = G(2), A(0), T(3), A(0), A(0)
            assert batch[i, 2, 100].item() == 1  # G
            assert batch[i, 0, 101].item() == 1  # A
            assert batch[i, 3, 102].item() == 1  # T
            assert batch[i, 0, 103].item() == 1  # A
            assert batch[i, 0, 104].item() == 1  # A


class TestLoadSyntheticSequences:
    """Test the convenience loading function."""

    def test_load_basic(self):
        """Test basic loading without motifs."""
        sequences, seq_strs = load_synthetic_sequences(n_sequences=5, length=1000, random_seed=42)

        assert sequences.shape == (5, 4, 1000)
        assert len(seq_strs) == 5
        assert all(len(s) == 1000 for s in seq_strs)

    def test_load_with_motifs(self):
        """Test loading with motif config."""
        motif_config = {"motifs": {"GATAA": [100], "CACGTG": [300]}}

        sequences, seq_strs = load_synthetic_sequences(
            n_sequences=3, length=1000, motif_config=motif_config, random_seed=42
        )

        # Check that all sequences have the motifs
        for seq_str in seq_strs:
            assert seq_str[100:105] == "GATAA"
            assert seq_str[300:306] == "CACGTG"

    def test_consistency_between_formats(self):
        """Test that tensor and string representations are consistent."""
        sequences, seq_strs = load_synthetic_sequences(n_sequences=2, length=500, random_seed=42)

        # Convert first sequence back and compare
        # One-hot to sequence: argmax over channel dimension
        # A=0, C=1, G=2, T=3
        indices = sequences[0].argmax(dim=0).numpy()
        bases = "ACGT"
        reconstructed = "".join(bases[i] for i in indices)

        assert reconstructed == seq_strs[0]
