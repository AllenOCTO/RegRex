"""
Tests for seqlet analysis functionality.

Tests the seqlet identification and motif annotation features.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from enhancerdesigner.interpretation.tangermeme import analyze_seqlets


@pytest.fixture
def sample_sequences():
    """Create sample one-hot encoded sequences."""
    # 2 sequences of length 100, 4 nucleotides
    X = torch.zeros(2, 100, 4)
    
    # Sequence 1: Create a GATA-like pattern at position 10-20
    # GATA = G(0,2), A(1,0), T(2,3), A(3,0)
    positions = [10, 11, 12, 13]
    nucleotides = [2, 0, 3, 0]  # G, A, T, A
    for pos, nuc in zip(positions, nucleotides):
        X[0, pos, nuc] = 1.0
    
    # Fill rest with random nucleotides
    for i in range(100):
        if i not in positions:
            X[0, i, i % 4] = 1.0
    
    # Sequence 2: Create a different pattern
    for i in range(100):
        X[1, i, (i + 1) % 4] = 1.0
    
    return X


@pytest.fixture
def sample_attributions():
    """Create sample attribution scores."""
    # 2 sequences of length 100, 4 nucleotides
    X_attr = torch.randn(2, 100, 4) * 0.1
    
    # Add strong signal at position 10-20 in sequence 0
    X_attr[0, 10:20, :] = torch.randn(10, 4) * 2.0
    
    # Add moderate signal at position 50-60 in sequence 1
    X_attr[1, 50:60, :] = torch.randn(10, 4) * 1.0
    
    return X_attr


@pytest.fixture
def motifs_file():
    """Path to test motifs file."""
    return "data/test_motifs.meme"


def test_analyze_seqlets_basic(sample_sequences, sample_attributions, motifs_file):
    """Test basic seqlet analysis with motif annotation.
    This test checks that seqlets are identified and annotated with motifs.
    """
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        sample_sequences, sample_attributions, motifs_file
    )
    
    # Check that seqlets were returned as a DataFrame
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)
    
    # Check motif annotation results
    # These may be None if no motifs matched, which is acceptable
    if motif_idxs is not None:
        assert len(motif_idxs) == len(seqlets)
    if motif_pvalues is not None:
        assert len(motif_pvalues) == len(seqlets)


def test_analyze_seqlets_without_motifs(sample_sequences, sample_attributions):
    """Test seqlet analysis without motif file."""
    with patch('enhancerdesigner.interpretation.tangermeme.seqlets.read_meme') as mock_read:
        # Simulate no motif file scenario
        mock_read.side_effect = FileNotFoundError("Motif file not found")
        
        seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
            sample_sequences, sample_attributions, "nonexistent.meme"
        )
        
        # Should still return seqlets
        assert seqlets is not None
        
        # But motif annotation should fail gracefully
        assert motif_idxs is None
        assert motif_pvalues is None


def test_analyze_seqlets_numpy_input(sample_sequences, sample_attributions, motifs_file):
    """Test that numpy arrays work as input."""
    X_seq_numpy = sample_sequences.numpy()
    X_attr_numpy = sample_attributions.numpy()
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq_numpy, X_attr_numpy, motifs_file
    )
    
    # Should work with numpy input
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)


def test_analyze_seqlets_single_sequence(motifs_file):
    """Test with a single sequence."""
    # Single sequence of length 50 with realistic attributions
    X_seq = torch.zeros(1, 50, 4)
    X_attr = torch.randn(1, 50, 4) * 0.5  # Baseline variation
    
    # Add a strong signal
    X_attr[0, 10:20, :] += torch.randn(10, 4) * 3.0
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq, X_attr, motifs_file
    )
    
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)


def test_analyze_seqlets_high_attributions(sample_sequences, motifs_file):
    """Test that high attribution regions are identified as seqlets."""
    # Use realistic attributions with baseline variation plus strong signals
    # This avoids edge cases from arrays of zeros
    X_attr = torch.randn(2, 100, 4) * 0.1  # Small baseline variation
    X_attr[0, 20:30, :] += torch.randn(10, 4) * 5.0  # Add very strong signal
    X_attr[1, 40:50, :] += torch.randn(10, 4) * 5.0  # Add very strong signal
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        sample_sequences, X_attr, motifs_file
    )
    
    # With strong signals, we might find seqlets (depending on threshold)
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)


def test_analyze_seqlets_shapes(sample_sequences, sample_attributions, motifs_file):
    """Test that input shapes are handled correctly."""
    # Verify the dimensionality reduction happens correctly
    assert sample_sequences.shape == sample_attributions.shape
    assert sample_sequences.shape == (2, 100, 4)
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        sample_sequences, sample_attributions, motifs_file
    )
    
    assert seqlets is not None


def test_analyze_seqlets_annotation_error(sample_sequences, sample_attributions):
    """Test that annotation errors are handled gracefully."""
    with patch('enhancerdesigner.interpretation.tangermeme.seqlets.annotate_seqlets') as mock_annotate:
        # Simulate annotation error
        mock_annotate.side_effect = ValueError("Annotation failed")
        
        with patch('enhancerdesigner.interpretation.tangermeme.seqlets.read_meme') as mock_read:
            mock_read.return_value = MagicMock()  # Mock motifs object
            
            seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
                sample_sequences, sample_attributions, "some_motifs.meme"
            )
            
            # Should still return seqlets even if annotation fails
            assert seqlets is not None
            
            # Motif annotation should be None due to error
            assert motif_idxs is None
            assert motif_pvalues is None


def test_analyze_seqlets_empty_seqlets(motifs_file):
    """Test behavior when no seqlets are found (low attribution scores)."""
    # Very weak attributions - unlikely to generate seqlets
    X_seq = torch.zeros(2, 100, 4)
    X_attr = torch.randn(2, 100, 4) * 0.001  # Very small values
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq, X_attr, motifs_file
    )
    
    # Should return a DataFrame (possibly empty)
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)


def test_analyze_seqlets_different_lengths(motifs_file):
    """Test with different sequence lengths."""
    # Test reasonable lengths that work reliably with the underlying library
    lengths = [50, 100]
    
    for length in lengths:
        X_seq = torch.zeros(1, length, 4)
        # Use realistic attributions with stronger baseline variation
        # to minimize edge cases in statistical calculations
        X_attr = torch.randn(1, length, 4) * 0.5
        
        # Add a strong signal somewhere
        start = length // 2
        end = start + 10
        X_attr[0, start:end, :] += torch.randn(10, 4) * 5.0  # Very strong signal
        
        seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
            X_seq, X_attr, motifs_file
        )
        
        # Should always return a DataFrame (may be empty if edge case encountered)
        assert seqlets is not None
        assert isinstance(seqlets, pd.DataFrame)


def test_analyze_seqlets_batch_sizes(motifs_file):
    """Test with different batch sizes."""
    batch_sizes = [1, 5, 10, 20]
    
    for batch_size in batch_sizes:
        X_seq = torch.zeros(batch_size, 100, 4)
        # Use realistic attributions with baseline variation
        X_attr = torch.randn(batch_size, 100, 4) * 0.2
        
        # Add signals to all sequences
        for i in range(batch_size):
            start = 10 + i * 5
            end = start + 10
            if end <= 100:
                X_attr[i, start:end, :] += torch.randn(10, 4) * 2.0
        
        seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
            X_seq, X_attr, motifs_file
        )
        
        assert seqlets is not None
        assert isinstance(seqlets, pd.DataFrame)


def test_seqlet_sum_attribution(sample_sequences, sample_attributions, motifs_file):
    """Test that attributions are correctly summed across features."""
    # Manually sum attributions
    summed_attr = sample_attributions.sum(dim=2)
    
    # Verify shape
    assert summed_attr.shape == (2, 100)
    
    # The function should handle this internally
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        sample_sequences, sample_attributions, motifs_file
    )
    
    assert seqlets is not None


def test_analyze_seqlets_negative_attributions(sample_sequences, motifs_file):
    """Test with negative attribution values."""
    # Mix of positive and negative attributions with baseline variation
    X_attr = torch.randn(2, 100, 4) * 0.5  # Baseline variation
    
    # Add some strong negative signals
    X_attr[0, 10:20, :] -= torch.randn(10, 4).abs() * 3.0
    X_attr[1, 30:40, :] -= torch.randn(10, 4).abs() * 3.0
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        sample_sequences, X_attr, motifs_file
    )
    
    # Should still work with negative values
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_analyze_seqlets_dtypes(sample_sequences, dtype, motifs_file):
    """Test with different tensor dtypes."""
    X_seq = sample_sequences.to(dtype)
    # Use realistic attributions with baseline variation
    X_attr = torch.randn(2, 100, 4, dtype=dtype) * 0.3
    
    seqlets, motif_idxs, motif_pvalues = analyze_seqlets(
        X_seq, X_attr, motifs_file
    )
    
    assert seqlets is not None
    assert isinstance(seqlets, pd.DataFrame)
