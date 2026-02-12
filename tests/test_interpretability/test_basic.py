"""
Basic tests for interpretability module.

Tests the minimal attribution and marginalization functionality.
"""

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.interpretability import deep_lift_shap, marginalize


class SimpleModel(nn.Module):
    """Simple CNN model for testing."""
    
    def __init__(self, seq_len=100, n_outputs=10):
        super().__init__()
        self.conv = nn.Conv1d(4, 16, kernel_size=15, padding=7)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, n_outputs)
    
    def forward(self, x):
        # x: (batch, 4, length)
        x = self.conv(x)
        x = torch.relu(x)
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        return x


@pytest.fixture
def model():
    """Create test model."""
    model = SimpleModel(seq_len=100, n_outputs=10)
    model.eval()
    return model


@pytest.fixture
def sequences():
    """Create test sequences."""
    # Create 2 sequences of length 100
    X = torch.zeros(2, 4, 100)
    for i in range(100):
        X[0, i % 4, i] = 1
        X[1, (i + 1) % 4, i] = 1
    return X


def test_deep_lift_shap_basic(model, sequences):
    """Test basic DeepLIFT/SHAP functionality."""
    attr = deep_lift_shap(
        model, 
        sequences, 
        target=0, 
        n_shuffles=2,
        random_state=42,
        device='cpu'
    )
    
    # Check shape
    assert attr.shape == sequences.shape
    
    # Check no NaNs
    assert not torch.isnan(attr).any()
    
    # Check that attributions are finite
    assert torch.isfinite(attr).all()


def test_deep_lift_shap_reproducible(model, sequences):
    """Test that results are reproducible with same seed."""
    attr1 = deep_lift_shap(
        model, sequences, target=0, n_shuffles=2, random_state=42, device='cpu'
    )
    attr2 = deep_lift_shap(
        model, sequences, target=0, n_shuffles=2, random_state=42, device='cpu'
    )
    
    assert torch.allclose(attr1, attr2)


def test_marginalize_basic(model, sequences):
    """Test basic marginalization functionality."""
    motif = "ACGT"
    
    y_before, y_after = marginalize(
        model, sequences, motif, device='cpu', batch_size=2
    )
    
    # Check shapes - should have position dimension
    assert y_before.shape[0] == sequences.shape[0]  # batch
    assert y_after.shape[0] == sequences.shape[0]   # batch
    
    # Check no NaNs
    assert not torch.isnan(y_before).any()
    assert not torch.isnan(y_after).any()


def test_marginalize_with_position(model, sequences):
    """Test marginalization at specific position."""
    motif = "ACGT"
    
    y_before, y_after = marginalize(
        model, sequences, motif, start=10, device='cpu'
    )
    
    # Should still work with position specified
    assert y_before.shape[0] == sequences.shape[0]
    assert not torch.isnan(y_before).any()


def test_multiple_targets(model, sequences):
    """Test attribution for different targets."""
    # Test different output indices
    attr0 = deep_lift_shap(model, sequences, target=0, n_shuffles=2, device='cpu')
    attr5 = deep_lift_shap(model, sequences, target=5, n_shuffles=2, device='cpu')
    
    # Both should have correct shape
    assert attr0.shape == sequences.shape
    assert attr5.shape == sequences.shape
    
    # Both should be finite
    assert torch.isfinite(attr0).all()
    assert torch.isfinite(attr5).all()
