"""
test pearson correlation function
"""

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr

from enhancerdesigner.training.metrics import (
    pearson_correlation_per_sample_per_celltype,
)


class TestPearsonCorrelation:
    """Test Pearson correlation functions."""

    def test_pearson_correlation_basic(self):
        """Test basic Pearson correlation against scipy."""
        # Single sample, single celltype
        B, L, C = 1, 100, 1
        pred = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0] * 20).reshape(B, L, C)
        target = torch.tensor([2.0, 4.0, 5.0, 4.0, 5.0] * 20).reshape(B, L, C)

        corrs = pearson_correlation_per_sample_per_celltype(pred, target)

        # Compare with scipy
        scipy_corr, _ = pearsonr(pred[0, :, 0].numpy(), target[0, :, 0].numpy())

        assert corrs.shape == (B, C)
        assert pytest.approx(corrs[0, 0].item(), abs=1e-6) == scipy_corr

    def test_pearson_correlation_perfect(self):
        """Test perfect correlation."""
        B, L, C = 2, 10, 1
        pred = torch.arange(L, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).repeat(B, 1, C)
        target = pred.clone()

        corrs = pearson_correlation_per_sample_per_celltype(pred, target)

        assert torch.allclose(corrs, torch.ones(B, C), atol=1e-6)

    def test_pearson_correlation_negative(self):
        """Test negative correlation."""
        B, L, C = 1, 5, 1
        pred = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(B, L, C)
        target = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0]).reshape(B, L, C)

        corrs = pearson_correlation_per_sample_per_celltype(pred, target)

        assert pytest.approx(corrs[0, 0].item(), abs=1e-6) == -1.0

    def test_pearson_correlation_with_mask(self):
        """Test correlation with mask."""
        B, L, C = 1, 5, 1
        pred = torch.tensor([1.0, 2.0, 999.0, 4.0, 5.0]).reshape(B, L, C)
        target = torch.tensor([2.0, 4.0, 999.0, 4.0, 5.0]).reshape(B, L, C)
        mask = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]).reshape(B, L, C)

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask)

        # Compute expected using scipy on masked values
        pred_masked = pred[0, :, 0][mask[0, :, 0].bool()].numpy()
        target_masked = target[0, :, 0][mask[0, :, 0].bool()].numpy()
        scipy_corr, _ = pearsonr(pred_masked, target_masked)

        assert pytest.approx(corrs[0, 0].item(), abs=1e-6) == scipy_corr

    def test_pearson_correlation_zero_std(self):
        """Test when one variable has zero std."""
        B, L, C = 2, 5, 1
        pred = torch.ones(B, L, C)  # No variance
        target = torch.arange(L, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).repeat(B, 1, C)

        corrs = pearson_correlation_per_sample_per_celltype(pred, target)

        assert torch.allclose(corrs, torch.zeros(B, C))

    def test_pearson_correlation_insufficient_samples(self):
        """Test with < 2 samples (all masked)."""
        B, L, C = 1, 5, 1
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)
        mask = torch.zeros(B, L, C)  # All masked

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask)

        assert corrs[0, 0].item() == 0.0


class TestPearsonCorrelationPerSamplePerCelltype:
    """Test vectorized per-sample per-celltype correlation."""

    def test_basic_correlation_no_mask(self):
        """Test basic correlation without mask."""
        torch.manual_seed(42)
        B, L, C = 2, 5, 3
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1  # Highly correlated

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask=None)

        # Check shape
        assert corrs.shape == (B, C)

        # Verify against loop-based calculation
        for b in range(B):
            for c in range(C):
                pred_bc = pred[b, :, c].numpy()
                target_bc = target[b, :, c].numpy()
                expected_corr, _ = pearsonr(pred_bc, target_bc)

                assert pytest.approx(corrs[b, c].item(), abs=1e-5) == expected_corr

    def test_correlation_with_mask(self):
        """Test correlation with mask."""
        torch.manual_seed(42)
        B, L, C = 2, 10, 2
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1

        # Create mask - some positions invalid
        mask = torch.ones(B, L, C)
        mask[0, 5:, 0] = 0  # Mask out last 5 positions for sample 0, celltype 0
        mask[1, :3, 1] = 0  # Mask out first 3 positions for sample 1, celltype 1

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask)

        # Verify against scipy with masking
        for b in range(B):
            for c in range(C):
                mask_bc = mask[b, :, c].bool()
                pred_bc = pred[b, :, c][mask_bc].numpy()
                target_bc = target[b, :, c][mask_bc].numpy()

                if len(pred_bc) >= 2:
                    expected_corr, _ = pearsonr(pred_bc, target_bc)
                    assert pytest.approx(corrs[b, c].item(), abs=1e-5) == expected_corr
                else:
                    assert corrs[b, c].item() == 0.0

    def test_known_correlation_values(self):
        """Test with known correlation values."""
        B, L, C = 1, 6, 3

        # Create data with known correlations
        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)

        # Cell type 0: perfect positive correlation
        pred[0, :, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[0, :, 0] = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])

        # Cell type 1: perfect negative correlation
        pred[0, :, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[0, :, 1] = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

        # Cell type 2: no correlation
        pred[0, :, 2] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        target[0, :, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask=None)

        assert pytest.approx(corrs[0, 0].item(), abs=1e-6) == 1.0
        assert pytest.approx(corrs[0, 1].item(), abs=1e-6) == -1.0
        assert pytest.approx(corrs[0, 2].item(), abs=1e-6) == 0.0

    def test_example(self):
        """Test the exact example from the user's R code."""
        # Example data
        targets = [[0, 0, 1, 2, 10, 0], [0, 1, 2, 5, 0, 1], [0, 0, 0, 0, 1, 0]]
        preds = [[0, 0, 1, 2, 8, 0], [0, 2, 1, 4, 0, 0], [0, 0, 0, 1, 2, 0]]

        # Convert to torch tensors [B=3, L=6, C=1]
        pred = torch.tensor(preds, dtype=torch.float32).unsqueeze(-1)
        target = torch.tensor(targets, dtype=torch.float32).unsqueeze(-1)

        corrs = pearson_correlation_per_sample_per_celltype(pred, target, mask=None)

        # Compute individual correlations using scipy
        individual_corrs = []
        for i in range(3):
            corr, _ = pearsonr(preds[i], targets[i])
            individual_corrs.append(corr)

        # Verify each sample's correlation
        for i in range(3):
            assert pytest.approx(corrs[i, 0].item(), abs=1e-6) == individual_corrs[i]

        # Mean of per-sample correlations
        mean_of_corrs = np.mean(individual_corrs)

        # Overall correlation (flattened)
        overall_corr, _ = pearsonr(np.array(preds).flatten(), np.array(targets).flatten())

        # Our method should give individual correlations, which when averaged give mean_of_corrs
        our_mean = corrs.mean().item()
        assert pytest.approx(our_mean, abs=1e-6) == mean_of_corrs
        assert abs(our_mean - overall_corr) > 0.01  # Should be different

    def test_multiple_celltypes(self):
        """Test with multiple celltypes to verify independence."""
        torch.manual_seed(42)
        B, L, C = 3, 20, 5
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)

        # Make celltype 2 highly correlated for all samples
        target[:, :, 2] = pred[:, :, 2] + torch.randn(B, L) * 0.01

        corrs = pearson_correlation_per_sample_per_celltype(pred, target)

        # Celltype 2 should have higher correlation
        for b in range(B):
            assert corrs[b, 2] > 0.9  # High correlation
            # Other celltypes should have lower correlation on average
            assert corrs[b, 0] < 0.9 or corrs[b, 1] < 0.9
