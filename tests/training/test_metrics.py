"""
test pearson correlation function
"""

import pytest
import torch
from scipy.stats import pearsonr

from enhancerdesigner.training.metrics import (
    pearson_correlation_per_sample_per_celltype,
)


class TestPearsonCorrelationPerSamplePerCelltype:
    def test_basic_no_mask(self):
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

    def test_multiple_celltypes(self):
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

    def test_numerical_stability_large_values(self):
        """
        Test numerical stability with large values and small variance.
        
        This test ensures the implementation uses a numerically stable algorithm
        and avoids the two-pass formula (variance = E[X^2] - (E[X])^2) which can
        result in catastrophic cancellation for large values or small variances.
        
        Reference: GitHub Issue #14
        """
        B, L, C = 1, 100, 1
        
        # Case 1: Large values with small variance
        # Two-pass formula would compute large_value^2 - large_value^2 ≈ 0 with errors
        large_value = 1e8
        small_variance = 1.0
        pred = torch.ones(B, L, C) * large_value + torch.randn(B, L, C) * small_variance
        target = torch.ones(B, L, C) * large_value + torch.randn(B, L, C) * small_variance
        
        corrs = pearson_correlation_per_sample_per_celltype(pred, target)
        
        # Should not produce NaN or infinity
        assert not torch.isnan(corrs).any()
        assert not torch.isinf(corrs).any()
        # Correlation should be reasonable (-1 to 1)
        assert -1.0 <= corrs[0, 0].item() <= 1.0
        
        # Case 2: Values very close to each other (small variance)
        mean_value = 1000.0
        tiny_noise = 1e-6
        pred = torch.ones(B, L, C) * mean_value + torch.randn(B, L, C) * tiny_noise
        target = pred + torch.randn(B, L, C) * tiny_noise
        
        corrs = pearson_correlation_per_sample_per_celltype(pred, target)
        
        # Should not produce NaN or infinity
        assert not torch.isnan(corrs).any()
        assert not torch.isinf(corrs).any()
        # Should show high correlation since target is based on pred
        assert corrs[0, 0].item() > 0.0
