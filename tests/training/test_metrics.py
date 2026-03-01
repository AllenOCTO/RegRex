"""
test pearson correlation function
"""

import pytest
import torch
from scipy.stats import pearsonr

from enhancerdesigner.training.metrics import (
    pearson_correlation_across_batch,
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


class TestPearsonCorrelationAcrossBatch:
    """Test correlation across batch dimension (for scalar outputs)."""

    def test_scalar_output_basic(self):
        """Test basic case with scalar outputs (L=1)."""
        torch.manual_seed(42)
        B, L, C = 10, 1, 2
        
        # Create predictions and targets with known correlation
        pred = torch.randn(B, L, C)
        target = pred * 2.0 + torch.randn(B, L, C) * 0.1  # Highly correlated
        
        corrs = pearson_correlation_across_batch(pred, target, mask=None)
        
        # Check shape
        assert corrs.shape == (C,)
        
        # Verify against scipy for each celltype
        for c in range(C):
            pred_c = pred[:, 0, c].numpy()
            target_c = target[:, 0, c].numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_known_correlation_values_across_batch(self):
        """Test with known correlation values."""
        B, L, C = 6, 1, 3
        
        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)
        
        # Celltype 0: perfect positive correlation across samples
        pred[:, 0, 0] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[:, 0, 0] = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        
        # Celltype 1: perfect negative correlation across samples
        pred[:, 0, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        target[:, 0, 1] = torch.tensor([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
        
        # Celltype 2: no correlation (constant predictions)
        pred[:, 0, 2] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        target[:, 0, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        
        corrs = pearson_correlation_across_batch(pred, target, mask=None)
        
        assert pytest.approx(corrs[0].item(), abs=1e-6) == 1.0
        assert pytest.approx(corrs[1].item(), abs=1e-6) == -1.0
        assert pytest.approx(corrs[2].item(), abs=1e-6) == 0.0

    def test_multi_bin_aggregation(self):
        """Test that it works with multi-bin outputs too (aggregates across B*L)."""
        torch.manual_seed(42)
        B, L, C = 5, 3, 2
        
        pred = torch.randn(B, L, C)
        target = pred * 1.5 + torch.randn(B, L, C) * 0.2
        
        corrs = pearson_correlation_across_batch(pred, target, mask=None)
        
        # Check shape
        assert corrs.shape == (C,)
        
        # Verify: should flatten B*L and compute correlation
        for c in range(C):
            pred_c = pred[:, :, c].flatten().numpy()
            target_c = target[:, :, c].flatten().numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_with_mask(self):
        """Test correlation with masking."""
        torch.manual_seed(42)
        B, L, C = 8, 1, 2
        
        pred = torch.randn(B, L, C)
        target = pred * 2.0 + torch.randn(B, L, C) * 0.1
        
        # Create mask - mask out some samples
        mask = torch.ones(B, L, C)
        mask[0:2, :, 0] = 0  # Mask out first 2 samples for celltype 0
        mask[5:7, :, 1] = 0  # Mask out samples 5-6 for celltype 1
        
        corrs = pearson_correlation_across_batch(pred, target, mask)
        
        # Verify against scipy with masking
        for c in range(C):
            mask_c = mask[:, :, c].flatten().bool()
            pred_c = pred[:, :, c].flatten()[mask_c].numpy()
            target_c = target[:, :, c].flatten()[mask_c].numpy()
            expected_corr, _ = pearsonr(pred_c, target_c)
            assert pytest.approx(corrs[c].item(), abs=1e-5) == expected_corr

    def test_insufficient_samples(self):
        """Test with insufficient samples (< 2) returns 0."""
        B, L, C = 1, 1, 2
        
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)
        
        corrs = pearson_correlation_across_batch(pred, target, mask=None)
        
        # Should return 0 for all celltypes (not enough samples)
        assert corrs[0].item() == 0.0
        assert corrs[1].item() == 0.0
