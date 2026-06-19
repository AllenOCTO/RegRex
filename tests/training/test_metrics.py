"""
test pearson correlation function and torchmetrics wrappers
"""

import pytest
import torch
from scipy.stats import pearsonr

from enhancerdesigner.training.metrics import (
    ConcordanceCorrelationCoefficient,
    MaskedCosineSimilarity,
    MaskedMeanAbsoluteError,
    MaskedMeanSquaredError,
    PearsonCorrAcrossBatchPerTarget,
    PearsonCorrAcrossTargetsPerSequence,
    PearsonCorrMeanAcrossBatchPerTarget,
    PearsonCorrMeanPerTarget,
    PearsonCorrPerSequencePerTarget,
    ZeroPenaltyMetric,
    pearson_correlation_across_batch,
    pearson_correlation_per_sequence_per_target,
)


class TestPearsonCorrelationPerSamplePerCelltype:
    def test_basic_no_mask(self):
        torch.manual_seed(42)
        B, L, C = 2, 5, 3
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1  # Highly correlated

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask=None)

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

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask)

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

        corrs = pearson_correlation_per_sequence_per_target(pred, target, mask=None)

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

        corrs = pearson_correlation_per_sequence_per_target(pred, target)

        # Celltype 2 should have higher correlation
        for b in range(B):
            assert corrs[b, 2] > 0.9  # High correlation
            # Other celltypes should have lower correlation on average
            assert corrs[b, 0] < 0.9 or corrs[b, 1] < 0.9


# ---------------------------------------------------------------------------
# TorchMetrics wrapper tests
# ---------------------------------------------------------------------------


class TestPearsonCorrMeanPerTarget:
    """PearsonCorrMeanPerTarget — scalar train metric for multi-bin models."""

    def test_output_is_scalar(self):
        metric = PearsonCorrMeanPerTarget()
        B, L, C = 3, 10, 4
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1
        metric.update(pred, target)
        result = metric.compute()
        assert result.ndim == 0

    def test_accumulates_across_batches(self):
        torch.manual_seed(0)
        metric = PearsonCorrMeanPerTarget()
        for _ in range(3):
            pred = torch.randn(4, 8, 5)
            target = pred + torch.randn(4, 8, 5) * 0.1
            metric.update(pred, target)
        result = metric.compute()
        assert 0.0 < result.item() <= 1.0

    def test_reset_clears_state(self):
        metric = PearsonCorrMeanPerTarget()
        pred = torch.randn(2, 5, 3)
        target = pred + 0.1
        metric.update(pred, target)
        metric.reset()
        assert metric.count.item() == 0

    def test_log_key_attribute(self):
        assert PearsonCorrMeanPerTarget.log_key == "corr"
        assert PearsonCorrMeanPerTarget.is_per_target is False


class TestPearsonCorrPerSequencePerTarget:
    """PearsonCorrPerSequencePerTarget — per-target val metric for multi-bin models."""

    def test_output_shape(self):
        metric = PearsonCorrPerSequencePerTarget()
        B, L, C = 4, 20, 6
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.05
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (C,)

    def test_high_correlation_detected(self):
        torch.manual_seed(1)
        metric = PearsonCorrPerSequencePerTarget()
        B, L, C = 8, 30, 4
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.01
        metric.update(pred, target)
        result = metric.compute()
        assert (result > 0.95).all()

    def test_accumulates_across_batches_matches_concat(self):
        """Accumulating two batches equals computing on their concatenation."""
        torch.manual_seed(2)
        B, L, C = 4, 10, 3
        pred1 = torch.randn(B, L, C)
        target1 = pred1 + torch.randn(B, L, C) * 0.2
        pred2 = torch.randn(B, L, C)
        target2 = pred2 + torch.randn(B, L, C) * 0.2

        metric = PearsonCorrPerSequencePerTarget()
        metric.update(pred1, target1)
        metric.update(pred2, target2)
        accumulated = metric.compute()

        # Manual: concat and compute
        corr1 = pearson_correlation_per_sequence_per_target(pred1, target1)  # [B, C]
        corr2 = pearson_correlation_per_sequence_per_target(pred2, target2)  # [B, C]
        expected = torch.cat([corr1, corr2], dim=0).mean(dim=0)  # [C]
        assert torch.allclose(accumulated, expected, atol=1e-5)

    def test_is_per_target_attribute(self):
        assert PearsonCorrPerSequencePerTarget.is_per_target is True
        assert PearsonCorrPerSequencePerTarget.log_key == "corr"


class TestPearsonCorrAcrossBatchPerTarget:
    """PearsonCorrAcrossBatchPerTarget — per-target val metric for scalar models."""

    def test_output_shape(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        B, C = 16, 5
        pred = torch.randn(B, 1, C)
        target = torch.randn(B, 1, C)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (C,)

    def test_accepts_2d_input(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        pred = torch.randn(8, 4)
        target = torch.randn(8, 4)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (4,)

    def test_known_correlation_values(self):
        """Results should match scipy pearsonr across the sample dimension."""
        torch.manual_seed(3)
        C = 3
        N = 20
        pred = torch.randn(N, C)
        target = torch.randn(N, C)

        metric = PearsonCorrAcrossBatchPerTarget()
        metric.update(pred, target)
        result = metric.compute()

        for c in range(C):
            expected, _ = pearsonr(pred[:, c].numpy(), target[:, c].numpy())
            assert pytest.approx(result[c].item(), abs=1e-5) == expected

    def test_accumulates_across_batches(self):
        """Splitting into batches gives same result as one big batch."""
        torch.manual_seed(4)
        C = 3
        all_pred = torch.randn(20, C)
        all_target = torch.randn(20, C)

        # One big batch
        metric_full = PearsonCorrAcrossBatchPerTarget()
        metric_full.update(all_pred, all_target)
        result_full = metric_full.compute()

        # Two smaller batches
        metric_split = PearsonCorrAcrossBatchPerTarget()
        metric_split.update(all_pred[:10], all_target[:10])
        metric_split.update(all_pred[10:], all_target[10:])
        result_split = metric_split.compute()

        assert torch.allclose(result_full, result_split, atol=1e-5)

    def test_mask_is_ignored(self):
        """mask parameter is accepted but ignored (GAP output, no bin padding)."""
        metric = PearsonCorrAcrossBatchPerTarget()
        pred = torch.randn(8, 1, 3)
        target = torch.randn(8, 1, 3)
        mask = torch.ones(8, 1, 3)
        metric.update(pred, target, mask=mask)  # should not raise


class TestPearsonCorrMeanAcrossBatchPerTarget:
    """PearsonCorrMeanAcrossBatchPerTarget — scalar train metric for scalar models."""

    def test_output_is_scalar(self):
        metric = PearsonCorrMeanAcrossBatchPerTarget()
        pred = torch.randn(10, 1, 4)
        target = pred + torch.randn(10, 1, 4) * 0.1
        metric.update(pred, target)
        result = metric.compute()
        assert result.ndim == 0

    def test_mean_of_per_target(self):
        """compute() == PearsonCorrAcrossBatchPerTarget.compute().mean()."""
        torch.manual_seed(5)
        pred = torch.randn(12, 3)
        target = torch.randn(12, 3)

        scalar_metric = PearsonCorrMeanAcrossBatchPerTarget()
        scalar_metric.update(pred, target)

        vector_metric = PearsonCorrAcrossBatchPerTarget()
        vector_metric.update(pred, target)

        assert pytest.approx(scalar_metric.compute().item(), abs=1e-5) == vector_metric.compute().mean().item()

    def test_is_per_target_false(self):
        assert PearsonCorrMeanAcrossBatchPerTarget.is_per_target is False


class TestMaskedMeanAbsoluteError:
    def test_no_mask_matches_torch(self):
        pred = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1)
        target = torch.tensor([2.0, 2.0, 2.0]).reshape(1, 3, 1)
        metric = MaskedMeanAbsoluteError()
        metric.update(pred, target)
        expected = (1.0 + 0.0 + 1.0) / 3
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_mask_excludes_positions(self):
        pred = torch.tensor([[[1.0], [10.0], [3.0]]])  # [1, 3, 1]
        target = torch.tensor([[[2.0], [2.0], [2.0]]])
        mask = torch.tensor([[[1.0], [0.0], [1.0]]])  # exclude middle
        metric = MaskedMeanAbsoluteError()
        metric.update(pred, target, mask=mask)
        expected = (1.0 + 1.0) / 2  # only positions 0 and 2
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_accumulates(self):
        metric = MaskedMeanAbsoluteError()
        for _ in range(4):
            pred = torch.zeros(2, 5, 3)
            target = torch.ones(2, 5, 3)
            metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-6) == 1.0

    def test_log_key(self):
        assert MaskedMeanAbsoluteError.log_key == "mae"


class TestMaskedMeanSquaredError:
    def test_no_mask(self):
        pred = torch.tensor([[[0.0, 0.0]]])  # [1, 1, 2]
        target = torch.tensor([[[3.0, 4.0]]])
        metric = MaskedMeanSquaredError()
        metric.update(pred, target)
        expected = (9.0 + 16.0) / 2
        assert pytest.approx(metric.compute().item(), abs=1e-6) == expected

    def test_mask(self):
        pred = torch.tensor([[[0.0, 999.0]]])
        target = torch.tensor([[[3.0, 0.0]]])
        mask = torch.tensor([[[1.0, 0.0]]])
        metric = MaskedMeanSquaredError()
        metric.update(pred, target, mask=mask)
        assert pytest.approx(metric.compute().item(), abs=1e-6) == 9.0

    def test_log_key(self):
        assert MaskedMeanSquaredError.log_key == "mse"


class TestMaskedCosineSimilarity:
    def test_identical_vectors_give_one(self):
        pred = torch.tensor([[[1.0, 0.0, 0.0]]])  # [1, 1, 3]
        target = torch.tensor([[[1.0, 0.0, 0.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 1.0

    def test_orthogonal_vectors_give_zero(self):
        pred = torch.tensor([[[1.0, 0.0]]])
        target = torch.tensor([[[0.0, 1.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 0.0

    def test_mask_selects_bins(self):
        # Two bins: first valid, second masked
        pred = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])  # [1, 2, 2]
        target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        # Only first bin is valid (any channel unmasked)
        mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
        metric = MaskedCosineSimilarity()
        metric.update(pred, target, mask=mask)
        assert pytest.approx(metric.compute().item(), abs=1e-5) == 1.0

    def test_log_key(self):
        assert MaskedCosineSimilarity.log_key == "cosine"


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


# ---------------------------------------------------------------------------
# DDP / empty-state robustness tests
# ---------------------------------------------------------------------------


class TestPearsonCorrPerSequencePerTargetDDP:
    """PearsonCorrPerSequencePerTarget — DDP and empty-state edge cases."""

    def test_compute_empty_state_returns_scalar_zero(self):
        """compute() on a freshly-created metric should not crash."""
        metric = PearsonCorrPerSequencePerTarget()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, self.corrs may be a Tensor instead of a list."""
        metric = PearsonCorrPerSequencePerTarget()
        # Simulate two batches
        B, L, C = 4, 10, 3
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1
        metric.update(pred, target)
        metric.update(pred, target)

        # Simulate what DDP dist_reduce_fx="cat" does: concat into a Tensor
        metric.corrs = torch.cat(metric.corrs, dim=0)
        assert isinstance(metric.corrs, torch.Tensor)

        result = metric.compute()
        assert result.shape == (C,)


class TestPearsonCorrAcrossBatchPerTargetDDP:
    """PearsonCorrAcrossBatchPerTarget — DDP and empty-state edge cases."""

    def test_compute_empty_state_returns_scalar_zero(self):
        metric = PearsonCorrAcrossBatchPerTarget()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, preds_list/targets_list may be Tensors."""
        metric = PearsonCorrAcrossBatchPerTarget()
        C = 3
        pred = torch.randn(8, C)
        target = torch.randn(8, C)
        metric.update(pred, target)
        metric.update(pred, target)

        # Simulate DDP reduction
        metric.preds_list = torch.cat(metric.preds_list, dim=0)
        metric.targets_list = torch.cat(metric.targets_list, dim=0)

        result = metric.compute()
        assert result.shape == (C,)


class TestConcordanceCorrelationCoefficient:
    """ConcordanceCorrelationCoefficient — basic correctness + DDP robustness."""

    def test_output_shape(self):
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.randn(10, 1, 4)
        target = torch.randn(10, 1, 4)
        metric.update(pred, target)
        result = metric.compute()
        assert result.shape == (4,)

    def test_perfect_agreement_gives_one(self):
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.arange(20, dtype=torch.float).unsqueeze(1).expand(-1, 3)
        target = pred.clone()
        metric.update(pred, target)
        result = metric.compute()
        assert torch.allclose(result, torch.ones(3), atol=1e-5)

    def test_zero_shift_less_than_pearson(self):
        """CCC penalises location shift, so CCC < r when means differ."""
        metric_ccc = ConcordanceCorrelationCoefficient()
        metric_pearson = PearsonCorrAcrossBatchPerTarget()

        torch.manual_seed(10)
        pred = torch.randn(30, 2)
        target = pred + 5.0  # same shape, shifted mean

        metric_ccc.update(pred, target)
        metric_pearson.update(pred, target)

        ccc = metric_ccc.compute()
        r = metric_pearson.compute()
        assert (ccc < r).all()

    def test_accumulates_across_batches(self):
        torch.manual_seed(11)
        all_pred = torch.randn(20, 3)
        all_target = torch.randn(20, 3)

        full = ConcordanceCorrelationCoefficient()
        full.update(all_pred, all_target)

        split = ConcordanceCorrelationCoefficient()
        split.update(all_pred[:10], all_target[:10])
        split.update(all_pred[10:], all_target[10:])

        assert torch.allclose(full.compute(), split.compute(), atol=1e-5)

    def test_compute_empty_state_returns_scalar_zero(self):
        metric = ConcordanceCorrelationCoefficient()
        result = metric.compute()
        assert result.item() == 0.0

    def test_compute_handles_tensor_state(self):
        """After DDP sync, preds_list/targets_list may be Tensors."""
        metric = ConcordanceCorrelationCoefficient()
        pred = torch.randn(8, 3)
        target = torch.randn(8, 3)
        metric.update(pred, target)

        metric.preds_list = torch.cat(metric.preds_list, dim=0)
        metric.targets_list = torch.cat(metric.targets_list, dim=0)

        result = metric.compute()
        assert result.shape == (3,)

    def test_log_key(self):
        assert ConcordanceCorrelationCoefficient.log_key == "ccc"
        assert ConcordanceCorrelationCoefficient.is_per_target is True


class TestZeroPenaltyMetric:
    """ZeroPenaltyMetric — basic tests."""

    def test_all_silent_targets(self):
        metric = ZeroPenaltyMetric(zero_threshold=0.5)
        pred = torch.tensor([[0.3, 0.5]])  # [1, 2]
        target = torch.tensor([[0.1, 0.2]])  # both < 0.5
        metric.update(pred, target)
        result = metric.compute()
        assert pytest.approx(result.item(), abs=1e-5) == 0.4  # mean(0.3, 0.5)

    def test_no_silent_targets(self):
        metric = ZeroPenaltyMetric(zero_threshold=0.5)
        pred = torch.tensor([[0.3, 0.5]])
        target = torch.tensor([[1.0, 2.0]])  # both >= 0.5
        metric.update(pred, target)
        result = metric.compute()
        # count=0, should return 0 (clamped denominator)
        assert result.item() == 0.0

    def test_log_key(self):
        assert ZeroPenaltyMetric.log_key == "zero_penalty"
        assert ZeroPenaltyMetric.is_per_target is False


class TestPearsonCorrAcrossTargetsPerSequence:
    """PearsonCorrAcrossTargetsPerSequence — per-gene correlation metric."""

    def test_scalar_output_per_gene(self):
        """compute() returns a scalar (mean across genes)."""
        torch.manual_seed(0)
        N, C = 20, 644
        metric = PearsonCorrAcrossTargetsPerSequence()
        preds = torch.randn(N, 1, C)
        targets = preds + torch.randn(N, 1, C) * 0.1
        metric.update(preds, targets)
        result = metric.compute()
        assert result.ndim == 0  # scalar
        assert 0.0 <= result.item() <= 1.0

    def test_last_result_shape(self):
        """last_result stores the full [N] per-gene vector after compute()."""
        N, C = 30, 10
        metric = PearsonCorrAcrossTargetsPerSequence()
        metric.update(torch.randn(N, 1, C), torch.randn(N, 1, C))
        metric.compute()
        assert metric.last_result is not None
        assert metric.last_result.shape == (N,)

    def test_last_result_persists_after_reset(self):
        """last_result survives reset() so callbacks can read it."""
        N, C = 15, 8
        metric = PearsonCorrAcrossTargetsPerSequence()
        metric.update(torch.randn(N, 1, C), torch.randn(N, 1, C))
        metric.compute()
        metric.reset()
        assert metric.last_result is not None
        assert metric.last_result.shape == (N,)

    def test_perfect_correlation(self):
        """Identical preds and targets → correlation of 1.0 per gene."""
        N, C = 5, 50
        x = torch.randn(N, 1, C)
        metric = PearsonCorrAcrossTargetsPerSequence()
        metric.update(x, x)
        result = metric.compute()
        torch.testing.assert_close(result, torch.tensor(1.0))

    def test_multi_batch_accumulation(self):
        """Result is the same whether data is fed in one or multiple batches."""
        torch.manual_seed(7)
        all_preds = torch.randn(40, 1, 20)
        all_targets = all_preds + torch.randn(40, 1, 20) * 0.2

        metric_single = PearsonCorrAcrossTargetsPerSequence()
        metric_single.update(all_preds, all_targets)

        metric_batched = PearsonCorrAcrossTargetsPerSequence()
        metric_batched.update(all_preds[:20], all_targets[:20])
        metric_batched.update(all_preds[20:], all_targets[20:])

        torch.testing.assert_close(metric_single.compute(), metric_batched.compute())

    def test_log_key_and_flags(self):
        assert PearsonCorrAcrossTargetsPerSequence.log_key == "corr_per_gene"
        assert PearsonCorrAcrossTargetsPerSequence.is_per_target is False
