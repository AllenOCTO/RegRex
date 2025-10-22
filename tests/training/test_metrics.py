"""
Test suite for training/metrics.py module.

Tests MetricsAccumulator class and correlation functions.
"""

import time

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr

from enhancerdesigner.training.metrics import (
    MetricsAccumulator,
    compute_loss_per_celltype,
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

    def test_r_example_from_user(self):
        """Test the exact example from the user's R code."""
        # From user's example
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

        print(f"Mean of per-sample correlations: {mean_of_corrs:.6f}")
        print(f"Overall correlation: {overall_corr:.6f}")
        print(f"Our result: {our_mean:.6f}")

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


class TestComputeLossPerCelltype:
    """Test per-celltype loss computation."""

    def test_mse_loss_basic(self):
        """Test MSE loss computation."""
        B, L, C = 2, 5, 3
        pred = torch.ones(B, L, C)
        target = torch.ones(B, L, C) * 2.0

        losses = compute_loss_per_celltype(pred, target, mask=None, loss_type="mse")

        # Expected: (1-2)^2 = 1 for each celltype
        assert losses.shape == (C,)
        assert torch.allclose(losses, torch.ones(C), atol=1e-6)

    def test_mse_loss_with_mask(self):
        """Test MSE loss with mask."""
        B, L, C = 2, 10, 2
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)
        mask = torch.ones(B, L, C)
        mask[0, 5:, 0] = 0  # Mask out last 5 positions

        losses = compute_loss_per_celltype(pred, target, mask, loss_type="mse")

        # Verify against manual calculation
        for c in range(C):
            mask_c = mask[:, :, c].bool()
            pred_c = pred[:, :, c][mask_c]
            target_c = target[:, :, c][mask_c]
            expected_loss = ((pred_c - target_c) ** 2).mean()

            assert pytest.approx(losses[c].item(), abs=1e-6) == expected_loss.item()

    def test_poisson_loss_basic(self):
        """Test Poisson loss computation."""
        B, L, C = 2, 5, 2
        pred = torch.tensor([[[1.0, 2.0]] * 5] * 2)
        target = torch.tensor([[[1.0, 2.0]] * 5] * 2)

        losses = compute_loss_per_celltype(pred, target, mask=None, loss_type="poisson")

        # Verify against manual calculation
        epsilon = 1e-6
        for c in range(C):
            pred_c = pred[:, :, c]
            target_c = target[:, :, c]
            expected = (pred_c - target_c * torch.log(pred_c + epsilon)).mean()

            assert pytest.approx(losses[c].item(), abs=1e-5) == expected.item()

    def test_known_mse_values(self):
        """Test MSE with known values."""
        B, L, C = 1, 4, 2

        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)

        # Cell type 0: predictions [0, 1, 2, 3], targets [0, 1, 2, 3] -> MSE = 0
        pred[0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
        target[0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])

        # Cell type 1: predictions [1, 2, 3, 4], targets [2, 3, 4, 5] -> MSE = 1
        pred[0, :, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        target[0, :, 1] = torch.tensor([2.0, 3.0, 4.0, 5.0])

        losses = compute_loss_per_celltype(pred, target, mask=None, loss_type="mse")

        assert pytest.approx(losses[0].item(), abs=1e-6) == 0.0
        assert pytest.approx(losses[1].item(), abs=1e-6) == 1.0

    def test_different_losses_per_celltype(self):
        """Test that different celltypes can have different losses."""
        B, L, C = 3, 10, 3

        pred = torch.zeros(B, L, C)
        target = torch.zeros(B, L, C)

        # Celltype 0: error of 1
        pred[:, :, 0] = 1.0
        target[:, :, 0] = 0.0

        # Celltype 1: error of 2
        pred[:, :, 1] = 2.0
        target[:, :, 1] = 0.0

        # Celltype 2: error of 3
        pred[:, :, 2] = 3.0
        target[:, :, 2] = 0.0

        losses = compute_loss_per_celltype(pred, target, loss_type="mse")

        assert pytest.approx(losses[0].item()) == 1.0
        assert pytest.approx(losses[1].item()) == 4.0
        assert pytest.approx(losses[2].item()) == 9.0


class TestMetricsAccumulator:
    """Test MetricsAccumulator class."""

    def test_initialization(self):
        """Test initialization with keys."""
        metrics = MetricsAccumulator(keys=["human", "mouse", "rat"])

        assert metrics.keys == ["human", "mouse", "rat"]
        assert metrics.batch_count == {"human": 0, "mouse": 0, "rat": 0}
        assert metrics.sample_count == {"human": 0, "mouse": 0, "rat": 0}

    def test_update_basic(self):
        """Test basic update."""
        metrics = MetricsAccumulator(keys=["human"])

        B, L, C = 2, 10, 3
        torch.manual_seed(42)
        pred = torch.randn(B, L, C)
        target = pred + torch.randn(B, L, C) * 0.1
        mask = torch.ones(B, L, C)

        metrics.update(
            key="human", loss=0.5, pred=pred, target=target, mask=mask, track_celltype_loss=True, loss_type="mse"
        )

        # Should have processed 1 batch, 2 samples
        assert metrics.batch_count["human"] == 1
        assert metrics.sample_count["human"] == 2
        assert "human" in metrics.celltype_corr_sum
        assert metrics.celltype_corr_sum["human"].shape == (3,)

    def test_update_multiple_batches(self):
        """Test updating multiple batches."""
        metrics = MetricsAccumulator(keys=["human"])

        # Batch 1
        pred1 = torch.tensor([[[1.0, 2.0]] * 5] * 2)  # [2, 5, 2]
        target1 = torch.tensor([[[2.0, 3.0]] * 5] * 2)

        metrics.update(key="human", loss=1.0, pred=pred1, target=target1, loss_type="mse")

        # Batch 2
        pred2 = torch.tensor([[[3.0, 4.0]] * 5] * 3)  # [3, 5, 2]
        target2 = torch.tensor([[[4.0, 5.0]] * 5] * 3)

        metrics.update(key="human", loss=1.0, pred=pred2, target=target2, loss_type="mse")

        assert metrics.batch_count["human"] == 2
        assert metrics.sample_count["human"] == 5  # 2 + 3

    def test_get_metrics_overall(self):
        """Test getting overall metrics."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.tensor([[[1.0, 2.0]] * 5] * 2)
        target = torch.tensor([[[2.0, 3.0]] * 5] * 2)

        metrics.update(key="human", loss=1.0, pred=pred, target=target, loss_type="mse")

        result = metrics.get_metrics(key="human", aggregation="overall")

        assert "loss" in result
        assert "correlation" in result
        assert isinstance(result["loss"], float)
        assert isinstance(result["correlation"], float)

    def test_get_metrics_celltype(self):
        """Test getting per-celltype metrics."""
        metrics = MetricsAccumulator(keys=["human"])

        B, L, C = 2, 10, 3
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)

        metrics.update(key="human", loss=0.5, pred=pred, target=target, loss_type="mse")

        result = metrics.get_metrics(key="human", aggregation="celltype")

        assert "loss" in result
        assert "correlation" in result
        assert isinstance(result["loss"], float)  # Overall loss is still scalar
        assert isinstance(result["correlation"], np.ndarray)
        assert result["correlation"].shape == (3,)

    def test_get_metrics_all_keys(self):
        """Test getting metrics for all keys."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        pred = torch.randn(2, 10, 2)
        target = torch.randn(2, 10, 2)

        metrics.update(key="human", loss=0.5, pred=pred, target=target, loss_type="mse")
        metrics.update(key="mouse", loss=0.3, pred=pred, target=target, loss_type="mse")

        result = metrics.get_metrics(aggregation="overall")

        assert "human" in result
        assert "mouse" in result
        assert "loss" in result["human"]
        assert "correlation" in result["human"]

    def test_metrics_averaging_across_batches(self):
        """Test that metrics are averaged correctly across batches."""
        metrics = MetricsAccumulator(keys=["human"])

        # Batch 1: MSE = 1
        pred1 = torch.ones(2, 10, 1)
        target1 = torch.zeros(2, 10, 1)
        metrics.update(key="human", loss=1.0, pred=pred1, target=target1, loss_type="mse")

        # Batch 2: MSE = 4
        pred2 = torch.ones(2, 10, 1) * 2.0
        target2 = torch.zeros(2, 10, 1)
        metrics.update(key="human", loss=4.0, pred=pred2, target=target2, loss_type="mse")

        result = metrics.get_metrics(key="human", aggregation="overall")

        # Should be average of losses weighted by batch size: (1*2 + 4*2) / 4 = 2.5
        assert pytest.approx(result["loss"], abs=1e-6) == 2.5

    def test_update_invalid_key(self):
        """Test updating with invalid key raises error."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(2, 10, 1)
        target = torch.randn(2, 10, 1)

        with pytest.raises(ValueError, match="Key .* not in tracked keys"):
            metrics.update(key="mouse", loss=0.5, pred=pred, target=target)

    def test_get_total_samples(self):
        """Test getting total sample count."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        pred = torch.randn(5, 10, 2)
        target = torch.randn(5, 10, 2)

        metrics.update(key="human", loss=0.5, pred=pred, target=target)
        metrics.update(key="mouse", loss=0.3, pred=pred, target=target)

        total = metrics.get_total_samples()
        assert total == 10  # 5 + 5

    def test_get_throughput(self):
        """Test getting throughput."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(100, 10, 1)
        target = torch.randn(100, 10, 1)

        metrics.update(key="human", loss=0.5, pred=pred, target=target)
        time.sleep(0.1)

        throughput = metrics.get_throughput()

        assert throughput > 500
        assert throughput < 2000

    def test_reset(self):
        """Test resetting metrics."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        pred = torch.randn(2, 10, 3)
        target = torch.randn(2, 10, 3)

        metrics.update(key="human", loss=0.5, pred=pred, target=target)
        metrics.update(key="mouse", loss=0.3, pred=pred, target=target)

        metrics.reset()

        assert metrics.batch_count == {"human": 0, "mouse": 0}
        assert metrics.sample_count == {"human": 0, "mouse": 0}
        assert metrics.celltype_corr_sum == {}

    def test_distribution_stats(self):
        """Test distribution statistics tracking."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.tensor([[[1.0, 5.0]] * 10] * 2)
        target = torch.tensor([[[0.0, 10.0]] * 10] * 2)

        metrics.update(key="human", loss=0.5, pred=pred, target=target)

        stats = metrics.get_distribution_stats(key="human")

        assert stats["pred"]["min"] == 1.0
        assert stats["pred"]["max"] == 5.0
        assert stats["target"]["min"] == 0.0
        assert stats["target"]["max"] == 10.0

    def test_celltype_loss_tracking_optional(self):
        """Test that per-celltype loss tracking is optional."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(2, 10, 3)
        target = torch.randn(2, 10, 3)

        # Update without celltype loss tracking
        metrics.update(key="human", loss=0.5, pred=pred, target=target, track_celltype_loss=False)

        result = metrics.get_metrics(key="human", aggregation="celltype")

        # Should have correlation but not loss_per_celltype
        assert "correlation" in result
        assert "loss_per_celltype" not in result or np.all(result.get("loss_per_celltype", 0) == 0)

    def test_celltype_loss_tracking_enabled(self):
        """Test per-celltype loss tracking when enabled."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(2, 10, 3)
        target = torch.randn(2, 10, 3)

        # Update with celltype loss tracking
        metrics.update(key="human", loss=0.5, pred=pred, target=target, track_celltype_loss=True, loss_type="mse")

        result = metrics.get_metrics(key="human", aggregation="celltype")

        # Should have both correlation and loss_per_celltype
        assert "correlation" in result
        assert "loss_per_celltype" in result
        assert result["loss_per_celltype"].shape == (3,)


class TestMetricsAccumulatorEdgeCases:
    """Test edge cases for MetricsAccumulator."""

    def test_empty_metrics(self):
        """Test with no updates."""
        metrics = MetricsAccumulator(keys=["human"])

        assert metrics.get_total_samples() == 0
        result = metrics.get_metrics()
        assert result == {}

    def test_partial_updates(self):
        """Test when only some species are updated."""
        metrics = MetricsAccumulator(keys=["human", "mouse", "rat"])

        pred = torch.randn(2, 10, 2)
        target = torch.randn(2, 10, 2)

        # Only update human and rat
        metrics.update(key="human", loss=0.5, pred=pred, target=target)
        metrics.update(key="rat", loss=0.4, pred=pred, target=target)

        result = metrics.get_metrics(aggregation="overall")

        assert len(result) == 2
        assert "human" in result
        assert "rat" in result
        assert "mouse" not in result

    def test_all_masked(self):
        """Test when entire batch is masked."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(2, 10, 2)
        target = torch.randn(2, 10, 2)
        mask = torch.zeros(2, 10, 2)  # All masked

        metrics.update(key="human", loss=0.5, pred=pred, target=target, mask=mask)

        result = metrics.get_metrics(key="human", aggregation="overall")

        # Correlations should be 0 (no valid data)
        assert result["correlation"] == 0.0

    def test_single_sample(self):
        """Test with single sample batch."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(1, 10, 1)
        target = torch.randn(1, 10, 1)

        metrics.update(key="human", loss=0.5, pred=pred, target=target)

        result = metrics.get_metrics(key="human", aggregation="overall")

        assert "loss" in result
        assert "correlation" in result

    def test_very_large_batch(self):
        """Test with large batch (performance check)."""
        metrics = MetricsAccumulator(keys=["human"])

        B, L, C = 128, 896, 100
        pred = torch.randn(B, L, C)
        target = torch.randn(B, L, C)

        start = time.time()
        metrics.update(key="human", loss=0.5, pred=pred, target=target, loss_type="mse")
        elapsed = time.time() - start

        # Should complete in reasonable time (< 1 second)
        assert elapsed < 1.0

        result = metrics.get_metrics(key="human", aggregation="overall")
        assert "loss" in result

    def test_different_celltype_counts(self):
        """Test that celltype count is inferred from tensor shape."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        # Human has 3 celltypes
        pred_human = torch.randn(2, 10, 3)
        target_human = torch.randn(2, 10, 3)
        metrics.update(key="human", loss=0.5, pred=pred_human, target=target_human)

        # Mouse has 5 celltypes
        pred_mouse = torch.randn(2, 10, 5)
        target_mouse = torch.randn(2, 10, 5)
        metrics.update(key="mouse", loss=0.3, pred=pred_mouse, target=target_mouse)

        result = metrics.get_metrics(aggregation="celltype")

        assert result["human"]["correlation"].shape == (3,)
        assert result["mouse"]["correlation"].shape == (5,)


class TestIntegration:
    """Integration tests combining multiple components."""

    def test_full_workflow(self):
        """Test a full workflow: compute correlations, losses, accumulate."""
        metrics = MetricsAccumulator(keys=["human"])

        # Simulate 3 batches
        torch.manual_seed(42)
        for _ in range(3):
            B, L, C = 4, 10, 3
            pred = torch.randn(B, L, C)
            target = pred + torch.randn(B, L, C) * 0.1  # High correlation
            mask = torch.ones(B, L, C)

            # Compute overall loss (would be done by loss function in real training)
            overall_loss = ((pred - target) ** 2).mean().item()

            metrics.update(
                key="human",
                loss=overall_loss,
                pred=pred,
                target=target,
                mask=mask,
                track_celltype_loss=True,
                loss_type="mse",
            )

        # Get results
        overall = metrics.get_metrics(key="human", aggregation="overall")
        celltype = metrics.get_metrics(key="human", aggregation="celltype")

        # Should have accumulated from 3 batches
        assert metrics.batch_count["human"] == 3
        assert metrics.sample_count["human"] == 12  # 4 * 3

        # Overall metrics should be scalars
        assert isinstance(overall["loss"], float)
        assert isinstance(overall["correlation"], float)

        # Celltype metrics should be arrays
        assert celltype["correlation"].shape == (3,)
        assert celltype["loss_per_celltype"].shape == (3,)

        # All correlations should be high (data was constructed with high correlation)
        assert overall["correlation"] > 0.8
        assert np.all(celltype["correlation"] > 0.8)

    def test_multi_species_workflow(self):
        """Test multi-species training workflow."""
        metrics = MetricsAccumulator(keys=["human", "mouse"])

        torch.manual_seed(42)
        for _ in range(2):
            pred_human = torch.randn(3, 10, 2)
            target_human = torch.randn(3, 10, 2)
            loss_human = ((pred_human - target_human) ** 2).mean().item()

            pred_mouse = torch.randn(3, 10, 2)
            target_mouse = torch.randn(3, 10, 2)
            loss_mouse = ((pred_mouse - target_mouse) ** 2).mean().item()

            metrics.update(key="human", loss=loss_human, pred=pred_human, target=target_human)
            metrics.update(key="mouse", loss=loss_mouse, pred=pred_mouse, target=target_mouse)

        # Get overall metrics for all species
        all_metrics = metrics.get_metrics(aggregation="overall")

        assert "human" in all_metrics
        assert "mouse" in all_metrics

        # Compute cross-species average
        avg_loss = np.mean([v["loss"] for v in all_metrics.values()])
        avg_corr = np.mean([v["correlation"] for v in all_metrics.values()])

        assert isinstance(avg_loss, float)
        assert isinstance(avg_corr, float)

    def test_celltype(self):
        """Test that celltype metrics are computed correctly."""
        metrics = MetricsAccumulator(keys=["human"])

        pred = torch.randn(2, 10, 3)
        target = torch.randn(2, 10, 3)

        # Update works fine without celltype names
        metrics.update(key="human", loss=0.5, pred=pred, target=target)

        # Can get metrics without celltype names
        result = metrics.get_metrics(key="human", aggregation="celltype")
        assert result["correlation"].shape == (3,)
