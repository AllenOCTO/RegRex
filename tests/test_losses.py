"""
Test suite for losses.py module.

Tests all loss functions, conservation weighting, and multi-species aggregation.
"""

import pytest
import torch

from enhancerdesigner.losses import (
    ConservationWeightedLoss,
    MSELoss,
    PoissonLoss,
    aggregate_multispecie_losses,
    compute_conservation_weight,
    create_loss_fn,
)


class TestComputeConservationWeight:
    """Test conservation weight computation function."""

    def test_adaptive_mode_high_similarity(self):
        """Test adaptive mode with high similarity scores."""
        # High similarity (>60%) should give weights close to 1.0
        similarity = torch.tensor([[70.0, 80.0], [90.0, 95.0]])
        weights = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0)

        assert weights.shape == (2,)
        assert torch.all(weights > 0.8), f"Expected weights > 0.8, got {weights}"
        assert torch.all(weights <= 1.0), f"Expected weights <= 1.0, got {weights}"

    def test_adaptive_mode_low_similarity(self):
        """Test adaptive mode with low similarity scores."""
        # Low similarity (<60%) should give weights close to 0.1
        similarity = torch.tensor([[30.0, 40.0], [20.0, 35.0]])
        weights = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0)

        assert weights.shape == (2,)
        assert torch.all(weights >= 0.1), f"Expected weights >= 0.1, got {weights}"
        assert torch.all(weights < 0.5), f"Expected weights < 0.5, got {weights}"

    def test_adaptive_mode_mixed_similarity(self):
        """Test adaptive mode with mixed similarity scores."""
        similarity = torch.tensor([[70.0, 80.0], [30.0, 40.0], [90.0, 95.0]])
        weights = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0)

        assert weights.shape == (3,)
        # High similarity samples should have higher weights
        assert weights[0] > weights[1], "High similarity should have higher weight"
        assert weights[2] > weights[1], "High similarity should have higher weight"

    def test_threshold_mode(self):
        """Test threshold mode."""
        similarity = torch.tensor([[70.0, 80.0], [30.0, 40.0], [90.0, 95.0]])
        weights = compute_conservation_weight(similarity, mode="threshold", threshold=60.0)

        expected = torch.tensor([1.0, 0.1, 1.0])  # Above/below threshold
        assert torch.allclose(weights, expected), f"Expected {expected}, got {weights}"

    def test_linear_mode(self):
        """Test linear mode."""
        similarity = torch.tensor([[50.0, 60.0], [80.0, 90.0]])  # means: 55%, 85%
        weights = compute_conservation_weight(similarity, mode="linear")

        expected = torch.tensor([0.55, 0.85])
        assert torch.allclose(weights, expected), f"Expected {expected}, got {weights}"

    def test_linear_mode_clamping(self):
        """Test linear mode clamping to [0.1, 1.0]."""
        similarity = torch.tensor([[5.0, 10.0], [110.0, 120.0]])  # means: 7.5%, 115%
        weights = compute_conservation_weight(similarity, mode="linear")

        expected = torch.tensor([0.1, 1.0])  # Clamped to valid range
        assert torch.allclose(weights, expected), f"Expected {expected}, got {weights}"

    def test_none_mode(self):
        """Test none mode returns all ones."""
        similarity = torch.tensor([[70.0, 80.0], [30.0, 40.0]])
        weights = compute_conservation_weight(similarity, mode="none")

        expected = torch.ones(2)
        assert torch.allclose(weights, expected), f"Expected {expected}, got {weights}"

    def test_temperature_parameter(self):
        """Test effect of temperature parameter in adaptive mode."""
        similarity = torch.tensor([[60.0, 60.0]])  # Exactly at threshold

        # Low temperature = sharper transition
        weights_low_temp = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0, temperature=1.0)

        # High temperature = smoother transition
        weights_high_temp = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0, temperature=100.0)

        # At threshold, both should be around 0.55 (middle of [0.1, 1.0])
        assert torch.allclose(weights_low_temp, torch.tensor([0.55]), atol=0.05)
        assert torch.allclose(weights_high_temp, torch.tensor([0.55]), atol=0.05)

    def test_invalid_mode(self):
        """Test invalid mode raises ValueError."""
        similarity = torch.tensor([[70.0, 80.0]])

        with pytest.raises(ValueError, match="Unknown mode 'invalid'"):
            compute_conservation_weight(similarity, mode="invalid")

    def test_single_species(self):
        """Test with single other species."""
        similarity = torch.tensor([[75.0], [45.0]])  # Single column
        weights = compute_conservation_weight(similarity, mode="adaptive", threshold=60.0)

        assert weights.shape == (2,)
        assert weights[0] > weights[1], "Higher similarity should give higher weight"

    def test_empty_tensor(self):
        """Test with empty tensor."""
        similarity = torch.empty((0, 2))
        weights = compute_conservation_weight(similarity, mode="adaptive")

        assert weights.shape == (0,)


class TestPoissonLoss:
    """Test PoissonLoss class."""

    def test_basic_forward(self):
        """Test basic forward pass."""
        loss_fn = PoissonLoss()
        pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (1, 2, 2)
        target = torch.tensor([[[0.5, 1.5], [2.5, 3.5]]])

        loss = loss_fn(pred, target)

        assert loss.dim() == 0, "Should return scalar loss"
        assert loss.item() > 0, "Loss should be positive"

    def test_with_mask(self):
        """Test forward pass with mask."""
        loss_fn = PoissonLoss()
        pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        target = torch.tensor([[[0.5, 1.5], [2.5, 3.5]]])
        mask = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])  # Mask out second element

        loss_masked = loss_fn(pred, target, mask)
        loss_unmasked = loss_fn(pred, target)

        assert loss_masked != loss_unmasked, "Masked loss should differ"

    def test_reduction_modes(self):
        """Test different reduction modes."""
        pred = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])  # (2, 1, 2)
        target = torch.tensor([[[0.5, 1.5]], [[2.5, 3.5]]])

        # Mean reduction
        loss_mean = PoissonLoss(reduction="mean")(pred, target)
        assert loss_mean.dim() == 0

        # Sum reduction
        loss_sum = PoissonLoss(reduction="sum")(pred, target)
        assert loss_sum.dim() == 0
        assert loss_sum > loss_mean  # Sum should be larger than mean

        # None reduction
        loss_none = PoissonLoss(reduction="none")(pred, target)
        assert loss_none.shape == (2,), f"Expected shape (2,), got {loss_none.shape}"

    def test_numerical_stability(self):
        """Test numerical stability with epsilon."""
        loss_fn = PoissonLoss(epsilon=1e-6)
        pred = torch.tensor([[[0.0, 1e-8]]])  # Very small predictions
        target = torch.tensor([[[1.0, 1.0]]])

        loss = loss_fn(pred, target)

        assert torch.isfinite(loss), "Loss should be finite even with small predictions"

    def test_zero_target(self):
        """Test with zero targets (common case)."""
        loss_fn = PoissonLoss()
        pred = torch.tensor([[[1.0, 2.0]]])
        target = torch.tensor([[[0.0, 0.0]]])  # Zero targets

        loss = loss_fn(pred, target)

        # For Poisson loss with zero target: loss = pred - 0 * log(pred + eps) = pred
        expected = pred.mean()
        assert torch.allclose(loss, expected, atol=1e-6)


class TestMSELoss:
    """Test MSELoss class."""

    def test_basic_forward(self):
        """Test basic forward pass."""
        loss_fn = MSELoss()
        pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        target = torch.tensor([[[0.5, 1.5], [2.5, 3.5]]])

        loss = loss_fn(pred, target)

        expected = ((pred - target) ** 2).mean()
        assert torch.allclose(loss, expected)

    def test_with_mask(self):
        """Test forward pass with mask."""
        loss_fn = MSELoss()
        pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        target = torch.tensor([[[0.5, 1.5], [2.5, 3.5]]])
        mask = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])

        loss = loss_fn(pred, target, mask)

        # Manually compute expected masked loss
        mse = (pred - target) ** 2 * mask
        expected = mse.sum() / mask.sum()
        assert torch.allclose(loss, expected)

    def test_reduction_modes(self):
        """Test different reduction modes."""
        pred = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
        target = torch.tensor([[[0.5, 1.5]], [[2.5, 3.5]]])

        loss_mean = MSELoss(reduction="mean")(pred, target)
        loss_sum = MSELoss(reduction="sum")(pred, target)
        loss_none = MSELoss(reduction="none")(pred, target)

        assert loss_mean.dim() == 0
        assert loss_sum.dim() == 0
        assert loss_none.shape == (2,)


class TestConservationWeightedLoss:
    """Test ConservationWeightedLoss class."""

    def test_with_similarity(self):
        """Test conservation-weighted loss with similarity scores."""
        base_loss = PoissonLoss()
        weighted_loss = ConservationWeightedLoss(base_loss, weight_mode="adaptive")

        pred = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])  # (2, 1, 2)
        target = torch.tensor([[[0.5, 1.5]], [[2.5, 3.5]]])
        similarity = torch.tensor([[80.0, 90.0], [20.0, 30.0]])  # High vs low similarity

        loss = weighted_loss(pred, target, similarity=similarity)

        assert loss.dim() == 0, "Should return scalar loss"
        assert loss.item() > 0, "Loss should be positive"

    def test_without_similarity(self):
        """Test falls back to unweighted loss when similarity is None."""
        base_loss = PoissonLoss()
        weighted_loss = ConservationWeightedLoss(base_loss)

        pred = torch.tensor([[[1.0, 2.0]]])
        target = torch.tensor([[[0.5, 1.5]]])

        loss_weighted = weighted_loss(pred, target, similarity=None)
        loss_base = base_loss(pred, target)

        # Should be approximately equal (may differ slightly due to reduction handling)
        assert torch.allclose(loss_weighted, loss_base, atol=1e-6)

    def test_weight_mode_none(self):
        """Test weight_mode='none' gives same result as no weighting."""
        base_loss = PoissonLoss()
        weighted_loss = ConservationWeightedLoss(base_loss, weight_mode="none")

        pred = torch.tensor([[[1.0, 2.0]]])
        target = torch.tensor([[[0.5, 1.5]]])
        similarity = torch.tensor([[80.0, 90.0]])

        loss_weighted = weighted_loss(pred, target, similarity=similarity)
        loss_base = base_loss(pred, target)

        assert torch.allclose(loss_weighted, loss_base, atol=1e-6)

    def test_with_mask(self):
        """Test conservation-weighted loss with mask."""
        base_loss = PoissonLoss()
        weighted_loss = ConservationWeightedLoss(base_loss)

        pred = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
        target = torch.tensor([[[0.5, 1.5]], [[2.5, 3.5]]])
        mask = torch.tensor([[[1.0, 0.0]], [[1.0, 1.0]]])
        similarity = torch.tensor([[80.0], [40.0]])

        loss = weighted_loss(pred, target, mask=mask, similarity=similarity)

        assert loss.dim() == 0
        assert loss.item() > 0

    def test_different_weight_modes(self):
        """Test different conservation weighting modes."""
        base_loss = PoissonLoss()
        pred = torch.tensor([[[1.0]], [[2.0]], [[3.0]]])
        target = torch.tensor([[[0.5]], [[1.5]], [[2.5]]])
        similarity = torch.tensor([[80.0], [60.0], [40.0]])  # High, medium, low

        modes = ["adaptive", "threshold", "linear"]
        losses = {}

        for mode in modes:
            weighted_loss = ConservationWeightedLoss(base_loss, weight_mode=mode)
            losses[mode] = weighted_loss(pred, target, similarity=similarity)

        # All should be positive and finite
        for mode, loss in losses.items():
            assert torch.isfinite(loss), f"Loss for mode {mode} should be finite"
            assert loss.item() > 0, f"Loss for mode {mode} should be positive"

    def test_preserves_base_loss_reduction(self):
        """Test that the wrapper preserves the base loss reduction setting."""
        # Test with different reduction modes
        for reduction in ["mean", "sum"]:
            base_loss = PoissonLoss(reduction=reduction)
            original_reduction = base_loss.reduction

            weighted_loss = ConservationWeightedLoss(base_loss)
            pred = torch.tensor([[[1.0]]])
            target = torch.tensor([[[0.5]]])

            _ = weighted_loss(pred, target, similarity=None)

            # Check that reduction is restored
            assert base_loss.reduction == original_reduction


class TestAggregateMultispecieLosses:
    """Test multi-species loss aggregation."""

    def test_mean_strategy(self):
        """Test mean aggregation strategy."""
        losses = {
            "human": torch.tensor(0.5),
            "mouse": torch.tensor(0.3),
            "rat": torch.tensor(0.7),
        }

        total_loss = aggregate_multispecie_losses(losses, strategy="mean")
        expected = torch.tensor(0.5)  # (0.5 + 0.3 + 0.7) / 3

        assert torch.allclose(total_loss, expected)

    def test_sum_strategy(self):
        """Test sum aggregation strategy."""
        losses = {
            "human": torch.tensor(0.5),
            "mouse": torch.tensor(0.3),
        }

        total_loss = aggregate_multispecie_losses(losses, strategy="sum")
        expected = torch.tensor(0.8)  # 0.5 + 0.3

        assert torch.allclose(total_loss, expected)

    def test_weighted_strategy(self):
        """Test weighted aggregation strategy."""
        losses = {
            "human": torch.tensor(0.6),
            "mouse": torch.tensor(0.4),
        }
        weights = {"human": 2.0, "mouse": 1.0}

        total_loss = aggregate_multispecie_losses(losses, strategy="weighted", specie_weights=weights)
        # (0.6 * 2.0 + 0.4 * 1.0) / (2.0 + 1.0) = 1.6 / 3 = 0.533...
        expected = torch.tensor(1.6 / 3.0)

        assert torch.allclose(total_loss, expected)

    def test_weighted_strategy_missing_weight(self):
        """Test weighted strategy with missing specie weight (defaults to 1.0)."""
        losses = {
            "human": torch.tensor(0.6),
            "mouse": torch.tensor(0.4),
            "rat": torch.tensor(0.2),
        }
        weights = {"human": 2.0}  # Missing mouse and rat weights

        total_loss = aggregate_multispecie_losses(losses, strategy="weighted", specie_weights=weights)
        # (0.6 * 2.0 + 0.4 * 1.0 + 0.2 * 1.0) / (2.0 + 1.0 + 1.0) = 1.8 / 4 = 0.45
        expected = torch.tensor(0.45)

        assert torch.allclose(total_loss, expected)

    def test_empty_losses(self):
        """Test empty losses dict raises ValueError."""
        with pytest.raises(ValueError, match="No losses provided"):
            aggregate_multispecie_losses({})

    def test_weighted_without_weights(self):
        """Test weighted strategy without providing weights raises ValueError."""
        losses = {"human": torch.tensor(0.5)}

        with pytest.raises(ValueError, match="specie_weights required"):
            aggregate_multispecie_losses(losses, strategy="weighted")

    def test_invalid_strategy(self):
        """Test invalid strategy raises ValueError."""
        losses = {"human": torch.tensor(0.5)}

        with pytest.raises(ValueError, match="Unknown strategy"):
            aggregate_multispecie_losses(losses, strategy="invalid")


class TestCreateLossFunction:
    """Test loss function factory."""

    def test_poisson_without_weighting(self):
        """Test creating Poisson loss without conservation weighting."""
        loss_fn = create_loss_fn(loss_type="poisson", use_conservation_weighting=False)

        assert isinstance(loss_fn, PoissonLoss)
        assert not isinstance(loss_fn, ConservationWeightedLoss)

    def test_poisson_with_weighting(self):
        """Test creating Poisson loss with conservation weighting."""
        loss_fn = create_loss_fn(loss_type="poisson", use_conservation_weighting=True)

        assert isinstance(loss_fn, ConservationWeightedLoss)
        assert isinstance(loss_fn.base_loss, PoissonLoss)

    def test_mse_without_weighting(self):
        """Test creating MSE loss without conservation weighting."""
        loss_fn = create_loss_fn(loss_type="mse", use_conservation_weighting=False)

        assert isinstance(loss_fn, MSELoss)

    def test_mse_with_weighting(self):
        """Test creating MSE loss with conservation weighting."""
        loss_fn = create_loss_fn(loss_type="mse", use_conservation_weighting=True)

        assert isinstance(loss_fn, ConservationWeightedLoss)
        assert isinstance(loss_fn.base_loss, MSELoss)

    def test_invalid_loss_type(self):
        """Test invalid loss type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown loss_type"):
            create_loss_fn(loss_type="invalid")

    def test_custom_parameters(self):
        """Test creating loss with custom parameters."""
        loss_fn = create_loss_fn(
            loss_type="poisson",
            use_conservation_weighting=True,
            weight_mode="threshold",
            threshold=70.0,
            temperature=5.0,
            reduction="sum",
        )

        assert isinstance(loss_fn, ConservationWeightedLoss)
        assert loss_fn.weight_mode == "threshold"
        assert loss_fn.threshold == 70.0
        assert loss_fn.temperature == 5.0
        assert loss_fn.base_loss.reduction == "sum"

    def test_functional_test(self):
        """Test that created loss functions work correctly."""
        # Test both types with and without weighting
        configs = [
            {"loss_type": "poisson", "use_conservation_weighting": False},
            {"loss_type": "poisson", "use_conservation_weighting": True},
            {"loss_type": "mse", "use_conservation_weighting": False},
            {"loss_type": "mse", "use_conservation_weighting": True},
        ]

        pred = torch.tensor([[[1.0, 2.0]]])
        target = torch.tensor([[[0.5, 1.5]]])
        similarity = torch.tensor([[75.0, 85.0]])

        for config in configs:
            loss_fn = create_loss_fn(**config)

            if config["use_conservation_weighting"]:
                loss = loss_fn(pred, target, similarity=similarity)
            else:
                loss = loss_fn(pred, target)

            assert torch.isfinite(loss), f"Loss should be finite for config {config}"
            assert loss.item() >= 0, f"Loss should be non-negative for config {config}"


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_zero_weights_conservation(self):
        """Test conservation weighting with very low similarity (near zero weights)."""
        base_loss = PoissonLoss()
        weighted_loss = ConservationWeightedLoss(base_loss, weight_mode="adaptive")

        pred = torch.tensor([[[1.0]], [[2.0]]])
        target = torch.tensor([[[0.5]], [[1.5]]])
        similarity = torch.tensor([[0.0], [5.0]])  # Very low similarity

        loss = weighted_loss(pred, target, similarity=similarity)

        assert torch.isfinite(loss), "Loss should be finite even with very low similarity"

    def test_single_sample(self):
        """Test all functions work with single sample."""
        # Single sample tensors
        pred = torch.tensor([[[1.0, 2.0]]])  # (1, 1, 2)
        target = torch.tensor([[[0.5, 1.5]]])
        similarity = torch.tensor([[75.0]])  # (1, 1)

        # Test all loss types
        poisson_loss = PoissonLoss()(pred, target)
        mse_loss = MSELoss()(pred, target)

        # Test conservation weighting
        weighted_loss = ConservationWeightedLoss(PoissonLoss())
        conservation_loss = weighted_loss(pred, target, similarity=similarity)

        assert torch.isfinite(poisson_loss)
        assert torch.isfinite(mse_loss)
        assert torch.isfinite(conservation_loss)

    def test_large_batch(self):
        """Test with large batch size."""
        batch_size = 100
        pred = torch.randn(batch_size, 10, 5).abs() + 0.1  # Ensure positive
        target = torch.randn(batch_size, 10, 5).abs()
        similarity = torch.rand(batch_size, 3) * 100  # Random similarities

        weighted_loss = ConservationWeightedLoss(PoissonLoss())
        loss = weighted_loss(pred, target, similarity=similarity)

        assert torch.isfinite(loss)
        assert loss.item() > 0

    def test_gradient_flow(self):
        """Test that gradients flow correctly through loss functions."""
        pred = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
        target = torch.tensor([[[0.5, 1.5]]])
        similarity = torch.tensor([[75.0]])

        # Test basic losses
        poisson_loss = PoissonLoss()(pred, target)
        poisson_loss.backward(retain_graph=True)
        assert pred.grad is not None, "Gradients should flow through Poisson loss"

        pred.grad = None  # Reset gradients

        mse_loss = MSELoss()(pred, target)
        mse_loss.backward(retain_graph=True)
        assert pred.grad is not None, "Gradients should flow through MSE loss"

        pred.grad = None  # Reset gradients

        # Test conservation weighted loss
        weighted_loss = ConservationWeightedLoss(PoissonLoss())
        conservation_loss = weighted_loss(pred, target, similarity=similarity)
        conservation_loss.backward()
        assert pred.grad is not None, "Gradients should flow through conservation weighted loss"
