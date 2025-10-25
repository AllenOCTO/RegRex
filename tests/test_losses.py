"""
Test suite for losses.py module.

Tests all loss functions for Modes 1-3.
"""

import pytest
import torch

from enhancerdesigner.losses import (
    MSELoss,
    MultiHeadConservationLoss,
    PoissonLoss,
    aggregate_multispecie_losses,
    create_loss_fn,
)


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

    def test_gradient_flow(self):
        """Test that gradients flow correctly."""
        pred = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
        target = torch.tensor([[[0.5, 1.5]]])

        loss_fn = PoissonLoss()
        loss = loss_fn(pred, target)
        loss.backward()

        assert pred.grad is not None, "Gradients should flow"
        assert torch.all(torch.isfinite(pred.grad)), "Gradients should be finite"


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

    def test_gradient_flow(self):
        """Test gradient flow."""
        pred = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
        target = torch.tensor([[[0.5, 1.5]]])

        loss_fn = MSELoss()
        loss = loss_fn(pred, target)
        loss.backward()

        assert pred.grad is not None
        assert torch.all(torch.isfinite(pred.grad))


class TestMultiHeadConservationLoss:
    """Test MultiHeadConservationLoss class (Mode 3)."""

    def setup_method(self):
        """Set up test data."""
        self.base_loss = PoissonLoss()
        self.species_list = ["human", "mouse", "rat"]
        self.loss_fn = MultiHeadConservationLoss(
            base_loss=self.base_loss,
            species_list=self.species_list,
            weight_mode="adaptive",
            threshold=60.0,
            temperature=10.0,
        )

    def test_basic_forward(self):
        """Test basic forward pass."""
        # Create predictions from all heads
        predictions = {
            "human": torch.tensor([[[1.0, 2.0]]]),
            "mouse": torch.tensor([[[1.1, 2.1]]]),
            "rat": torch.tensor([[[0.9, 1.9]]]),
        }
        target = torch.tensor([[[0.5, 1.5]]])  # Single target
        mask = torch.ones_like(target)
        similarity_scores = {
            "mouse": torch.tensor([85.0]),  # High similarity
            "rat": torch.tensor([75.0]),
        }

        loss = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores=similarity_scores,
        )

        assert loss.dim() == 0, "Should return scalar"
        assert loss.item() > 0, "Loss should be positive"
        assert torch.isfinite(loss), "Loss should be finite"

    def test_same_species_gets_weight_one(self):
        """Test that same-species head always gets weight 1.0."""
        predictions = {"human": torch.tensor([[[1.0, 2.0]]])}
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.ones_like(target)

        # Compute base loss
        base_loss_value = self.base_loss(predictions["human"], target, mask)

        # Compute multi-head loss (only same species, so should equal base loss)
        loss = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores={},
        )

        assert torch.allclose(loss, base_loss_value), "Same species should have weight 1.0"

    def test_missing_similarity_raises_error(self):
        """Test that missing similarity scores raises error."""
        predictions = {
            "human": torch.tensor([[[1.0, 2.0]]]),
            "mouse": torch.tensor([[[1.1, 2.1]]]),
        }
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.ones_like(target)

        # Missing similarity for mouse
        with pytest.raises(ValueError, match="No similarity score"):
            self.loss_fn(
                predictions=predictions,
                target=target,
                mask=mask,
                input_species="human",
                similarity_scores={},  # Empty - missing mouse
            )

    def test_different_weight_modes(self):
        """Test different conservation weighting modes."""
        predictions = {
            "human": torch.tensor([[[1.0, 2.0]]]),
            "mouse": torch.tensor([[[1.1, 2.1]]]),
        }
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.ones_like(target)
        similarity_scores = {"mouse": torch.tensor([80.0])}

        modes = ["adaptive", "linear", "threshold"]
        losses = {}

        for mode in modes:
            loss_fn = MultiHeadConservationLoss(
                base_loss=PoissonLoss(),
                species_list=["human", "mouse"],
                weight_mode=mode,
                threshold=60.0,
                temperature=10.0,
            )
            losses[mode] = loss_fn(
                predictions=predictions,
                target=target,
                mask=mask,
                input_species="human",
                similarity_scores=similarity_scores,
            )

        # All should be positive and finite
        for mode, loss in losses.items():
            assert torch.isfinite(loss), f"Loss for {mode} should be finite"
            assert loss.item() > 0, f"Loss for {mode} should be positive"

    def test_high_similarity_increases_weight(self):
        """Test that high similarity increases the weight on other heads."""
        predictions = {
            "human": torch.tensor([[[1.0, 2.0]]]),
            "mouse": torch.tensor([[[5.0, 6.0]]]),  # Bad prediction
        }
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.ones_like(target)

        # Low similarity - mouse head should contribute less
        loss_low_sim = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores={"mouse": torch.tensor([30.0])},
        )

        # High similarity - mouse head should contribute more
        loss_high_sim = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores={"mouse": torch.tensor([90.0])},
        )

        # High similarity should give higher total loss (mouse head weighted more)
        assert loss_high_sim > loss_low_sim, "High similarity should increase weight on bad head"

    def test_with_mask(self):
        """Test with masked positions."""
        predictions = {
            "human": torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
            "mouse": torch.tensor([[[1.1, 2.1], [3.1, 4.1]]]),
        }
        target = torch.tensor([[[0.5, 1.5], [2.5, 3.5]]])
        mask = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])  # Mask second position in first bin

        loss = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores={"mouse": torch.tensor([80.0])},
        )

        assert torch.isfinite(loss)
        assert loss.item() > 0

    def test_gradient_flow(self):
        """Test that gradients flow through multi-head loss."""
        predictions = {
            "human": torch.tensor([[[1.0, 2.0]]], requires_grad=True),
            "mouse": torch.tensor([[[1.1, 2.1]]], requires_grad=True),
        }
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.ones_like(target)

        loss = self.loss_fn(
            predictions=predictions,
            target=target,
            mask=mask,
            input_species="human",
            similarity_scores={"mouse": torch.tensor([80.0])},
        )

        loss.backward()

        assert predictions["human"].grad is not None
        assert predictions["mouse"].grad is not None
        assert torch.all(torch.isfinite(predictions["human"].grad))
        assert torch.all(torch.isfinite(predictions["mouse"].grad))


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

    def test_empty_losses(self):
        """Test empty losses dict raises ValueError."""
        with pytest.raises(ValueError, match="No losses provided"):
            aggregate_multispecie_losses({})

    def test_invalid_strategy(self):
        """Test invalid strategy raises ValueError."""
        losses = {"human": torch.tensor(0.5)}

        with pytest.raises(ValueError, match="Unknown strategy"):
            aggregate_multispecie_losses(losses, strategy="invalid")

    def test_single_species(self):
        """Test with single species."""
        losses = {"human": torch.tensor(0.5)}
        total = aggregate_multispecie_losses(losses, strategy="mean")
        assert torch.allclose(total, torch.tensor(0.5))


class TestCreateLossFunction:
    """Test loss function factory."""

    def test_mode1_poisson(self):
        """Test Mode 1: single species with Poisson."""
        loss_fn = create_loss_fn(loss_type="poisson", mode="single-species")

        assert isinstance(loss_fn, PoissonLoss)

    def test_mode2_poisson(self):
        """Test Mode 2: multi species with Poisson."""
        loss_fn = create_loss_fn(loss_type="poisson", mode="multi-species")

        assert isinstance(loss_fn, PoissonLoss)

    def test_mode3_poisson(self):
        """Test Mode 3: multi_all_heads with Poisson."""
        loss_fn = create_loss_fn(
            loss_type="poisson",
            mode="multi_all_heads",
            species_list=["human", "mouse", "rat"],
        )

        assert isinstance(loss_fn, MultiHeadConservationLoss)
        assert isinstance(loss_fn.base_loss, PoissonLoss)
        assert loss_fn.species_list == ["human", "mouse", "rat"]

    def test_mode3_requires_species_list(self):
        """Test Mode 3 requires species_list."""
        with pytest.raises(ValueError, match="species_list required"):
            create_loss_fn(loss_type="poisson", mode="multi_all_heads")

    def test_mode4_not_implemented(self):
        """Test Mode 4 raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="orthologous targets"):
            create_loss_fn(
                loss_type="poisson",
                mode="multi_cross_species",
                species_list=["human", "mouse"],
            )

    def test_invalid_loss_type(self):
        """Test invalid loss type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown loss_type"):
            create_loss_fn(loss_type="invalid", mode="single-species")

    def test_invalid_mode(self):
        """Test invalid mode raises ValueError."""
        with pytest.raises(ValueError, match="Unknown mode"):
            create_loss_fn(loss_type="poisson", mode="invalid")

    def test_custom_parameters_mode3(self):
        """Test creating Mode 3 loss with custom parameters."""
        loss_fn = create_loss_fn(
            loss_type="poisson",
            mode="multi_all_heads",
            species_list=["human", "mouse"],
            conservation_weight_mode="threshold",
            conservation_threshold=70.0,
            conservation_temperature=5.0,
        )

        assert isinstance(loss_fn, MultiHeadConservationLoss)
        assert loss_fn.weight_mode == "threshold"
        assert loss_fn.threshold == 70.0
        assert loss_fn.temperature == 5.0

    def test_mse_mode1(self):
        """Test MSE loss for Mode 1."""
        loss_fn = create_loss_fn(loss_type="mse", mode="single-species")
        assert isinstance(loss_fn, MSELoss)

    def test_mse_mode3(self):
        """Test MSE loss for Mode 3."""
        loss_fn = create_loss_fn(
            loss_type="mse",
            mode="multi_all_heads",
            species_list=["human", "mouse"],
        )
        assert isinstance(loss_fn, MultiHeadConservationLoss)
        assert isinstance(loss_fn.base_loss, MSELoss)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_single_sample(self):
        """Test all functions work with single sample."""
        pred = torch.tensor([[[1.0, 2.0]]])  # (1, 1, 2)
        target = torch.tensor([[[0.5, 1.5]]])

        # Test all loss types
        poisson_loss = PoissonLoss()(pred, target)
        mse_loss = MSELoss()(pred, target)

        assert torch.isfinite(poisson_loss)
        assert torch.isfinite(mse_loss)

    def test_large_batch(self):
        """Test with large batch size."""
        batch_size = 100
        pred = torch.randn(batch_size, 10, 5).abs() + 0.1  # Ensure positive
        target = torch.randn(batch_size, 10, 5).abs()

        poisson_loss = PoissonLoss()(pred, target)
        mse_loss = MSELoss()(pred, target)

        assert torch.isfinite(poisson_loss)
        assert torch.isfinite(mse_loss)
        assert poisson_loss.item() > 0
        assert mse_loss.item() > 0

    def test_all_zeros_mask(self):
        """Test with all-zeros mask."""
        loss_fn = PoissonLoss()
        pred = torch.tensor([[[1.0, 2.0]]])
        target = torch.tensor([[[0.5, 1.5]]])
        mask = torch.zeros_like(target)

        loss = loss_fn(pred, target, mask)

        # With all-zeros mask, loss should be 0 (no valid positions)
        assert torch.allclose(loss, torch.tensor(0.0))
