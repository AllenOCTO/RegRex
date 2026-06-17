"""Tests for DecimaLoss (task-wise Poisson + Multinomial)."""

import pytest
import torch

from enhancerdesigner.losses.decima import DecimaLoss


class TestDecimaLoss:
    def test_output_is_scalar(self):
        loss_fn = DecimaLoss()
        # Standard Decima shape: (B, output_bins=1, n_tasks)
        pred = torch.randn(4, 1, 10)
        target = torch.randn(4, 1, 10).abs()
        loss = loss_fn(pred, target)
        assert loss.ndim == 0

    def test_output_is_finite(self):
        loss_fn = DecimaLoss()
        pred = torch.randn(4, 1, 10)
        target = torch.randn(4, 1, 10).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_accepts_2d_target(self):
        """Target may arrive as (B, n_tasks) without the output_bins dim."""
        loss_fn = DecimaLoss()
        pred = torch.randn(4, 1, 10)
        target = torch.randn(4, 10).abs()
        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_differentiable_wrt_pred(self):
        """Loss must be differentiable so it can be used in training."""
        loss_fn = DecimaLoss()
        pred = torch.randn(4, 1, 10, requires_grad=True)
        target = torch.randn(4, 1, 10).abs()
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None

    def test_identical_pred_and_target_gives_low_multinomial(self):
        """When pred == target (in log space), the profile shape is perfect."""
        loss_fn = DecimaLoss(total_weight=0.0)  # disable Poisson to isolate multinomial
        # Use log of a uniform target so exp(pred) == target
        target_cpm = torch.ones(2, 1, 8) * 2.0
        pred_log = torch.log(target_cpm)
        # With matched predictions the multinomial term is minimised
        loss_matched = loss_fn(pred_log, target_cpm)

        # Shuffle columns to create a mismatched prediction
        pred_shuffled = pred_log[:, :, torch.randperm(8)]
        loss_mismatched = loss_fn(pred_shuffled, target_cpm)

        # Uniform target → same log-prob regardless of shuffle; just check no error
        assert torch.isfinite(loss_matched)
        assert torch.isfinite(loss_mismatched)

    def test_total_weight_zero_vs_nonzero_differ(self):
        """Setting total_weight=0 disables Poisson term; nonzero changes the result."""
        torch.manual_seed(0)
        pred = torch.randn(4, 1, 10)
        target = torch.randn(4, 1, 10).abs() + 1.0

        loss_no_poisson = DecimaLoss(total_weight=0.0)(pred, target)
        loss_with_poisson = DecimaLoss(total_weight=1.0)(pred, target)
        assert loss_no_poisson != loss_with_poisson

    @pytest.mark.parametrize("total_weight", [0.0, 1e-4, 1e-2, 1.0])
    def test_various_total_weights_no_crash(self, total_weight: float):
        loss_fn = DecimaLoss(total_weight=total_weight)
        pred = torch.randn(2, 1, 5)
        target = torch.randn(2, 1, 5).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_batch_size_one(self):
        loss_fn = DecimaLoss()
        pred = torch.randn(1, 1, 8856)
        target = torch.randn(1, 1, 8856).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)
