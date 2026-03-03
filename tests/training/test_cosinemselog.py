"""Tests for CosineMSELogLoss, focusing on the weight clamping behaviour."""

import pytest
import torch

from enhancerdesigner.losses.cosinemselog import CosineMSELogLoss


class TestCosineMSELogLoss:
    def test_default_weight_is_one(self):
        """With max_weight=1.0 the weight clamp range is [1, 1] → always 1."""
        loss_fn = CosineMSELogLoss(max_weight=1.0)
        pred = torch.randn(4, 10)
        target = torch.randn(4, 10).abs()  # positive
        loss = loss_fn(pred, target)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_max_weight_greater_than_one(self):
        """max_weight > 1 allows the weight to scale up."""
        loss_fn = CosineMSELogLoss(max_weight=5.0)
        pred = torch.randn(4, 10)
        target = torch.randn(4, 10).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_max_weight_less_than_one(self):
        """max_weight < 1 should not crash (lower_bound = max_weight, upper_bound = 1)."""
        loss_fn = CosineMSELogLoss(max_weight=0.5)
        pred = torch.randn(4, 10)
        target = torch.randn(4, 10).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_output_is_differentiable(self):
        loss_fn = CosineMSELogLoss()
        pred = torch.randn(4, 10, requires_grad=True)
        target = torch.randn(4, 10).abs()
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None

    @pytest.mark.parametrize("max_weight", [0.1, 0.5, 1.0, 2.0, 10.0])
    def test_various_max_weights_no_crash(self, max_weight: float):
        """Ensure no runtime error for a range of max_weight values."""
        loss_fn = CosineMSELogLoss(max_weight=max_weight)
        pred = torch.randn(2, 5)
        target = torch.randn(2, 5).abs()
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)
