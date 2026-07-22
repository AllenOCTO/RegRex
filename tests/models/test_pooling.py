"""Tests for the differentiable masked pooling primitive."""

import pytest
import torch

from regrex.models.pooling import masked_mean


def test_matches_manual_real_only_mean():
    """masked_mean equals the plain mean over the unmasked positions only."""
    x = torch.tensor([[1.0, 2.0, 3.0, 100.0]])
    mask = torch.tensor([[True, True, True, False]])
    result = masked_mean(x, mask, dim=1)
    torch.testing.assert_close(result, torch.tensor([2.0]))


def test_broadcasts_position_mask_across_channels():
    """A (B, 1, L) mask reduces features (B, C, L) over L, excluding fill."""
    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    content = torch.tensor([[True, True, False, False], [True, False, False, False]])
    mask = content.unsqueeze(1)  # (B, 1, L)

    result = masked_mean(x, mask, dim=2)  # (B, C)

    expected = torch.stack([x[b, :, content[b]].mean(dim=1) for b in range(x.size(0))])
    torch.testing.assert_close(result, expected)


def test_broadcasted_mask_counts_reduced_channels():
    """Broadcast positions count once per channel when reducing the channel axis."""
    x = torch.ones(1, 3, 2)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    torch.testing.assert_close(masked_mean(x, mask, dim=1), torch.ones(1, 2))


def test_all_true_mask_equals_plain_mean():
    """With every position kept, masked_mean reduces to the plain mean."""
    x = torch.randn(2, 5, 7)
    mask = torch.ones(2, 1, 7, dtype=torch.bool)
    torch.testing.assert_close(masked_mean(x, mask, dim=2), x.mean(dim=2))


def test_empty_mask_returns_zero_not_nan():
    """All-fill slices clamp the denominator to 1 and return 0 (defensive guard)."""
    x = torch.randn(1, 3, 4)
    mask = torch.zeros(1, 1, 4, dtype=torch.bool)
    result = masked_mean(x, mask, dim=2)
    torch.testing.assert_close(result, torch.zeros(1, 3))
    assert torch.isfinite(result).all()


def test_keepdim_preserves_reduced_axis():
    x = torch.randn(2, 3, 4)
    mask = torch.ones(2, 1, 4, dtype=torch.bool)
    assert masked_mean(x, mask, dim=2, keepdim=True).shape == (2, 3, 1)


def test_gradients_flow_through_values():
    """masked_mean is differentiable w.r.t. x (no host-sync ops break the graph)."""
    x = torch.randn(1, 4, requires_grad=True)
    mask = torch.tensor([[True, True, False, False]])
    masked_mean(x, mask, dim=1).backward()
    # Only unmasked positions receive gradient (1/2 each); fill positions get 0.
    torch.testing.assert_close(x.grad, torch.tensor([[0.5, 0.5, 0.0, 0.0]]))


def test_out_of_range_dim_raises_value_error():
    x = torch.randn(2, 3)
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="dim 2 out of range"):
        masked_mean(x, mask, dim=2)


def test_non_broadcastable_mask_raises_value_error():
    x = torch.randn(2, 3)
    mask = torch.ones(2, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="cannot broadcast"):
        masked_mean(x, mask, dim=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed-device test needs CUDA")
def test_mask_moved_to_x_device():
    """A mask on a different device than x is moved onto x's device rather than erroring."""
    x = torch.randn(2, 4, device="cuda")
    mask = torch.ones(2, 4, dtype=torch.bool)  # on CPU
    result = masked_mean(x, mask, dim=1)
    assert result.is_cuda
