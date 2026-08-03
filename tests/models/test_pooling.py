"""Tests for the differentiable masked pooling primitive and pooling strategies."""

import pytest
import torch

from regrex.models.pooling import (
    AdaptiveAvgPool,
    CenterCropPool,
    FlattenPool,
    MeanPool,
    PoolingStrategy,
    masked_mean,
)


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


# ---------------------------------------------------------------------------
# Pooling strategies: (B, input_bins, in_channels) -> (B, feature_dim)
# ---------------------------------------------------------------------------

_STRATEGIES = [MeanPool(), FlattenPool(2), CenterCropPool(2), AdaptiveAvgPool(3)]


class TestFeatureDim:
    def test_mean(self):
        assert MeanPool().feature_dim(8) == 8  # bins collapse -> in_channels

    def test_flatten(self):
        assert FlattenPool(3).feature_dim(8) == 24  # n_bins * in_channels

    def test_center_crop(self):
        assert CenterCropPool(2).feature_dim(8) == 16

    def test_adaptive(self):
        assert AdaptiveAvgPool(4).feature_dim(8) == 32  # output_bins * in_channels


class TestMeanPool:
    def test_shape(self):
        assert MeanPool()(torch.randn(4, 10, 8)).shape == (4, 8)

    def test_excludes_fill(self):
        x = torch.randn(2, 6, 4)
        mask = torch.tensor([[True, True, True, False, False, False], [True, True, False, False, False, False]])
        pooled = MeanPool()(x, mask)
        expected = torch.stack([x[b, mask[b]].mean(dim=0) for b in range(2)])
        torch.testing.assert_close(pooled, expected)
        assert not torch.allclose(pooled, MeanPool()(x))

    def test_unmasked_equals_plain_and_all_ones(self):
        x = torch.randn(3, 6, 4)
        p = MeanPool()
        torch.testing.assert_close(p(x, None), x.mean(dim=1))
        torch.testing.assert_close(p(x, None), p(x, torch.ones(3, 6, dtype=torch.bool)))

    def test_any_bin_count(self):
        p = MeanPool()
        assert p(torch.randn(1, 3, 5)).shape == (1, 5)
        assert p(torch.randn(1, 50, 5)).shape == (1, 5)


class TestFlattenPool:
    def test_shape(self):
        assert FlattenPool(4)(torch.randn(2, 10, 8)).shape == (2, 32)

    def test_zeroes_fill_bins(self):
        x = torch.randn(1, 4, 3)
        mask = torch.tensor([[True, True, False, False]])
        flat = FlattenPool(4)(x, mask)
        torch.testing.assert_close(flat, (x * mask.unsqueeze(-1)).reshape(1, 12))
        torch.testing.assert_close(flat[:, 6:], torch.zeros(1, 6))  # the two masked bins are zero

    def test_preserves_position(self):
        x = torch.randn(1, 4, 3)
        assert not torch.allclose(FlattenPool(4)(x), FlattenPool(4)(x[:, [1, 0, 2, 3], :]))

    def test_center_crop_and_pad(self):
        cropped = FlattenPool(3)(torch.arange(5 * 2, dtype=torch.float32).reshape(1, 5, 2))  # crop 5 -> center 3
        torch.testing.assert_close(cropped, torch.arange(2, 8, dtype=torch.float32).reshape(1, 6))
        padded = FlattenPool(3)(torch.ones(1, 1, 2))  # pad 1 -> centered in 3
        torch.testing.assert_close(padded, torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]))

    def test_crop_warns_only_once_per_instance(self, caplog):
        p = FlattenPool(3)
        with caplog.at_level("WARNING", logger="regrex.models.pooling"):
            p(torch.randn(1, 5, 2))
            p(torch.randn(1, 5, 2))
        assert caplog.text.count("center-crops") == 1

    def test_requires_positive_n_bins(self):
        with pytest.raises(ValueError, match="n_bins"):
            FlattenPool(0)


class TestCenterCropPool:
    def test_crop_and_flatten(self):
        cropped = CenterCropPool(3)(torch.arange(5 * 2, dtype=torch.float32).reshape(1, 5, 2))
        torch.testing.assert_close(cropped, torch.arange(2, 8, dtype=torch.float32).reshape(1, 6))

    def test_errors_when_input_shorter_than_n_bins(self):
        with pytest.raises(ValueError, match="input_bins"):
            CenterCropPool(4)(torch.randn(1, 2, 3))

    def test_requires_positive_n_bins(self):
        with pytest.raises(ValueError, match="n_bins"):
            CenterCropPool(-1)


class TestAdaptiveAvgPool:
    def test_resamples_any_length_to_fixed_size(self):
        p = AdaptiveAvgPool(4)
        assert p(torch.randn(2, 7, 8)).shape == (2, 32)  # downsample
        assert p(torch.randn(2, 3, 8)).shape == (2, 32)  # upsample a short input

    def test_requires_positive_output_bins(self):
        with pytest.raises(ValueError, match="output_bins"):
            AdaptiveAvgPool(0)


@pytest.mark.parametrize("pooling", _STRATEGIES)
def test_all_are_pooling_strategy_and_differentiable(pooling):
    assert isinstance(pooling, PoolingStrategy)
    x = torch.randn(3, 5, 6, requires_grad=True)
    pooling(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
