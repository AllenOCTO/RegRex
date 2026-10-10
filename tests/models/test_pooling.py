"""Tests for the differentiable masked pooling primitive and pooling strategies."""

import pytest
import torch

from regrex.models.pooling import (
    AdaptiveAvgPoolFlatten,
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("length", "value"), [(1024, 100.0), (131072, 1.0)])
def test_reduced_precision_sums_and_counts_do_not_overflow(dtype, length, value):
    x = torch.full((1, 2, length), value, dtype=dtype, requires_grad=True)
    mask = torch.ones(1, 1, length, dtype=torch.bool)
    result = masked_mean(x, mask, dim=-1, keepdim=True)
    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.full((1, 2, 1), value, dtype=dtype))
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1 / length))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("valid_length", [1024, 768, 0])
def test_masked_mean_under_autocast_matches_fp32_reference(device, dtype, valid_length):
    x = torch.full((1, 1024, 1), 100.0, device=device, requires_grad=True)
    weight = torch.ones(1, 1, device=device, requires_grad=True)
    mask = torch.arange(1024, device=device).view(1, 1024, 1) < valid_length
    with torch.autocast(device_type=device, dtype=dtype):
        features = torch.nn.functional.linear(x, weight)
        assert features.dtype == dtype
        result = masked_mean(features, mask, dim=1)
    reference = (features.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    torch.testing.assert_close(result, reference.to(dtype))
    assert torch.isfinite(result).all()
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()
    expected_grad = mask.expand_as(x).float() / max(valid_length, 1)
    torch.testing.assert_close(x.grad, expected_grad, rtol=1e-2, atol=1e-6)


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

_STRATEGIES = [MeanPool(), FlattenPool(2), CenterCropPool(2), AdaptiveAvgPoolFlatten(3)]


class TestFeatureDim:
    def test_mean(self):
        assert MeanPool().feature_dim(8) == 8  # bins collapse -> in_channels

    def test_flatten(self):
        assert FlattenPool(3).feature_dim(8) == 24  # n_bins * in_channels

    def test_center_crop(self):
        assert CenterCropPool(2).feature_dim(8) == 16

    def test_adaptive(self):
        assert AdaptiveAvgPoolFlatten(4).feature_dim(8) == 32  # output_bins * in_channels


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
        assert FlattenPool(4)(torch.randn(2, 4, 8)).shape == (2, 32)  # fixed-length: input_bins == n_bins

    def test_preserves_position(self):
        x = torch.randn(1, 4, 3)
        assert not torch.allclose(FlattenPool(4)(x), FlattenPool(4)(x[:, [1, 0, 2, 3], :]))

    def test_raises_when_input_bins_mismatch(self):
        # Fixed-length: fail loudly instead of silently cropping (longer) or padding (shorter).
        with pytest.raises(ValueError, match="fixed-length"):
            FlattenPool(3)(torch.randn(1, 5, 2))
        with pytest.raises(ValueError, match="fixed-length"):
            FlattenPool(3)(torch.randn(1, 1, 2))

    def test_raises_on_bin_mask(self):
        with pytest.raises(ValueError, match="bin_mask"):
            FlattenPool(4)(torch.randn(1, 4, 3), torch.ones(1, 4, dtype=torch.bool))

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


class TestAdaptiveAvgPoolFlatten:
    def test_resamples_any_length_to_fixed_size(self):
        p = AdaptiveAvgPoolFlatten(4)
        assert p(torch.randn(2, 7, 8)).shape == (2, 32)  # downsample
        assert p(torch.randn(2, 3, 8)).shape == (2, 32)  # upsample a short input

    def test_requires_positive_output_bins(self):
        with pytest.raises(ValueError, match="output_bins"):
            AdaptiveAvgPoolFlatten(0)

    @pytest.mark.parametrize(
        ("valid_bins", "padding", "output_bins"),
        [
            (1, (1, 1), 1),
            (3, (1, 1), 2),
            (3, (2, 2), 4),
            (5, (3, 3), 3),
        ],
    )
    def test_padding_invariance(self, valid_bins, padding, output_bins):
        """The same biological bins pool identically in larger centered frames."""
        torch.manual_seed(valid_bins * 10 + output_bins)
        content = torch.randn(valid_bins, 4)
        expected = AdaptiveAvgPoolFlatten(output_bins)(content.unsqueeze(0))

        left, right = padding
        padded = torch.randn(1, left + valid_bins + right, 4) * 100
        padded[:, left : left + valid_bins] = content
        mask = torch.zeros(1, padded.size(1), dtype=torch.bool)
        mask[:, left : left + valid_bins] = True

        actual = AdaptiveAvgPoolFlatten(output_bins)(padded, mask)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_no_padding_output_bins_equal_input_bins_matches_flatten(self):
        x = torch.randn(3, 5, 4)
        mask = torch.ones(3, 5, dtype=torch.bool)
        actual = AdaptiveAvgPoolFlatten(output_bins=5)(x, mask)
        torch.testing.assert_close(actual, x.reshape(3, 20), rtol=1e-6, atol=1e-7)

    def test_batch_composition_invariance(self):
        frame = torch.randn(2, 9, 3) * 100
        mask = torch.zeros(2, 9, dtype=torch.bool)
        content_a = torch.randn(3, 3)
        content_b = torch.randn(5, 3)
        frame[0, 3:6] = content_a
        frame[1, 2:7] = content_b
        mask[0, 3:6] = True
        mask[1, 2:7] = True
        pooling = AdaptiveAvgPoolFlatten(4)

        alone = pooling(frame[:1], mask[:1])
        batched = pooling(frame, mask)

        torch.testing.assert_close(batched[0], alone[0], rtol=1e-6, atol=1e-7)
        assert batched.shape == (2, 3 * 4)

    def test_masked_pooling_preserves_gradients(self):
        x = torch.randn(2, 7, 3, requires_grad=True)
        mask = torch.tensor(
            [[False, True, True, True, False, False, False], [False, True, True, True, True, True, False]]
        )
        AdaptiveAvgPoolFlatten(4)(x, mask).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    @pytest.mark.parametrize(
        "mask",
        [
            torch.zeros(1, 4, dtype=torch.bool),
            torch.tensor([[True, False, True, False]]),
        ],
    )
    def test_rejects_empty_or_disjoint_span(self, mask):
        with pytest.raises(ValueError, match="non-empty|contiguous"):
            AdaptiveAvgPoolFlatten(2)(torch.randn(1, 4, 3), mask)

    def test_rejects_wrong_mask_shape_or_dtype(self):
        pooling = AdaptiveAvgPoolFlatten(2)
        with pytest.raises(ValueError, match="bin_mask shape"):
            pooling(torch.randn(1, 4, 3), torch.ones(1, 3, dtype=torch.bool))
        with pytest.raises(ValueError, match="dtype bool"):
            pooling(torch.randn(1, 4, 3), torch.ones(1, 4))


@pytest.mark.parametrize("pooling", _STRATEGIES)
def test_all_are_pooling_strategy_and_differentiable(pooling):
    assert isinstance(pooling, PoolingStrategy)
    x = torch.randn(3, 2, 6, requires_grad=True)
    pooling(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


class TestCheckInputBins:
    """One bin-count rule per strategy, shared by forward() and the head builder."""

    def test_flatten_requires_exact_count(self):
        FlattenPool(3).check_input_bins(3)
        with pytest.raises(ValueError, match=r"input_bins \(4\) must equal n_bins \(3\)"):
            FlattenPool(3).check_input_bins(4)

    def test_rule_runs_from_constructor_params_without_building(self):
        FlattenPool.check_bins(3, n_bins=3)
        with pytest.raises(ValueError, match=r"input_bins \(4\) must equal n_bins \(3\)"):
            FlattenPool.check_bins(4, n_bins=3)
        with pytest.raises(ValueError, match=r"input_bins \(2\) >= n_bins \(3\)"):
            CenterCropPool.check_bins(2, n_bins=3)
        MeanPool.check_bins(17)
        with pytest.raises(ValueError, match=r"FlattenPool requires n_bins >= 1, got 0"):
            FlattenPool.check_params(n_bins=0)
        with pytest.raises(ValueError, match=r"AdaptiveAvgPoolFlatten requires output_bins >= 1, got None"):
            AdaptiveAvgPoolFlatten.check_params()

    def test_center_crop_requires_minimum_count(self):
        CenterCropPool(3).check_input_bins(5)
        with pytest.raises(ValueError, match=r"input_bins \(2\) >= n_bins \(3\)"):
            CenterCropPool(3).check_input_bins(2)

    @pytest.mark.parametrize("pooling", [MeanPool(), AdaptiveAvgPoolFlatten(2)])
    @pytest.mark.parametrize("input_bins", [1, 3, 17])
    def test_bin_agnostic_strategies_accept_any_count(self, pooling, input_bins):
        pooling.check_input_bins(input_bins)

    @pytest.mark.parametrize("pooling", [FlattenPool(3), CenterCropPool(3)])
    def test_forward_raises_the_check_message(self, pooling):
        with pytest.raises(ValueError) as declared:
            pooling.check_input_bins(2 if isinstance(pooling, CenterCropPool) else 4)
        bins = 2 if isinstance(pooling, CenterCropPool) else 4
        with pytest.raises(ValueError) as forward:
            pooling(torch.randn(1, bins, 5))
        assert str(forward.value) == str(declared.value)

    def test_only_flatten_declares_auto_bins(self):
        assert FlattenPool.auto_params == ("n_bins",)
        assert MeanPool.auto_params == CenterCropPool.auto_params == AdaptiveAvgPoolFlatten.auto_params == ()


def test_center_crop_pool_keeps_the_central_bins_for_odd_differences() -> None:
    x = torch.arange(16, dtype=torch.float32).view(1, 16, 1).expand(1, 16, 2).clone()
    assert CenterCropPool(7)(x).view(7, 2)[:, 0].tolist() == list(range(4, 11))
    assert CenterCropPool(1)(x).view(1, 2)[:, 0].tolist() == [7.0]
