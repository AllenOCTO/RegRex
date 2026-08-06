"""Tests for the model-agnostic scalar readout head.

The head's job is: validate the input, delegate the bin-axis collapse to a
:class:`~regrex.models.pooling.PoolingStrategy`, size its MLP from the strategy's
``feature_dim``, and return ``(B, 1, C)``. Pooling behaviour itself is covered by
``tests/models/test_pooling.py``.
"""

import pytest
import torch

from regrex.models.pooling import FlattenPool, MeanPool
from regrex.models.readout_head import ScalarReadoutHead


def test_shape_contract_with_and_without_mask():
    """(B, input_bins, in_channels) [+ optional (B, input_bins) mask] -> (B, 1, C)."""
    head = ScalarReadoutHead(in_channels=8, num_tracks=3, pooling=MeanPool())
    x = torch.randn(4, 10, 8)
    assert head(x).shape == (4, 1, 3)
    assert head(x, torch.ones(4, 10, dtype=torch.bool)).shape == (4, 1, 3)


def test_flatten_pooling_shape_contract():
    """A flatten pooling strategy also yields (B, 1, C)."""
    head = ScalarReadoutHead(in_channels=8, num_tracks=3, pooling=FlattenPool(4))
    assert head(torch.randn(2, 4, 8)).shape == (2, 1, 3)  # FlattenPool is fixed-length: input_bins == n_bins


def test_head_is_sized_from_pooling_feature_dim():
    """The MLP input width comes from pooling.feature_dim(in_channels)."""
    assert ScalarReadoutHead(8, 3, pooling=MeanPool()).head.in_features == 8
    assert ScalarReadoutHead(8, 3, pooling=FlattenPool(4)).head.in_features == 32


def test_gradients_flow_to_input_and_head():
    """Differentiable: gradients reach both the input and the MLP parameters."""
    head = ScalarReadoutHead(in_channels=6, num_tracks=2, pooling=MeanPool(), hidden_sizes=[5])
    x = torch.randn(3, 7, 6, requires_grad=True)
    head(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_mean_pooling_no_hardcoded_bin_count():
    """A mean-pooling head runs on two different input_bins without error."""
    head = ScalarReadoutHead(in_channels=5, num_tracks=2, pooling=MeanPool())
    assert head(torch.randn(1, 3, 5)).shape == (1, 1, 2)
    assert head(torch.randn(1, 50, 5)).shape == (1, 1, 2)


def test_rejects_non_pooling_strategy():
    with pytest.raises(ValueError, match="PoolingStrategy"):
        ScalarReadoutHead(in_channels=4, num_tracks=2, pooling="mean")  # type: ignore[arg-type]


def test_invalid_activation_raises():
    with pytest.raises(ValueError, match="activation must be one of"):
        ScalarReadoutHead(in_channels=4, num_tracks=2, pooling=MeanPool(), hidden_sizes=[8], activation="tanh")


def test_wrong_rank_raises():
    head = ScalarReadoutHead(in_channels=4, num_tracks=2, pooling=MeanPool())
    with pytest.raises(ValueError, match="rank 3"):
        head(torch.randn(2, 4))


def test_wrong_channel_dim_raises():
    head = ScalarReadoutHead(in_channels=8, num_tracks=2, pooling=MeanPool())
    with pytest.raises(ValueError, match="channel dim"):
        head(torch.randn(2, 5, 7))


def test_wrong_mask_shape_raises():
    head = ScalarReadoutHead(in_channels=4, num_tracks=2, pooling=MeanPool())
    with pytest.raises(ValueError, match="bin_mask shape"):
        head(torch.randn(2, 5, 4), torch.ones(2, 6, dtype=torch.bool))


@pytest.mark.parametrize(
    ("loss_fn", "num_tracks", "target"),
    [
        ("mse", 3, lambda b: torch.randn(b, 1, 3)),
        ("cross_entropy", 4, lambda b: torch.randint(0, 4, (b,))),
        ("bce", 2, lambda b: (torch.rand(b, 1, 2) > 0.5).float()),
    ],
)
def test_trains_on_toy_target(loss_fn, num_tracks, target):
    """End-to-end: loss decreases over a few steps for regression and classification."""
    torch.manual_seed(0)
    batch, length, in_channels = 16, 5, 6
    head = ScalarReadoutHead(in_channels=in_channels, num_tracks=num_tracks, pooling=MeanPool(), hidden_sizes=[8])
    x = torch.randn(batch, length, in_channels)
    y = target(batch)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)

    def compute_loss() -> torch.Tensor:
        pred = head(x)  # (B, 1, C)
        if loss_fn == "mse":
            return torch.nn.functional.mse_loss(pred, y)
        if loss_fn == "bce":
            return torch.nn.functional.binary_cross_entropy_with_logits(pred, y)
        return torch.nn.functional.cross_entropy(pred.squeeze(1), y)  # (B, C) vs (B,)

    initial = compute_loss().item()
    for _ in range(30):
        opt.zero_grad()
        loss = compute_loss()
        loss.backward()
        opt.step()
    assert loss.item() < initial
