"""Tests for the model-agnostic scalar readout head."""

import pytest
import torch

from regrex.models.readout_head import ScalarReadoutHead


def test_shape_contract_with_and_without_mask():
    """(B, input_bins, in_channels) [+ optional (B, input_bins) mask] -> (B, 1, C)."""
    head = ScalarReadoutHead(in_channels=8, num_tracks=3, pooling="mean")
    x = torch.randn(4, 10, 8)
    assert head(x).shape == (4, 1, 3)
    mask = torch.ones(4, 10, dtype=torch.bool)
    assert head(x, mask).shape == (4, 1, 3)


def test_flatten_shape_contract():
    """Flatten mode also yields (B, 1, C) after crop/pad + MLP."""
    head = ScalarReadoutHead(in_channels=8, num_tracks=3, pooling="flatten", n_bins=4)
    assert head(torch.randn(2, 10, 8)).shape == (2, 1, 3)


def test_gradients_flow_to_input_and_head():
    """Differentiable: gradients reach both the input and the MLP parameters."""
    head = ScalarReadoutHead(in_channels=6, num_tracks=2, pooling="mean", hidden_sizes=[5])
    x = torch.randn(3, 7, 6, requires_grad=True)
    head(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())


def test_mean_mode_excludes_fill():
    """Masked mean matches a manual mean over content bins only, and differs from unmasked."""
    head = ScalarReadoutHead(in_channels=4, num_tracks=4, pooling="mean")
    x = torch.randn(2, 6, 4)
    mask = torch.tensor([[True, True, True, False, False, False], [True, True, False, False, False, False]])

    # Compare the pooled features directly (independent of the random head weights).
    pooled = head._pool_mean(x, mask, batch=2)
    expected = torch.stack([x[b, mask[b]].mean(dim=0) for b in range(2)])
    torch.testing.assert_close(pooled, expected)

    unmasked = head._pool_mean(x, None, batch=2)
    assert not torch.allclose(pooled, unmasked)


def test_mean_mode_unmasked_equals_plain_and_allones_mean():
    """Unmasked mean == plain mean == masked mean with an all-ones mask (paths agree)."""
    head = ScalarReadoutHead(in_channels=4, num_tracks=1, pooling="mean")
    x = torch.randn(3, 6, 4)
    unmasked = head._pool_mean(x, None, batch=3)
    all_true = torch.ones(3, 6, dtype=torch.bool)
    torch.testing.assert_close(unmasked, x.mean(dim=1))
    torch.testing.assert_close(unmasked, head._pool_mean(x, all_true, batch=3))


def test_mean_mode_no_hardcoded_bin_count():
    """The same mean-mode module runs on two different input_bins without error."""
    head = ScalarReadoutHead(in_channels=5, num_tracks=2, pooling="mean")
    assert head(torch.randn(1, 3, 5)).shape == (1, 1, 2)
    assert head(torch.randn(1, 50, 5)).shape == (1, 1, 2)


def test_flatten_zeroes_fill_bins():
    """Flatten zeroes masked positions so they contribute nothing to the flattened vector."""
    head = ScalarReadoutHead(in_channels=3, num_tracks=1, pooling="flatten", n_bins=4)
    x = torch.randn(1, 4, 3)
    mask = torch.tensor([[True, True, False, False]])

    flat = head._pool_flatten(x, mask, batch=1, channels=3)
    expected = (x * mask.unsqueeze(-1)).reshape(1, 4 * 3)
    torch.testing.assert_close(flat, expected)
    # The two masked bins (channels 6:12) are exactly zero.
    torch.testing.assert_close(flat[:, 6:], torch.zeros(1, 6))


def test_flatten_preserves_position():
    """Permuting a content bin changes the flattened output (position is preserved)."""
    head = ScalarReadoutHead(in_channels=3, num_tracks=1, pooling="flatten", n_bins=4)
    x = torch.randn(1, 4, 3)
    permuted = x[:, [1, 0, 2, 3], :]
    out = head(x)
    out_permuted = head(permuted)
    assert not torch.allclose(out, out_permuted)


def test_flatten_crop_and_pad_to_n_bins():
    """Center-crop when input_bins > n_bins and center-pad when input_bins < n_bins, both -> (B, n_bins*in_channels)."""
    head = ScalarReadoutHead(in_channels=2, num_tracks=1, pooling="flatten", n_bins=3)
    # crop: input_bins=5 -> center 3 bins
    cropped = head._pool_flatten(torch.arange(5 * 2, dtype=torch.float32).reshape(1, 5, 2), None, 1, 2)
    torch.testing.assert_close(cropped, torch.arange(2, 8, dtype=torch.float32).reshape(1, 6))
    # pad: input_bins=1 -> centered in 3 bins (zeros around it)
    padded = head._pool_flatten(torch.ones(1, 1, 2), None, 1, 2)
    torch.testing.assert_close(padded, torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]]))


def test_flatten_crop_warns_on_content_loss(caplog):
    """input_bins > n_bins center-crops (dropping edge bins) and logs a warning."""
    head = ScalarReadoutHead(in_channels=2, num_tracks=1, pooling="flatten", n_bins=3)
    with caplog.at_level("WARNING", logger="regrex.models.readout_head"):
        out = head(torch.randn(1, 5, 2))
    assert out.shape == (1, 1, 1)
    assert "center-crops" in caplog.text


def test_flatten_crop_warns_only_once_per_instance(caplog):
    """The crop warning fires once per instance, not on every forward (log-flood guard)."""
    head = ScalarReadoutHead(in_channels=2, num_tracks=1, pooling="flatten", n_bins=3)
    with caplog.at_level("WARNING", logger="regrex.models.readout_head"):
        head(torch.randn(1, 5, 2))
        head(torch.randn(1, 5, 2))
    assert caplog.text.count("center-crops") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_flatten_bin_mask_moved_to_x_device():
    """flatten pooling moves a CPU bin_mask onto x.device (regression for device mismatch)."""
    head = ScalarReadoutHead(in_channels=2, num_tracks=1, pooling="flatten", n_bins=3).cuda()
    x = torch.randn(2, 3, 2, device="cuda")
    mask = torch.ones(2, 3, dtype=torch.bool)  # deliberately left on CPU
    out = head(x, mask)
    assert out.device.type == "cuda"
    assert out.shape == (2, 1, 1)


def test_invalid_pooling_raises():
    with pytest.raises(ValueError, match="pooling must be one of"):
        ScalarReadoutHead(in_channels=4, num_tracks=2, pooling="attention")


def test_flatten_requires_n_bins():
    with pytest.raises(ValueError, match="requires a positive n_bins"):
        ScalarReadoutHead(in_channels=4, num_tracks=2, pooling="flatten")


def test_invalid_activation_raises():
    with pytest.raises(ValueError, match="activation must be one of"):
        ScalarReadoutHead(in_channels=4, num_tracks=2, hidden_sizes=[8], activation="tanh")


def test_wrong_channel_dim_raises():
    head = ScalarReadoutHead(in_channels=8, num_tracks=2, pooling="mean")
    with pytest.raises(ValueError, match="channel dim"):
        head(torch.randn(2, 5, 7))


def test_wrong_mask_shape_raises():
    head = ScalarReadoutHead(in_channels=4, num_tracks=2, pooling="mean")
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
    head = ScalarReadoutHead(in_channels=in_channels, num_tracks=num_tracks, pooling="mean", hidden_sizes=[8])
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
