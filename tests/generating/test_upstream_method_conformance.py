"""Bounded differential checks against the installed, pinned optimization methods."""

import pytest
import torch
from ledidi import Ledidi

from regrex.generating.generator import LedidiWithCallback
from regrex.utils.sequence_encoding import seq_to_one_hot_torch


class _PositionOracle(torch.nn.Module):
    """A differentiable, nonconstant output so updates exercise real gradients."""

    def __init__(self):
        super().__init__()
        self.register_buffer("coefficients", torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) / 32)

    def forward(self, x):
        return (x * self.coefficients).sum(dim=(1, 2)).unsqueeze(1)


@pytest.mark.parametrize("explicit_content", [False, True])
@pytest.mark.parametrize("seed", [0, 7, 23])
def test_ledidi_matches_upstream_without_regrex_extensions(seed, explicit_content):
    x = seq_to_one_hot_torch("ACGTACGT").unsqueeze(0)
    target = torch.tensor([[7.0]])
    kwargs = {
        "shape": (4, 8),
        "max_iter": 12,
        "batch_size": 4,
        "lr": 0.3,
        "l": 0.01,
        "eps": 0.1,
        "return_history": True,
        "verbose": False,
    }
    torch.manual_seed(seed)
    upstream = Ledidi(_PositionOracle(), **kwargs)
    expected, upstream_history = upstream.fit_transform(x, target)
    torch.manual_seed(seed)
    adapter = LedidiWithCallback(_PositionOracle(), min_improvement=0, **kwargs)
    actual, history = adapter.fit_transform(
        x, target, content_mask=torch.ones((1, 8), dtype=torch.bool) if explicit_content else None
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(adapter.weights, upstream.weights, atol=0, rtol=0)
    assert torch.count_nonzero(adapter.weights).item() > 0
    torch.testing.assert_close(
        torch.tensor(history["total_loss"]), torch.tensor(upstream_history["total_loss"]), atol=0, rtol=0
    )
    assert len({float(loss) for loss in history["total_loss"]}) > 1
