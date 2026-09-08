"""Tests for :class:`regrex.losses.MaskedMSELoss`.

The load-bearing guarantees: (1) on dense targets it equals ``torch.nn.MSELoss``, and
(2) ``NaN`` target entries (unmeasured multi-task tracks) are dropped from the loss and its
gradient, so a sample trains only through the tracks it measured.
"""

from pathlib import Path

import hydra
import pytest
import torch
from omegaconf import OmegaConf

from regrex.losses import MaskedMSELoss

CONF_LOSS_DIR = Path(__file__).parents[2] / "conf" / "loss"


def test_matches_mseloss_on_dense_targets():
    loss = MaskedMSELoss()
    pred = torch.randn(4, 3, 2)
    target = torch.randn(4, 3, 2)
    torch.testing.assert_close(loss(pred, target), torch.nn.MSELoss()(pred, target))


def test_nan_entries_ignored():
    # A masked target entry must not change the loss vs. dropping it from a dense MSE.
    loss = MaskedMSELoss()
    pred = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    target = torch.tensor([[[1.5, float("nan")]], [[float("nan"), 4.5]]])
    # Only entries (0,0,0) and (1,0,1) are observed: sq errors 0.25 and 0.25 -> mean 0.25.
    torch.testing.assert_close(loss(pred, target), torch.tensor(0.25))


def test_content_mask_combined_with_nan():
    loss = MaskedMSELoss()
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (1, 2, 2)
    target = torch.tensor([[[1.5, 2.5], [float("nan"), 9.0]]])
    mask = torch.tensor([[[True, True], [False, False]]])  # second bin is padding
    # Valid & observed: (0,0,0)->0.25, (0,0,1)->0.25; bin 1 excluded by mask -> mean 0.25.
    torch.testing.assert_close(loss(pred, target, mask=mask), torch.tensor(0.25))


def test_gradient_excludes_masked_entries():
    loss = MaskedMSELoss()
    pred = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    target = torch.tensor([[[1.5, float("nan")]]])
    loss(pred, target).backward()
    # The NaN track contributes no gradient; the observed track does.
    assert pred.grad is not None
    assert pred.grad[0, 0, 1] == 0.0
    assert pred.grad[0, 0, 0] != 0.0


def test_all_masked_batch_returns_finite_zero():
    loss = MaskedMSELoss()
    pred = torch.ones(2, 1, 2, requires_grad=True)
    target = torch.full((2, 1, 2), float("nan"))
    out = loss(pred, target)
    torch.testing.assert_close(out, torch.tensor(0.0))
    out.backward()  # graph-preserving zero, no NaN gradient
    assert torch.isfinite(pred.grad).all()


def test_shape_mismatch_raises():
    loss = MaskedMSELoss()
    with pytest.raises(ValueError, match="matching shapes"):
        loss(torch.randn(2, 1, 2), torch.randn(2, 1, 3))


def test_config_instantiates():
    loss = hydra.utils.instantiate(OmegaConf.load(CONF_LOSS_DIR / "masked_mse.yaml"))
    assert isinstance(loss, MaskedMSELoss)
    assert loss.needs_window_structure is True
