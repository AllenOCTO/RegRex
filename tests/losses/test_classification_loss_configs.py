"""Tests for the classification loss configs (cross_entropy, bce).

These losses plug into the existing training pipeline where predictions and
targets reach ``loss_fn`` as ``(N, C)`` tensors (see
``regrex.training.batch_utils.select_valid_bins``). Classification labels are
carried through the standard ``target`` tensor as one-hot (multiclass) or
multi-hot (multi-label) floats, so no pipeline changes are required.
"""

from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

CONF_LOSS_DIR = Path(__file__).parents[2] / "conf" / "loss"


def _instantiate_loss(config_name: str) -> torch.nn.Module:
    """Load ``conf/loss/<config_name>.yaml`` and instantiate the loss module."""
    cfg = OmegaConf.load(CONF_LOSS_DIR / f"{config_name}.yaml")
    return hydra.utils.instantiate(cfg)


class TestCrossEntropyConfig:
    def test_instantiates_cross_entropy(self):
        loss_fn = _instantiate_loss("cross_entropy")
        assert isinstance(loss_fn, torch.nn.CrossEntropyLoss)
        assert loss_fn.reduction == "mean"

    def test_runs_on_one_hot_targets(self):
        """Logits (N, C) + one-hot float targets (N, C) → finite, differentiable scalar."""
        loss_fn = _instantiate_loss("cross_entropy")
        logits = torch.randn(8, 5, requires_grad=True)
        classes = torch.randint(0, 5, (8,))
        one_hot = torch.nn.functional.one_hot(classes, num_classes=5).float()

        loss = loss_fn(logits, one_hot)
        loss.backward()

        assert loss.ndim == 0
        assert torch.isfinite(loss)
        assert logits.grad is not None

    def test_one_hot_matches_class_index_targets(self):
        """One-hot float targets give the same CE as integer class-index targets."""
        loss_fn = _instantiate_loss("cross_entropy")
        logits = torch.randn(8, 5)
        classes = torch.randint(0, 5, (8,))
        one_hot = torch.nn.functional.one_hot(classes, num_classes=5).float()

        torch.testing.assert_close(loss_fn(logits, one_hot), loss_fn(logits, classes))


class TestBCEConfig:
    def test_instantiates_bce_with_logits(self):
        loss_fn = _instantiate_loss("bce")
        assert isinstance(loss_fn, torch.nn.BCEWithLogitsLoss)
        assert loss_fn.reduction == "mean"

    def test_runs_on_multi_hot_targets(self):
        """Logits (N, C) + multi-hot float targets (N, C) → finite, differentiable scalar."""
        loss_fn = _instantiate_loss("bce")
        logits = torch.randn(8, 4, requires_grad=True)
        multi_hot = (torch.rand(8, 4) > 0.5).float()

        loss = loss_fn(logits, multi_hot)
        loss.backward()

        assert loss.ndim == 0
        assert torch.isfinite(loss)
        assert logits.grad is not None
