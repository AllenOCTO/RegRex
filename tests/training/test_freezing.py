"""Train/eval modes derived from trainable parameters (:func:`set_train_modes`)."""

import torch.nn as nn

from regrex.training.freezing import apply_freezing_config, set_train_modes


class _Net(nn.Module):
    """DilatedCNN-like layout: a parameterless Dropout beside the backbone, not inside it."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 3)
        self.bn = nn.BatchNorm1d(4)
        self.drop = nn.Dropout(0.5)
        self.block = nn.Sequential(nn.Conv1d(4, 4, 1), nn.Dropout(0.5))
        self.head = nn.Sequential(nn.Linear(4, 2), nn.Dropout(0.5))

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return {"backbone": ["conv", "bn", "block"], "head": ["head"]}


def _modes(model: nn.Module) -> dict[str, bool]:
    return {name: module.training for name, module in model.named_modules()}


def test_head_only_freezing_keeps_every_frozen_or_unattributed_module_in_eval():
    model = _Net().eval()  # a loaded checkpoint arrives in eval mode
    apply_freezing_config(model, {"unfreeze_groups": ["head"]})
    set_train_modes(model)
    assert {name for name, training in _modes(model).items() if training} == {"", "head", "head.0", "head.1"}


def test_freeze_groups_trains_everything_outside_the_frozen_groups():
    model = _Net().eval()
    apply_freezing_config(model, {"freeze_groups": ["block"], "freezing_structure": {"block": ["block"]}})
    set_train_modes(model)
    assert not any(_modes(model.block).values())
    # ``drop`` sits under a partially frozen parent, so it cannot be attributed to either part.
    assert {name for name, training in _modes(model).items() if not training} == {"block", "block.0", "block.1", "drop"}


def test_wholly_trainable_model_returns_to_train_mode():
    model = _Net().eval()
    set_train_modes(model)
    assert all(_modes(model).values())
