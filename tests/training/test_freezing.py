"""Train/eval modes derived from trainable parameters (:func:`set_train_modes`)."""

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

from regrex.training.freezing import apply_freezing_config, set_train_modes
from regrex.training.two_stage import run_second_stage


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


class _HeadProbe(L.LightningModule):
    """Stage 1 like BaseLightningModule: encoder frozen and, with its Dropout, in eval mode."""

    def __init__(self, learning_rate: float = 1e-3) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.model = nn.Module()
        self.model.encoder = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
        self.model.head = nn.Linear(4, 1)
        self.model.freezing_structure = {"encoder": ["encoder"], "head": ["head"]}
        apply_freezing_config(self.model, {"unfreeze_groups": ["head"]})
        set_train_modes(self.model)

    def training_step(self, batch, _batch_idx):
        x, y = batch
        return F.mse_loss(self.model.head(self.model.encoder(x)), y)

    def configure_optimizers(self):
        return torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.learning_rate)


def test_second_stage_puts_unfrozen_groups_back_in_train_mode(tmp_path):
    def trainer(max_epochs: int) -> L.Trainer:
        return L.Trainer(max_epochs=max_epochs, accelerator="cpu", logger=False, enable_checkpointing=False)

    probe, checkpoint = _HeadProbe(), tmp_path / "stage1.ckpt"
    assert not any(_modes(probe.model.encoder).values())
    stage1 = trainer(0)
    stage1.strategy.connect(probe)
    stage1.save_checkpoint(checkpoint)

    data = L.LightningDataModule.from_datasets(TensorDataset(torch.randn(8, 4), torch.randn(8, 1)), batch_size=4)
    model, _ = run_second_stage(
        stage1_best_ckpt=str(checkpoint),
        module_class=_HeadProbe,
        second_stage_lr=1e-3,
        second_stage_epochs=1,
        unfreeze_groups=["encoder"],
        datamodule=data,
        make_trainer=trainer,
    )
    assert all(_modes(model.model).values())
