"""Tests for two-stage finetuning: preflight validation, run_second_stage, _instantiate_callbacks."""

import lightning as L
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from regrex.training.two_stage import run_second_stage


class _Model(nn.Module):
    """Tiny backbone+head model exposing a freezing_structure (encoder / head)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.head = nn.Linear(4, 1)

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        return {"encoder": ["encoder"], "head": ["head"]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class _TwoStageLit(L.LightningModule):
    """Minimal module that mirrors the two-stage contract: a `.model`, a `learning_rate`
    override via load_from_checkpoint, and a frozen encoder by default (Stage 1)."""

    def __init__(self, learning_rate: float = 1e-3) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = _Model()
        self.learning_rate = learning_rate
        for p in self.model.encoder.parameters():  # Stage-1 default: encoder frozen
            p.requires_grad = False

    def training_step(self, batch, _batch_idx):
        x, y = batch
        return F.mse_loss(self.model(x), y)

    def configure_optimizers(self):
        return torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=self.learning_rate)


class _DM(L.LightningDataModule):
    def __init__(self) -> None:
        super().__init__()
        self._loader = DataLoader(TensorDataset(torch.randn(8, 4), torch.randn(8, 1)), batch_size=4)

    def train_dataloader(self):
        return self._loader


def _bare_trainer(max_epochs: int) -> L.Trainer:
    return L.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


class TestRunSecondStage:
    def test_reload_unfreeze_and_train_whole_model(self, tmp_path):
        torch.manual_seed(0)
        dm = _DM()
        stage1 = _TwoStageLit(learning_rate=1e-3)
        trainer1 = _bare_trainer(1)
        trainer1.fit(stage1, datamodule=dm)  # Stage 1: frozen encoder, head-only probe
        ckpt = str(tmp_path / "stage1.ckpt")
        trainer1.save_checkpoint(ckpt)
        stage1_encoder = stage1.model.encoder.weight.detach().clone()

        model2, _trainer2 = run_second_stage(
            stage1_best_ckpt=ckpt,
            module_class=_TwoStageLit,
            second_stage_lr=1e-2,
            second_stage_epochs=1,
            unfreeze_groups=["encoder"],
            datamodule=dm,
            make_trainer=_bare_trainer,
        )

        assert model2.learning_rate == 1e-2  # LR override applied
        assert all(p.requires_grad for p in model2.model.encoder.parameters())  # encoder unfrozen
        # Encoder actually trained in Stage 2 (whole model updates), so its weights moved
        # off the reloaded Stage-1 values.
        assert not torch.allclose(model2.model.encoder.weight.detach(), stage1_encoder)

    def test_empty_checkpoint_raises(self):
        with pytest.raises(ValueError, match="no best checkpoint"):
            run_second_stage(
                stage1_best_ckpt="",
                module_class=_TwoStageLit,
                second_stage_lr=1e-2,
                second_stage_epochs=1,
                unfreeze_groups=["encoder"],
                datamodule=_DM(),
                make_trainer=_bare_trainer,
            )


class TestInstantiateCallbacksSubdir:
    @pytest.mark.parametrize("override,expected", [(None, 100), (5, 5), (0, 0)])
    def test_stage2_patience_does_not_mutate_stage1(self, override, expected, caplog):
        from regrex.train import _instantiate_callbacks, _validate_two_stage_config

        cfg = OmegaConf.create(
            {
                "two_stage": {
                    "enabled": True,
                    "second_stage_lr": 1e-3,
                    "second_stage_epochs": 50,
                    "second_stage_early_stopping_patience": override,
                },
                "callbacks": {
                    "early_stopping": {
                        "_target_": "lightning.pytorch.callbacks.EarlyStopping",
                        "monitor": "val__loss",
                        "patience": 100,
                        "min_delta": 1e-4,
                    }
                },
            }
        )
        _validate_two_stage_config(cfg, is_finetuning=True)
        stage1 = _instantiate_callbacks(cfg)[0]
        stage2 = _instantiate_callbacks(cfg, ckpt_subdir="stage2", early_stopping_patience=override)[0]
        assert isinstance(stage1, EarlyStopping) and isinstance(stage2, EarlyStopping)
        assert stage1.patience == 100
        assert stage2.patience == expected
        assert stage2.min_delta == stage1.min_delta
        assert cfg.callbacks.early_stopping.patience == 100
        assert cfg.callbacks.early_stopping.min_delta == 1e-4
        assert "Early stopping (stage1): patience=100" in caplog.text
        assert f"Early stopping (stage2): patience={expected}" in caplog.text

    def test_checkpoint_dirpath_redirected_to_subdir(self, tmp_path):
        from regrex.train import _instantiate_callbacks

        cfg = OmegaConf.create(
            {
                "callbacks": {
                    "model_checkpoint": {
                        "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                        "dirpath": str(tmp_path / "ckpts"),
                        "monitor": "val_loss",
                    },
                    "lr_monitor": {
                        "_target_": "lightning.pytorch.callbacks.LearningRateMonitor",
                        "logging_interval": "step",
                    },
                }
            }
        )
        callbacks = _instantiate_callbacks(cfg, ckpt_subdir="stage2")
        assert len(callbacks) == 2
        ckpt_cbs = [c for c in callbacks if isinstance(c, ModelCheckpoint)]
        assert len(ckpt_cbs) == 1
        assert str(ckpt_cbs[0].dirpath).endswith("ckpts/stage2")

    def test_no_subdir_leaves_dirpath_unchanged(self, tmp_path):
        from regrex.train import _instantiate_callbacks

        cfg = OmegaConf.create(
            {
                "callbacks": {
                    "model_checkpoint": {
                        "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                        "dirpath": str(tmp_path / "ckpts"),
                        "monitor": "val_loss",
                    }
                }
            }
        )
        callbacks = _instantiate_callbacks(cfg)
        assert str(callbacks[0].dirpath).endswith("ckpts")


class TestTwoStagePreflight:
    """Preflight validation rejects an invalid two_stage config BEFORE Stage 1.

    ``_validate_two_stage_config`` runs at the top of ``train.main()`` (before
    ``trainer.fit``), so a raise here means an invalid configuration never starts
    training — no Stage-1 compute is wasted.
    """

    @staticmethod
    def _cfg(**two_stage):
        return OmegaConf.create({"two_stage": two_stage} if two_stage else {})

    def test_enabled_without_finetuning_raises(self):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(enabled=True, second_stage_lr=1e-5, second_stage_epochs=10)
        with pytest.raises(ValueError, match="finetuning"):
            _validate_two_stage_config(cfg, is_finetuning=False)

    def test_missing_second_stage_lr_raises(self):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(enabled=True, second_stage_epochs=10)
        with pytest.raises(ValueError, match="second_stage_lr"):
            _validate_two_stage_config(cfg, is_finetuning=True)

    def test_missing_second_stage_epochs_raises(self):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(enabled=True, second_stage_lr=1e-5)
        with pytest.raises(ValueError, match="second_stage_epochs"):
            _validate_two_stage_config(cfg, is_finetuning=True)

    def test_valid_config_passes(self):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(enabled=True, second_stage_lr=1e-5, second_stage_epochs=10)
        _validate_two_stage_config(cfg, is_finetuning=True)  # no raise

    @pytest.mark.parametrize("patience", [-1, True, 2.5, "5"])
    def test_invalid_stage2_patience_fails_before_training(self, patience):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(
            enabled=True, second_stage_lr=1e-5, second_stage_epochs=50, second_stage_early_stopping_patience=patience
        )
        with pytest.raises(ValueError, match="non-negative integer"):
            _validate_two_stage_config(cfg, is_finetuning=True)

    def test_stage2_patience_requires_enabled_callback(self):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(
            enabled=True, second_stage_lr=1e-5, second_stage_epochs=50, second_stage_early_stopping_patience=5
        )
        with pytest.raises(ValueError, match="requires callbacks.early_stopping"):
            _validate_two_stage_config(cfg, is_finetuning=True)

    def test_disabled_or_absent_is_noop(self):
        from regrex.train import _validate_two_stage_config

        # Disabled two_stage, or no two_stage block at all, never raises — even without finetuning.
        _validate_two_stage_config(self._cfg(enabled=False), is_finetuning=False)
        _validate_two_stage_config(self._cfg(), is_finetuning=False)

    @pytest.mark.parametrize("patience_config", [{}, {"patience": None}])
    def test_stage2_patience_requires_configured_callback_patience(self, patience_config):
        from regrex.train import _validate_two_stage_config

        cfg = self._cfg(
            enabled=True, second_stage_lr=1e-5, second_stage_epochs=50, second_stage_early_stopping_patience=5
        )
        cfg.callbacks = {
            "early_stopping": {
                "_target_": "lightning.pytorch.callbacks.EarlyStopping",
                "monitor": "val__loss",
                **patience_config,
            }
        }
        OmegaConf.set_struct(cfg, True)
        with pytest.raises(ValueError, match="patience to be configured"):
            _validate_two_stage_config(cfg, is_finetuning=True)
