"""Training entrypoint migration checks and callback construction."""

import pytest
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import OmegaConf

from regrex.train import _instantiate_callbacks, _reject_removed_training_options, main


@pytest.mark.parametrize("finetuning", [None, {"policy": {"mode": "head_only"}}])
def test_legacy_two_stage_request_fails_before_initialization(monkeypatch, finetuning):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Training initialization must not run for removed options")

    monkeypatch.setattr("regrex.train.load_dotenv", unexpected_call)
    config = OmegaConf.create({"two_stage": {"enabled": True}, "finetuning": finetuning})

    with pytest.raises(ValueError, match="removed.*head_only, full, or custom"):
        main(config)


@pytest.mark.parametrize("config", [{}, {"two_stage": None}, {"two_stage": {"enabled": False}}])
def test_no_legacy_training_request_is_allowed(config):
    _reject_removed_training_options(OmegaConf.create(config))


def test_callbacks_keep_configured_checkpoint_directory(tmp_path):
    config = OmegaConf.create(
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
                "disabled": None,
            }
        }
    )

    callbacks = _instantiate_callbacks(config)

    assert len(callbacks) == 2
    assert isinstance(callbacks[0], ModelCheckpoint)
    assert callbacks[0].dirpath == str(tmp_path / "ckpts")
    assert isinstance(callbacks[1], LearningRateMonitor)


def test_no_callbacks_returns_empty_list():
    assert _instantiate_callbacks(OmegaConf.create({})) == []
