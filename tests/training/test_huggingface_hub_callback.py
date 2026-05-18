"""Tests for the HuggingFaceHubCallback."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from enhancerdesigner.training.callbacks.huggingface_hub import HuggingFaceHubCallback


@pytest.fixture()
def callback():
    return HuggingFaceHubCallback(
        repo_id="org/test-model",
        private=True,
        description="Unit test model",
        tags=["test"],
        create_model_card=True,
    )


@pytest.fixture()
def trainer_with_checkpoint(tmp_path):
    """Trainer mock with checkpoint callback pointing to a file."""
    ckpt_path = tmp_path / "best.ckpt"
    ckpt_path.touch()

    checkpoint_cb = MagicMock(spec=ModelCheckpoint)
    checkpoint_cb.best_model_path = str(ckpt_path)

    trainer = MagicMock()
    trainer.checkpoint_callback = checkpoint_cb
    trainer.callback_metrics = {
        "train__loss": torch.tensor(0.1234),
        "eval__loss": torch.tensor(0.2345),
        "eval__corr__mean": torch.tensor(0.8765),
    }
    return trainer


class TestHuggingFaceHubCallback:
    """Tests for HuggingFaceHubCallback.on_train_end()."""

    @patch("enhancerdesigner.hub.push.push_to_hub")
    def test_on_train_end_pushes_best_checkpoint(self, mock_push, callback, trainer_with_checkpoint):
        mock_push.return_value = "https://huggingface.co/org/test-model"

        callback.on_train_end(trainer_with_checkpoint, MagicMock())

        mock_push.assert_called_once()
        call_kwargs = mock_push.call_args[1]
        assert call_kwargs["repo_id"] == "org/test-model"
        assert call_kwargs["private"] is True
        assert call_kwargs["description"] == "Unit test model"
        assert call_kwargs["tags"] == ["test"]
        assert call_kwargs["create_model_card"] is True
        # Metrics extracted from trainer.callback_metrics
        assert call_kwargs["metrics"] is not None
        assert abs(call_kwargs["metrics"]["train__loss"] - 0.1234) < 1e-4
        assert abs(call_kwargs["metrics"]["eval__loss"] - 0.2345) < 1e-4

    @patch("enhancerdesigner.hub.push.push_to_hub")
    def test_on_train_end_passes_none_metrics_when_empty(self, mock_push, callback, tmp_path):
        mock_push.return_value = "https://huggingface.co/org/test-model"

        ckpt_path = tmp_path / "best.ckpt"
        ckpt_path.touch()
        checkpoint_cb = MagicMock(spec=ModelCheckpoint)
        checkpoint_cb.best_model_path = str(ckpt_path)
        trainer = MagicMock()
        trainer.checkpoint_callback = checkpoint_cb
        trainer.callback_metrics = {}

        callback.on_train_end(trainer, MagicMock())

        call_kwargs = mock_push.call_args[1]
        assert call_kwargs["metrics"] is None

    def test_skips_when_no_checkpoint_callback(self, callback, caplog):
        trainer = MagicMock()
        trainer.checkpoint_callback = None

        callback.on_train_end(trainer, MagicMock())
        assert "No checkpoint callback found" in caplog.text

    def test_skips_when_no_best_model_path(self, callback, caplog):
        checkpoint_cb = MagicMock(spec=ModelCheckpoint)
        checkpoint_cb.best_model_path = ""

        trainer = MagicMock()
        trainer.checkpoint_callback = checkpoint_cb

        callback.on_train_end(trainer, MagicMock())
        assert "No best model path available" in caplog.text

    @patch("enhancerdesigner.hub.push.push_to_hub", side_effect=RuntimeError("API error"))
    def test_raises_on_push_failure(self, mock_push, callback, trainer_with_checkpoint):
        with pytest.raises(RuntimeError, match="API error"):
            callback.on_train_end(trainer_with_checkpoint, MagicMock())
