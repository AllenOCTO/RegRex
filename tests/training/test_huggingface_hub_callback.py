"""Tests for the HuggingFaceHubCallback."""

from unittest.mock import MagicMock, patch

import pytest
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
    return trainer


class TestHuggingFaceHubCallback:
    """Tests for HuggingFaceHubCallback.on_train_end()."""

    @patch("enhancerdesigner.hub.push.push_to_hub")
    def test_on_train_end_pushes_best_checkpoint(self, mock_push, callback, trainer_with_checkpoint):
        mock_push.return_value = "https://huggingface.co/org/test-model"

        callback.on_train_end(trainer_with_checkpoint, MagicMock())

        mock_push.assert_called_once_with(
            checkpoint_path=trainer_with_checkpoint.checkpoint_callback.best_model_path,
            repo_id="org/test-model",
            private=True,
            description="Unit test model",
            tags=["test"],
            create_model_card=True,
        )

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
