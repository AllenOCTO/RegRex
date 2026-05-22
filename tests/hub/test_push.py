"""Tests for enhancerdesigner.hub.push module."""

from unittest.mock import MagicMock, patch

import pytest

from enhancerdesigner.hub.auth import AuthenticationError
from enhancerdesigner.hub.push import push_to_hub


@pytest.fixture()
def fake_checkpoint(tmp_path):
    """Create a minimal fake checkpoint file."""
    ckpt = tmp_path / "model.ckpt"
    # Create a minimal torch checkpoint-like file
    import torch

    torch.save(
        {
            "hyper_parameters": {
                "model_config": {"_target_": "enhancerdesigner.models.enformer.create_enformer"},
                "target_names": ["track_a", "track_b"],
                "species": "Homo_sapiens",
            }
        },
        ckpt,
    )
    return ckpt


class TestPushToHub:
    """Tests for push_to_hub() function."""

    def test_nonexistent_checkpoint_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            push_to_hub(
                tmp_path / "nonexistent.ckpt",
                "org/model",
                token="fake-token",
            )

    def test_no_token_raises_authentication_error(self, fake_checkpoint):
        with patch.dict("os.environ", {}, clear=True):
            import os

            os.environ.pop("HF_TOKEN", None)
            with pytest.raises(AuthenticationError):
                push_to_hub(fake_checkpoint, "org/model")

    @patch("huggingface_hub.HfApi")
    def test_push_creates_repo_and_uploads(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        url = push_to_hub(
            fake_checkpoint,
            "org/model",
            token="test-token",
            private=True,
        )

        mock_hf_api_cls.assert_called_once_with(token="test-token")
        mock_api.create_repo.assert_called_once_with(
            repo_id="org/model",
            private=True,
            exist_ok=True,
        )
        # Should upload checkpoint + model card
        assert mock_api.upload_file.call_count == 2
        assert url == "https://huggingface.co/org/model"

    @patch("huggingface_hub.HfApi")
    def test_push_without_model_card(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        push_to_hub(
            fake_checkpoint,
            "org/model",
            token="test-token",
            create_model_card=False,
        )

        # Should only upload checkpoint (no model card)
        assert mock_api.upload_file.call_count == 1

    @patch("huggingface_hub.HfApi")
    def test_push_uploads_correct_filename(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        push_to_hub(
            fake_checkpoint,
            "org/model",
            token="test-token",
            create_model_card=False,
        )

        upload_call = mock_api.upload_file.call_args
        assert upload_call[1]["path_in_repo"] == "model.ckpt"
        assert upload_call[1]["repo_id"] == "org/model"

    @patch("huggingface_hub.HfApi")
    def test_push_with_description_and_tags(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        push_to_hub(
            fake_checkpoint,
            "org/model",
            token="test-token",
            description="A fine model",
            tags=["brain", "enhancer"],
        )

        # Verify model card upload contains expected content
        upload_calls = mock_api.upload_file.call_args_list
        model_card_call = upload_calls[1]  # Second call is model card
        card_content = model_card_call[1]["path_or_fileobj"]
        card_text = card_content.decode("utf-8")
        assert "A fine model" in card_text
        assert "brain" in card_text

    @patch("huggingface_hub.HfApi")
    def test_push_resolves_token_from_env(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        with patch.dict("os.environ", {"HF_TOKEN": "env-token-123"}):
            push_to_hub(fake_checkpoint, "org/model")

        mock_hf_api_cls.assert_called_once_with(token="env-token-123")
