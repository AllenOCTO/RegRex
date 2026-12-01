"""Tests for regrex.hub.push module."""

from unittest.mock import MagicMock, patch

import pytest

from regrex.hub.auth import AuthenticationError
from regrex.hub.push import push_to_hub


@pytest.fixture()
def fake_checkpoint(tmp_path):
    """Create a minimal fake checkpoint file."""
    ckpt = tmp_path / "model.ckpt"
    # Create a minimal torch checkpoint-like file
    import torch

    torch.save(
        {
            "hyper_parameters": {
                "model_config": {"_target_": "regrex.models.enformer.create_enformer"},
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
    def test_private_push_refuses_existing_public_repo(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.repo_info.return_value.private = False

        with pytest.raises(ValueError, match="org/model is public"):
            push_to_hub(fake_checkpoint, "org/model", token="test-token", private=True)

        mock_api.upload_file.assert_not_called()

    @patch("huggingface_hub.HfApi")
    def test_public_push_uploads_to_public_repo(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.repo_info.return_value.private = False

        push_to_hub(fake_checkpoint, "org/model", token="test-token", private=False)

        assert mock_api.upload_file.call_count == 2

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
    def test_push_uploads_license_file_and_links_card(self, mock_hf_api_cls, fake_checkpoint, tmp_path):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        license_file = tmp_path / "LICENSE"
        license_file.write_text("Allen Institute Software License")

        push_to_hub(
            fake_checkpoint,
            "org/model",
            token="test-token",
            license="other",
            license_name="allen-institute-software-license",
            license_file=license_file,
        )

        # checkpoint + LICENSE + model card
        assert mock_api.upload_file.call_count == 3
        paths = {call[1]["path_in_repo"] for call in mock_api.upload_file.call_args_list}
        assert "LICENSE" in paths
        # Card should carry the license metadata, with license_link defaulting to
        # the uploaded file name.
        card_call = next(c for c in mock_api.upload_file.call_args_list if c[1]["path_in_repo"] == "README.md")
        card_text = card_call[1]["path_or_fileobj"].decode("utf-8")
        assert "license: other" in card_text
        assert "license_name: allen-institute-software-license" in card_text
        assert "license_link: LICENSE" in card_text

    @patch("huggingface_hub.HfApi")
    def test_push_missing_license_file_raises(self, mock_hf_api_cls, fake_checkpoint, tmp_path):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        with pytest.raises(FileNotFoundError, match="License file not found"):
            push_to_hub(
                fake_checkpoint,
                "org/model",
                token="test-token",
                license_file=tmp_path / "does-not-exist",
            )

    @patch("huggingface_hub.HfApi")
    def test_push_resolves_token_from_env(self, mock_hf_api_cls, fake_checkpoint):
        mock_api = MagicMock()
        mock_hf_api_cls.return_value = mock_api
        mock_api.create_repo.return_value = "https://huggingface.co/org/model"

        with patch.dict("os.environ", {"HF_TOKEN": "env-token-123"}):
            push_to_hub(fake_checkpoint, "org/model")

        mock_hf_api_cls.assert_called_once_with(token="env-token-123")
