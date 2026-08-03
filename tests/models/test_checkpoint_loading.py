"""
Tests for checkpoint construction helpers.

Covers:
- load_enformer_from_lightning_checkpoint: metadata propagation for the
  Enformer-specific loader.
- load_model_from_pretrained: loading native foundation weights (Enformer,
  Borzoi) and Lightning .ckpt files hosted on the HuggingFace Hub.

The unified inference entry point (load_model) and its generic checkpoint
reconstruction are tested in tests/models/test_model_zoo.py.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from regrex.models.enformer import (
    ENFORMER_DEFAULT_INPUT_LENGTH,
)


class FakeHeadAdapterWrapper(nn.Module):
    """Mimics enformer_pytorch.finetune.HeadAdapterWrapper without target_names."""

    def __init__(self, enformer, num_tracks, post_transformer_embed=False):
        super().__init__()
        self.enformer = enformer
        self.num_tracks = num_tracks
        self.post_transformer_embed = post_transformer_embed
        self.dummy_param = nn.Parameter(torch.randn(1))

    def forward(self, x, target=None):
        B = x.shape[0]
        out = torch.randn(B, 896, self.num_tracks)
        if target is not None:
            return torch.tensor(0.1)
        return out


class FakeEnformer(nn.Module):
    """Minimal mock of the inner Enformer model."""

    def __init__(self):
        super().__init__()
        self.use_checkpointing = False
        self.dummy = nn.Parameter(torch.randn(1))


class TestCheckpointMetadataPropagation:
    """Test that metadata is propagated from Lightning modules to returned models."""

    @patch("regrex.models.enformer.torch.load")
    @patch("regrex.models.enformer.Path")
    def test_retrained_model_keeps_existing_target_names(self, mock_path_cls, mock_torch_load):
        """Retrained model (EnformerWrapper) already has target_names — should not be overwritten."""
        from regrex.models.enformer import load_enformer_from_lightning_checkpoint

        original_names = {"human": ["track_a", "track_b"]}

        inner_model = MagicMock()
        inner_model.target_names = original_names
        inner_model.input_length = ENFORMER_DEFAULT_INPUT_LENGTH

        fake_lightning = MagicMock()
        fake_lightning.model = inner_model
        # Lightning module also has target_names but with a different reference
        fake_lightning.target_names = {"human": ["track_a", "track_b"]}

        mock_torch_load.return_value = {
            "hyper_parameters": {
                "target_names": {"human": ["track_a", "track_b"]},
                "model_config": {},
            },
            "state_dict": {},
        }

        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_cls.return_value = mock_path_instance

        with patch(
            "regrex.models.enformer.BaseLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "regrex.models.lightning_module.BaseLightningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        # Should preserve the original, not overwrite
        assert model.target_names is original_names

    @patch("regrex.models.enformer.torch.load")
    @patch("regrex.models.enformer.Path")
    def test_retrained_model_keeps_existing_model_specs(self, mock_path_cls, mock_torch_load):
        """Retrained model already has input_length — should not be overwritten."""
        from regrex.models.enformer import load_enformer_from_lightning_checkpoint

        inner_model = MagicMock()
        inner_model.target_names = ["t1"]
        inner_model.input_length = 131_072  # Custom value

        fake_lightning = MagicMock()
        fake_lightning.model = inner_model
        fake_lightning.target_names = ["t1"]

        mock_torch_load.return_value = {
            "hyper_parameters": {
                "target_names": ["t1"],
                "model_config": {},
            },
            "state_dict": {},
        }

        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_cls.return_value = mock_path_instance

        with patch(
            "regrex.models.enformer.BaseLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "regrex.models.lightning_module.BaseLightningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        # Should keep the existing custom value
        assert model.input_length == 131_072


class TestLoadModelFromPretrainedHuggingface:
    """Tests for source='huggingface' in load_model_from_pretrained."""

    def test_enformer_model_type_loads_enformer(self):
        """model_type='enformer' should call EnformerWrapper.from_pretrained."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with patch(
            "regrex.models.enformer.EnformerWrapper.from_pretrained",
            return_value=fake_model,
        ) as mock_loader:
            result = load_model_from_pretrained(
                "EleutherAI/enformer-official-rough",
                source="huggingface",
                model_type="enformer",
            )

        mock_loader.assert_called_once_with("EleutherAI/enformer-official-rough")
        assert result is fake_model

    def test_borzoi_model_type_loads_borzoi(self):
        """model_type='borzoi' should call BorzoiWrapper.from_pretrained."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with patch(
            "regrex.models.borzoi.BorzoiWrapper.from_pretrained",
            return_value=fake_model,
        ) as mock_loader:
            result = load_model_from_pretrained(
                "johahi/borzoi-replicate-0",
                source="huggingface",
                model_type="borzoi",
            )

        mock_loader.assert_called_once_with("johahi/borzoi-replicate-0")
        assert result is fake_model

    def test_missing_model_type_raises(self):
        """source='huggingface' without model_type should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="model_type"):
            load_model_from_pretrained(
                "some-org/some-model",
                source="huggingface",
            )

    def test_unknown_model_type_raises(self):
        """source='huggingface' with unsupported model_type should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unknown model_type"):
            load_model_from_pretrained(
                "some-org/some-model",
                source="huggingface",
                model_type="cnn",
            )


class TestLoadModelFromPretrainedHuggingfaceCheckpoint:
    """Tests for source='huggingface_checkpoint' in load_model_from_pretrained."""

    @patch("huggingface_hub.hf_hub_download")
    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_dilated_cnn_downloads_and_loads(self, mock_load_ckpt, mock_hf_download):
        """source='huggingface_checkpoint' with architecture='dilated_cnn' should download
        and delegate to load_dilated_cnn_from_lightning_checkpoint."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        mock_hf_download.return_value = "/tmp/cached/model.ckpt"
        fake_model = MagicMock()
        mock_load_ckpt.return_value = fake_model

        result = load_model_from_pretrained(
            "your-org/dilated-cnn-human",
            source="huggingface_checkpoint",
            filename="model.ckpt",
            architecture="dilated_cnn",
        )

        mock_hf_download.assert_called_once_with(repo_id="your-org/dilated-cnn-human", filename="model.ckpt")
        mock_load_ckpt.assert_called_once_with("/tmp/cached/model.ckpt", map_location=None)
        assert result is fake_model

    def test_missing_architecture_raises(self):
        """source='huggingface_checkpoint' without architecture kwarg should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="architecture"):
            load_model_from_pretrained(
                "your-org/dilated-cnn-human",
                source="huggingface_checkpoint",
                filename="model.ckpt",
            )

    def test_unsupported_architecture_raises(self):
        """source='huggingface_checkpoint' with unknown architecture should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with patch(
            "huggingface_hub.hf_hub_download",
            return_value="/tmp/model.ckpt",
        ):
            with pytest.raises(ValueError, match="Unsupported architecture"):
                load_model_from_pretrained(
                    "your-org/unknown-model",
                    source="huggingface_checkpoint",
                    filename="model.ckpt",
                    architecture="unknown_arch",
                )

    def test_unknown_source_raises(self):
        """An unrecognised source string should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unknown source"):
            load_model_from_pretrained("some/model", source="gcs")


class TestLoadModelFromPretrainedLocalCheckpoint:
    """Tests for source='local_checkpoint' in load_model_from_pretrained."""

    @patch("regrex.models.model_zoo.load_model")
    def test_delegates_to_unified_loader_in_train_mode(self, mock_load_model):
        """Local checkpoints use the model zoo's auto-detecting loader in train mode."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        mock_load_model.return_value = fake_model

        result = load_model_from_pretrained(
            "/models/dilated_cnn.ckpt",
            source="local_checkpoint",
            map_location="cpu",
        )

        mock_load_model.assert_called_once_with("/models/dilated_cnn.ckpt", device="cpu", mode="train")
        assert result is fake_model

    @patch("regrex.models.model_zoo.load_model")
    def test_huggingface_preset_fields_are_backward_compatible(self, mock_load_model):
        """Local overrides may retain HuggingFace fields from a shared Hydra preset."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        load_model_from_pretrained(
            "/models/model.ckpt",
            source="local_checkpoint",
            architecture="dilated_cnn",
            filename="model.ckpt",
        )

        mock_load_model.assert_called_once_with("/models/model.ckpt", device=None, mode="train")

    def test_unknown_option_raises(self):
        """Unknown local checkpoint options fail instead of being silently ignored."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unsupported local_checkpoint options"):
            load_model_from_pretrained(
                "/models/model.ckpt",
                source="local_checkpoint",
                unexpected=True,
            )
