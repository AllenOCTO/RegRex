"""
Tests for load_enformer_from_lightning_checkpoint metadata propagation.

Verifies that target_names and model spec attributes are correctly
propagated from Lightning modules to the returned models, especially
for finetuned models where the inner model is a HeadAdapterWrapper
that doesn't natively carry these attributes.
"""

from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from enhancerdesigner.models.enformer import (
    ENFORMER_DEFAULT_BIN_SIZE,
    ENFORMER_DEFAULT_INPUT_LENGTH,
    ENFORMER_DEFAULT_OUTPUT_BINS,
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

    @patch("enhancerdesigner.models.enformer.torch.load")
    @patch("enhancerdesigner.models.enformer.Path")
    def test_finetuned_model_gets_target_names(self, mock_path_cls, mock_torch_load):
        """Finetuned checkpoint should propagate target_names to HeadAdapterWrapper."""
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

        target_names = ["AIBS_track1", "AIBS_track2", "AIBS_track3"]
        inner_model = FakeHeadAdapterWrapper(enformer=FakeEnformer(), num_tracks=3)

        # Build a fake Lightning module with target_names and .model
        fake_lightning = MagicMock()
        fake_lightning.target_names = target_names
        fake_lightning.model = inner_model

        # Simulate checkpoint contents
        mock_torch_load.return_value = {
            "hyper_parameters": {
                "target_names": target_names,
                "model_config": {"pretrained_model_name": "EleutherAI/enformer-official-rough"},
            },
            "state_dict": {},
        }

        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_cls.return_value = mock_path_instance

        with patch(
            "enhancerdesigner.models.enformer.EnformerFinetuningModule",
            return_value=fake_lightning,
            create=True,
        ):
            # Patch the import inside the function
            with patch(
                "enhancerdesigner.models.lightning_enformer_finetune.EnformerFinetuningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        assert hasattr(model, "target_names"), "target_names should be propagated to model"
        assert model.target_names == target_names

    @patch("enhancerdesigner.models.enformer.torch.load")
    @patch("enhancerdesigner.models.enformer.Path")
    def test_finetuned_model_gets_model_specs(self, mock_path_cls, mock_torch_load):
        """Finetuned checkpoint should set input_length, bin_size, output_bins."""
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

        inner_model = FakeHeadAdapterWrapper(enformer=FakeEnformer(), num_tracks=3)
        assert not hasattr(inner_model, "input_length")

        fake_lightning = MagicMock()
        fake_lightning.target_names = ["t1", "t2", "t3"]
        fake_lightning.model = inner_model

        mock_torch_load.return_value = {
            "hyper_parameters": {
                "target_names": ["t1", "t2", "t3"],
                "model_config": {"pretrained_model_name": "EleutherAI/enformer-official-rough"},
            },
            "state_dict": {},
        }

        mock_path_instance = MagicMock()
        mock_path_instance.exists.return_value = True
        mock_path_cls.return_value = mock_path_instance

        with patch(
            "enhancerdesigner.models.enformer.EnformerFinetuningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "enhancerdesigner.models.lightning_enformer_finetune.EnformerFinetuningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        assert model.input_length == ENFORMER_DEFAULT_INPUT_LENGTH
        assert model.bin_size == ENFORMER_DEFAULT_BIN_SIZE
        assert model.output_bins == ENFORMER_DEFAULT_OUTPUT_BINS

    @patch("enhancerdesigner.models.enformer.torch.load")
    @patch("enhancerdesigner.models.enformer.Path")
    def test_retrained_model_keeps_existing_target_names(self, mock_path_cls, mock_torch_load):
        """Retrained model (EnformerWrapper) already has target_names — should not be overwritten."""
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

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
            "enhancerdesigner.models.enformer.EnformerLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "enhancerdesigner.models.lightning_enformer.EnformerLightningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        # Should preserve the original, not overwrite
        assert model.target_names is original_names

    @patch("enhancerdesigner.models.enformer.torch.load")
    @patch("enhancerdesigner.models.enformer.Path")
    def test_retrained_model_keeps_existing_model_specs(self, mock_path_cls, mock_torch_load):
        """Retrained model already has input_length — should not be overwritten."""
        from enhancerdesigner.models.enformer import load_enformer_from_lightning_checkpoint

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
            "enhancerdesigner.models.enformer.EnformerLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "enhancerdesigner.models.lightning_enformer.EnformerLightningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        # Should keep the existing custom value
        assert model.input_length == 131_072
