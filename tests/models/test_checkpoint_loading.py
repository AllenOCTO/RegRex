"""
Tests for checkpoint loading utilities.

Covers:
- load_enformer_from_lightning_checkpoint: metadata propagation for the
  Enformer-specific loader.
- load_model_from_lightning_checkpoint: routing logic for the unified loader,
  including new-style finetuning checkpoints (finetuning_config present, empty
  model_config), training-from-scratch checkpoints (_target_ in model_config),
  and the error path (empty model_config, no finetuning_config).
- load_model_from_checkpoint: delegation and validation for the universal entry point.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from enhancerdesigner.models.borzoi import BORZOI_PRETRAINED_HEADS
from enhancerdesigner.models.enformer import (
    ENFORMER_DEFAULT_BIN_SIZE,
    ENFORMER_DEFAULT_INPUT_LENGTH,
    ENFORMER_DEFAULT_OUTPUT_BINS,
    ENFORMER_PRETRAINED_HEADS,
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

        assert isinstance(model, FakeHeadAdapterWrapper), (
            "Finetuned checkpoint should return the raw HeadAdapterWrapper"
        )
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

        assert isinstance(model, FakeHeadAdapterWrapper), (
            "Finetuned checkpoint should return the raw HeadAdapterWrapper"
        )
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
            "enhancerdesigner.models.enformer.BaseLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "enhancerdesigner.models.lightning_module.BaseLightningModule",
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
            "enhancerdesigner.models.enformer.BaseLightningModule",
            return_value=fake_lightning,
            create=True,
        ):
            with patch(
                "enhancerdesigner.models.lightning_module.BaseLightningModule",
                return_value=fake_lightning,
                create=True,
            ):
                model = load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        # Should keep the existing custom value
        assert model.input_length == 131_072


# ---------------------------------------------------------------------------
# Tests for load_model_from_lightning_checkpoint (unified checkpoint loader)
# ---------------------------------------------------------------------------


class TestLoadModelFromLightningCheckpoint:
    """Routing and error-handling tests for the unified checkpoint loader."""

    def _save_checkpoint(self, path, hyper_parameters):
        torch.save({"hyper_parameters": hyper_parameters, "state_dict": {}}, path)

    def _make_fake_module(self, target_names):
        fake_model = MagicMock()
        fake_model.target_names = target_names
        fake_module = MagicMock()
        fake_module.model = fake_model
        return fake_module, fake_model

    # ------------------------------------------------------------------
    # Happy paths
    # ------------------------------------------------------------------

    def test_training_from_scratch_loads_via_base_lightning_module(self, tmp_path):
        """Checkpoint with _target_ in model_config should load via BaseLightningModule."""
        ckpt_path = tmp_path / "train.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1", "t2"],
            "model_config": {"_target_": "enhancerdesigner.models.dilated_cnn.DilatedCNN"},
            "finetuning_config": None,
        }
        self._save_checkpoint(ckpt_path, hyper_params)
        fake_module, fake_model = self._make_fake_module(["t1", "t2"])

        with patch(
            "enhancerdesigner.models.lightning_module.BaseLightningModule",
            return_value=fake_module,
        ):
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            model = load_model_from_lightning_checkpoint(ckpt_path)

        assert model is fake_model
        fake_module.load_state_dict.assert_called_once_with({})
        fake_model.eval.assert_called_once()

    def test_unified_finetuning_checkpoint_loads_without_error(self, tmp_path):
        """New-style finetuning checkpoint (finetuning_config set, model_config empty) succeeds."""
        ckpt_path = tmp_path / "finetune.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1", "t2"],
            "model_config": {},  # empty — no _target_
            "finetuning_config": {
                "pretrained_model": {"_target_": "some.loader"},
                "adapter": {"model_type": "enformer"},
                "freezing": {},
            },
        }
        self._save_checkpoint(ckpt_path, hyper_params)
        fake_module, fake_model = self._make_fake_module(["t1", "t2"])

        with patch(
            "enhancerdesigner.models.lightning_module.BaseLightningModule",
            return_value=fake_module,
        ):
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            model = load_model_from_lightning_checkpoint(ckpt_path)

        assert model is fake_model
        fake_module.load_state_dict.assert_called_once_with({})
        fake_model.eval.assert_called_once()

    def test_unified_finetuning_checkpoint_passes_skip_pretrained_load(self, tmp_path):
        """load_model_from_lightning_checkpoint passes _skip_pretrained_load=True to BaseLightningModule."""
        ckpt_path = tmp_path / "finetune.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1"],
            "model_config": {},
            "finetuning_config": {
                "pretrained_model": {"_target_": "some.loader"},
                "adapter": {"model_type": "enformer"},
                "freezing": {},
            },
        }
        self._save_checkpoint(ckpt_path, hyper_params)
        fake_module, _ = self._make_fake_module(["t1"])

        with patch(
            "enhancerdesigner.models.lightning_module.BaseLightningModule",
            return_value=fake_module,
        ) as mock_cls:
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            load_model_from_lightning_checkpoint(ckpt_path)

        call_kwargs = mock_cls.call_args[1]
        assert call_kwargs.get("_skip_pretrained_load") is True

    def test_old_style_finetuned_checkpoint_uses_enformer_finetuning_module(self, tmp_path):
        """Old-style checkpoint (pretrained_model_name in model_config) routes to EnformerFinetuningModule."""
        ckpt_path = tmp_path / "old_finetune.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1", "t2"],
            "model_config": {"pretrained_model_name": "EleutherAI/enformer-official-rough"},
        }
        self._save_checkpoint(ckpt_path, hyper_params)
        fake_module, fake_model = self._make_fake_module(["t1", "t2"])

        with patch(
            "enhancerdesigner.models.lightning_enformer_finetune.EnformerFinetuningModule",
            return_value=fake_module,
        ):
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            model = load_model_from_lightning_checkpoint(ckpt_path)

        assert model is fake_model
        fake_module.load_state_dict.assert_called_once_with({})
        fake_model.eval.assert_called_once()

    def test_model_overrides_are_applied_to_loaded_model(self, tmp_path):
        """model_overrides kwargs should be set as attributes on the returned model."""
        ckpt_path = tmp_path / "train.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1"],
            "model_config": {"_target_": "some.Factory"},
            "finetuning_config": None,
        }
        self._save_checkpoint(ckpt_path, hyper_params)

        fake_model = MagicMock(spec=["target_names", "eval", "load_state_dict", "input_length"])
        fake_model.target_names = ["t1"]
        fake_module = MagicMock()
        fake_module.model = fake_model

        with patch(
            "enhancerdesigner.models.lightning_module.BaseLightningModule",
            return_value=fake_module,
        ):
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            load_model_from_lightning_checkpoint(ckpt_path, input_length=196_608)

        assert fake_model.input_length == 196_608

    # ------------------------------------------------------------------
    # Error paths
    # ------------------------------------------------------------------

    def test_missing_checkpoint_file_raises_file_not_found(self, tmp_path):
        """Non-existent checkpoint path should raise FileNotFoundError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            load_model_from_lightning_checkpoint(tmp_path / "nonexistent.ckpt")

    def test_empty_model_config_and_no_finetuning_config_raises_value_error(self, tmp_path):
        """Checkpoint with empty model_config and no finetuning_config must raise ValueError."""
        ckpt_path = tmp_path / "broken.ckpt"
        hyper_params = {
            "mode": "single-species",
            "species": "human",
            "target_names": ["t1"],
            "model_config": {},  # no _target_
            "finetuning_config": None,  # no finetuning either
        }
        self._save_checkpoint(ckpt_path, hyper_params)

        with patch("enhancerdesigner.models.lightning_module.BaseLightningModule"):
            from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint

            with pytest.raises(ValueError, match="_target_"):
                load_model_from_lightning_checkpoint(ckpt_path)


# ---------------------------------------------------------------------------
# Tests for load_model_from_checkpoint (universal entry point)
# ---------------------------------------------------------------------------


class TestLoadModelFromCheckpoint:
    """Delegation and validation tests for load_model_from_checkpoint."""

    def test_lightning_source_delegates_to_lightning_loader(self, tmp_path):
        """source='lightning' should call load_model_from_lightning_checkpoint."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_checkpoint

        fake_model = MagicMock()
        with patch(
            "enhancerdesigner.models.checkpoint_utils.load_model_from_lightning_checkpoint",
            return_value=fake_model,
        ) as mock_loader:
            result = load_model_from_checkpoint(
                checkpoint_path=tmp_path / "ckpt.ckpt",
                source="lightning",
                map_location="cpu",
            )

        mock_loader.assert_called_once_with(tmp_path / "ckpt.ckpt", map_location="cpu")
        assert result is fake_model

    def test_huggingface_source_delegates_to_pretrained_loader(self):
        """source='huggingface' should call load_model_from_pretrained with model_type."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_checkpoint

        fake_model = MagicMock()
        with patch(
            "enhancerdesigner.models.checkpoint_utils.load_model_from_pretrained",
            return_value=fake_model,
        ) as mock_loader:
            result = load_model_from_checkpoint(
                model_name="EleutherAI/enformer-official-rough",
                source="huggingface",
                model_type="enformer",
            )

        mock_loader.assert_called_once_with(
            "EleutherAI/enformer-official-rough", source="huggingface", model_type="enformer"
        )
        assert result is fake_model

    def test_lightning_source_without_checkpoint_path_raises(self):
        """source='lightning' without checkpoint_path should raise ValueError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_checkpoint

        with pytest.raises(ValueError, match="checkpoint_path"):
            load_model_from_checkpoint(source="lightning")

    def test_huggingface_source_without_model_name_raises(self):
        """source='huggingface' without model_name should raise ValueError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_checkpoint

        with pytest.raises(ValueError, match="model_name"):
            load_model_from_checkpoint(source="huggingface")

    def test_unknown_source_raises(self):
        """Unrecognised source string should raise ValueError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_checkpoint

        with pytest.raises(ValueError, match="Unknown source"):
            load_model_from_checkpoint(source="s3")


class TestLoadModelFromPretrainedHuggingface:
    """Tests for source='huggingface' in load_model_from_pretrained."""

    def test_enformer_model_type_loads_enformer(self):
        """model_type='enformer' should call EnformerWrapper.from_pretrained."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with patch(
            "enhancerdesigner.models.enformer.EnformerWrapper.from_pretrained",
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
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with patch(
            "enhancerdesigner.models.borzoi.BorzoiWrapper.from_pretrained",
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
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="model_type"):
            load_model_from_pretrained(
                "some-org/some-model",
                source="huggingface",
            )

    def test_unknown_model_type_raises(self):
        """source='huggingface' with unsupported model_type should raise ValueError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unknown model_type"):
            load_model_from_pretrained(
                "some-org/some-model",
                source="huggingface",
                model_type="cnn",
            )


class TestLoadModelFromPretrainedHuggingfaceCheckpoint:
    """Tests for source='huggingface_checkpoint' in load_model_from_pretrained."""

    @patch("huggingface_hub.hf_hub_download")
    @patch("enhancerdesigner.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_dilated_cnn_downloads_and_loads(self, mock_load_ckpt, mock_hf_download):
        """source='huggingface_checkpoint' with architecture='dilated_cnn' should download
        and delegate to load_dilated_cnn_from_lightning_checkpoint."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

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
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="architecture"):
            load_model_from_pretrained(
                "your-org/dilated-cnn-human",
                source="huggingface_checkpoint",
                filename="model.ckpt",
            )

    def test_unsupported_architecture_raises(self):
        """source='huggingface_checkpoint' with unknown architecture should raise ValueError."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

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
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unknown source"):
            load_model_from_pretrained("some/model", source="gcs")


# ---------------------------------------------------------------------------
# Tests for skip_pretrained_load (Issue #161)
# ---------------------------------------------------------------------------


class TestSkipPretrainedLoad:
    """Tests that skip_pretrained_load=True bypasses HuggingFace downloads."""

    def test_enformer_skeleton_does_not_call_from_pretrained(self):
        """With skip_pretrained_load=True, EnformerWrapper.from_pretrained is never called."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_wrapper = MagicMock()
        with patch("enhancerdesigner.models.enformer.EnformerWrapper") as mock_cls:
            mock_cls.from_pretrained = MagicMock()
            mock_cls.return_value = fake_wrapper

            result = load_model_from_pretrained(
                "EleutherAI/enformer-official-rough",
                source="huggingface",
                model_type="enformer",
                skip_pretrained_load=True,
            )

        mock_cls.from_pretrained.assert_not_called()
        mock_cls.assert_called_once_with(output_heads=ENFORMER_PRETRAINED_HEADS)
        assert result is fake_wrapper

    def test_borzoi_skeleton_does_not_call_from_pretrained(self):
        """With skip_pretrained_load=True, BorzoiWrapper.from_pretrained is never called."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_wrapper = MagicMock()
        with patch("enhancerdesigner.models.borzoi.BorzoiWrapper") as mock_cls:
            mock_cls.from_pretrained = MagicMock()
            mock_cls.return_value = fake_wrapper

            result = load_model_from_pretrained(
                "johahi/borzoi-replicate-0",
                source="huggingface",
                model_type="borzoi",
                skip_pretrained_load=True,
            )

        mock_cls.from_pretrained.assert_not_called()
        mock_cls.assert_called_once_with(output_heads=BORZOI_PRETRAINED_HEADS)
        assert result is fake_wrapper

    def test_alphagenome_skeleton_does_not_call_from_pretrained(self):
        """With skip_pretrained_load=True, AlphaGenomeWrapper.from_pretrained is never called."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_wrapper = MagicMock()
        with patch("enhancerdesigner.models.alphagenome.AlphaGenomeWrapper") as mock_cls:
            mock_cls.from_pretrained = MagicMock()
            mock_cls.return_value = fake_wrapper

            result = load_model_from_pretrained(
                "gtca/alphagenome_pytorch",
                source="alphagenome",
                skip_pretrained_load=True,
                primary_modality="atac",
                primary_resolution=128,
            )

        mock_cls.from_pretrained.assert_not_called()
        assert result is fake_wrapper

    def test_alphagenome_skeleton_passes_modality_and_resolution(self):
        """AlphaGenome skeleton forwards primary_modality and primary_resolution."""
        from enhancerdesigner.models.checkpoint_utils import _build_alphagenome_skeleton

        fake_wrapper = MagicMock()
        with patch("enhancerdesigner.models.alphagenome.AlphaGenomeWrapper") as mock_cls:
            mock_cls.return_value = fake_wrapper

            _build_alphagenome_skeleton({"primary_modality": "dnase", "primary_resolution": 128})

        call_kwargs = mock_cls.call_args[1]
        assert call_kwargs["primary_modality"] == "dnase"
        assert call_kwargs["primary_resolution"] == 128

    def test_huggingface_skeleton_unknown_model_type_raises(self):
        """_build_huggingface_skeleton raises ValueError for unsupported model_type."""
        from enhancerdesigner.models.checkpoint_utils import _build_huggingface_skeleton

        with pytest.raises(ValueError, match="skip_pretrained_load=True is not supported"):
            _build_huggingface_skeleton("unknown_arch", {})

    def test_huggingface_checkpoint_source_warns_and_still_downloads(self):
        """skip_pretrained_load=True with source='huggingface_checkpoint' logs a warning and proceeds."""
        from enhancerdesigner.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with patch("huggingface_hub.hf_hub_download", return_value="/tmp/model.ckpt"):
            with patch(
                "enhancerdesigner.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint",
                return_value=fake_model,
            ) as mock_load:
                result = load_model_from_pretrained(
                    "your-org/dilated-cnn-human",
                    source="huggingface_checkpoint",
                    filename="model.ckpt",
                    architecture="dilated_cnn",
                    skip_pretrained_load=True,
                )

        # Still downloads and loads despite the flag
        mock_load.assert_called_once()
        assert result is fake_model

    def test_lightning_module_skip_flag_propagates_to_factory(self):
        """_skip_pretrained_load=True propagates to the pretrained model factory."""
        import torch.nn as nn

        from enhancerdesigner.models.lightning_module import BaseLightningModule

        # Minimal config so BaseLightningModule can init the model path via finetuning_config
        finetuning_config = {
            "pretrained_model": {
                "_target_": "enhancerdesigner.models.checkpoint_utils.load_model_from_pretrained",
                "model_name": "EleutherAI/enformer-official-rough",
                "source": "huggingface",
                "model_type": "enformer",
            },
            "adapter": {"model_type": "enformer"},
            "freezing": {"unfreeze_groups": ["head"]},
        }

        fake_pretrained = MagicMock(spec=nn.Module)
        fake_pretrained.forward = MagicMock()
        # EnformerAdapter needs model.model
        fake_pretrained.model = MagicMock(spec=nn.Module)

        fake_adapted = MagicMock(spec=nn.Module)
        fake_adapted.target_names = ["t1", "t2"]

        target_names = ["t1", "t2"]
        base_kwargs = {
            "mode": "single-species",
            "species": "human",
            "target_names": target_names,
            "model_config": {},
            "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
            "scheduler_config": {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 1},
            "loss_fn_config": {"_target_": "torch.nn.PoissonNLLLoss"},
            "learning_rate": 1e-4,
            "train_metrics_config": [],
            "val_metrics_config": [],
            "finetuning_config": finetuning_config,
        }

        captured_kwargs: dict = {}

        def fake_load_pretrained(model_name, **kwargs):
            captured_kwargs.update(kwargs)
            return fake_pretrained

        with patch(
            "enhancerdesigner.models.checkpoint_utils.load_model_from_pretrained",
            side_effect=fake_load_pretrained,
        ):
            with patch(
                "enhancerdesigner.models.head_adapters.get_adapter_for_model",
                return_value=fake_adapted,
            ):
                with patch("enhancerdesigner.training.freezing.apply_freezing_config"):
                    BaseLightningModule(**base_kwargs, _skip_pretrained_load=True)

        assert captured_kwargs.get("skip_pretrained_load") is True

    def test_lightning_module_skip_flag_not_in_hparams(self):
        """_skip_pretrained_load is not saved in hyperparameters."""
        import torch.nn as nn

        from enhancerdesigner.models.lightning_module import BaseLightningModule

        target_names = ["t1"]
        base_kwargs = {
            "mode": "single-species",
            "species": "human",
            "target_names": target_names,
            "model_config": {"_target_": "tests.models.test_checkpoint_loading._make_fake_model"},
            "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
            "scheduler_config": {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 1},
            "loss_fn_config": {"_target_": "torch.nn.PoissonNLLLoss"},
            "learning_rate": 1e-4,
            "train_metrics_config": [],
            "val_metrics_config": [],
        }

        fake_model = MagicMock(spec=nn.Module)
        fake_model.target_names = target_names

        with patch("hydra.utils.instantiate", return_value=fake_model):
            module = BaseLightningModule(**base_kwargs, _skip_pretrained_load=False)

        assert "_skip_pretrained_load" not in module.hparams
