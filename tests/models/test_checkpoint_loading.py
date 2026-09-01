"""
Tests for checkpoint construction helpers.

Covers:
- load_enformer_from_lightning_checkpoint: metadata propagation for the
  Enformer-specific loader.
- load_model_from_pretrained: loading native foundation weights (Enformer,
  Borzoi) and Lightning .ckpt files hosted on the HuggingFace Hub.
- The shared loaders behind it and load_model: S3 download, HuggingFace
  checkpoint download, architecture detection and generic reconstruction.

The unified inference entry point (load_model) is tested in
tests/models/test_model_zoo.py.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from regrex.models.checkpoint_utils import (
    _build_from_architecture,
    _load_via_lightning_module,
    download_from_s3,
    load_hf_checkpoint,
    load_lightning_checkpoint,
    load_pretrained_weights,
)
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

    @patch("regrex.models.enformer.torch.load")
    @patch("regrex.models.enformer.Path")
    def test_reconstructs_retained_checkpoint_heads(self, mock_path_cls, mock_torch_load):
        """A human-only fine-tune checkpoint can retain human and mouse heads."""
        from regrex.models.enformer import load_enformer_from_lightning_checkpoint

        fake_lightning = MagicMock()
        fake_lightning.model = MagicMock(input_length=ENFORMER_DEFAULT_INPUT_LENGTH)
        mock_torch_load.return_value = {
            "hyper_parameters": {
                "species": ["human"],
                "target_names": {"human": ["h"], "mouse": ["m"]},
                "model_config": {},
            },
            "state_dict": {
                "model.model._heads.human.0.weight": torch.ones(1),
                "model.model._heads.mouse.0.weight": torch.ones(1),
            },
        }
        mock_path_cls.return_value.exists.return_value = True

        with patch(
            "regrex.models.lightning_module.BaseLightningModule",
            return_value=fake_lightning,
        ) as mock_lightning_cls:
            load_enformer_from_lightning_checkpoint("fake/path.ckpt")

        assert mock_lightning_cls.call_args.kwargs["model_species"] == ["human", "mouse"]


def _save_lightning_checkpoint(path: Path, model_config: dict, **hyper_parameters) -> Path:
    """Write a minimal synthetic Lightning checkpoint with the given model config."""
    torch.save({"hyper_parameters": {"model_config": model_config, **hyper_parameters}, "state_dict": {}}, path)
    return path


DILATED_CNN_CONFIG = {"_target_": "regrex.models.dilated_cnn.DilatedCNN"}


class TestLoadModelFromPretrainedHuggingface:
    """Tests for source='huggingface' in load_model_from_pretrained."""

    @pytest.mark.parametrize(
        ("model_type", "loader"),
        [
            ("enformer", "regrex.models.enformer.EnformerWrapper.from_pretrained"),
            ("borzoi", "regrex.models.borzoi.BorzoiWrapper.from_pretrained"),
        ],
    )
    def test_loads_wrapper_with_resolved_token(self, model_type, loader):
        """The wrapper receives the token resolved by get_hf_token, like load_model's zoo path."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        fake_model = MagicMock()
        with (
            patch("regrex.hub.auth.get_hf_token", return_value="env-token") as mock_token,
            patch(loader, return_value=fake_model) as mock_loader,
        ):
            result = load_model_from_pretrained("org/weights", source="huggingface", model_type=model_type)

        mock_token.assert_called_once_with(None)
        mock_loader.assert_called_once_with("org/weights", token="env-token")
        assert result is fake_model

    def test_forwards_wrapper_kwargs_and_explicit_token(self):
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with (
            patch("regrex.hub.auth.get_hf_token", side_effect=lambda token: token),
            patch("regrex.models.enformer.EnformerWrapper.from_pretrained") as mock_loader,
        ):
            load_model_from_pretrained(
                "org/weights", source="huggingface", model_type="enformer", token="explicit", use_tf_gamma=False
            )

        mock_loader.assert_called_once_with("org/weights", token="explicit", use_tf_gamma=False)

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

        with pytest.raises(ValueError, match="not supported for architecture 'cnn'"):
            load_model_from_pretrained(
                "some-org/some-model",
                source="huggingface",
                model_type="cnn",
            )


class TestLoadModelFromPretrainedHuggingfaceCheckpoint:
    """Tests for source='huggingface_checkpoint' in load_model_from_pretrained.

    This source shares load_hf_checkpoint with load_model, so a checkpoint that
    loads by zoo name also loads as a finetuning starting point.
    """

    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files", return_value=["README.md", "best.ckpt"])
    @patch("regrex.hub.auth.get_hf_token", return_value="env-token")
    def test_downloads_with_token_and_detects_architecture(
        self, _mock_token, mock_list, mock_hf_download, mock_loader, tmp_path
    ):
        """A repo pushed with its own checkpoint name loads like it does in load_model: token, discovery, detection."""
        from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR, load_model_from_pretrained

        ckpt = _save_lightning_checkpoint(tmp_path / "best.ckpt", DILATED_CNN_CONFIG)
        mock_hf_download.return_value = str(ckpt)
        fake_model = MagicMock()
        mock_loader.return_value = fake_model

        result = load_model_from_pretrained("your-org/dilated-cnn-human", source="huggingface_checkpoint")

        mock_list.assert_called_once_with("your-org/dilated-cnn-human", token="env-token")
        mock_hf_download.assert_called_once_with(
            repo_id="your-org/dilated-cnn-human",
            filename="best.ckpt",
            token="env-token",
            cache_dir=str(DEFAULT_CACHE_DIR / "huggingface"),
        )
        mock_loader.assert_called_once_with(ckpt, map_location=None)
        assert result is fake_model

    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    @patch("huggingface_hub.hf_hub_download")
    @patch("regrex.hub.auth.get_hf_token", return_value=None)
    def test_matching_architecture_and_map_location(self, _mock_token, mock_hf_download, mock_loader, tmp_path):
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        ckpt = _save_lightning_checkpoint(tmp_path / "weights.ckpt", DILATED_CNN_CONFIG)
        mock_hf_download.return_value = str(ckpt)

        load_model_from_pretrained(
            "your-org/dilated-cnn-human",
            source="huggingface_checkpoint",
            filename="weights.ckpt",
            architecture="dilated_cnn",
            map_location="cpu",
        )

        assert mock_hf_download.call_args.kwargs["filename"] == "weights.ckpt"
        mock_loader.assert_called_once_with(ckpt, map_location="cpu")

    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files", return_value=["model.ckpt"])
    @patch("regrex.hub.auth.get_hf_token", return_value=None)
    def test_architecture_contradicting_checkpoint_raises(self, _mock_token, _mock_list, mock_hf_download, tmp_path):
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        ckpt = _save_lightning_checkpoint(tmp_path / "model.ckpt", DILATED_CNN_CONFIG)
        mock_hf_download.return_value = str(ckpt)

        with pytest.raises(ValueError, match="declares architecture 'dilated_cnn', not the expected 'enformer'"):
            load_model_from_pretrained(
                "your-org/dilated-cnn-human", source="huggingface_checkpoint", architecture="enformer"
            )

    @patch("regrex.models.checkpoint_utils._load_via_lightning_module")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files", return_value=["model.ckpt"])
    @patch("regrex.hub.auth.get_hf_token", return_value=None)
    def test_finetuned_checkpoint_rebuilds_generically(
        self, _mock_token, _mock_list, mock_hf_download, mock_generic, tmp_path
    ):
        """A finetuning-format checkpoint (no model_config target) no longer needs an architecture."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        ckpt = _save_lightning_checkpoint(tmp_path / "model.ckpt", {}, finetuning_config={"adapter": {}})
        mock_hf_download.return_value = str(ckpt)
        fake_model = MagicMock()
        mock_generic.return_value = fake_model

        result = load_model_from_pretrained("your-org/finetuned", source="huggingface_checkpoint")

        mock_generic.assert_called_once_with(ckpt)
        assert result is fake_model

    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    @patch("huggingface_hub.hf_hub_download")
    @patch("regrex.hub.auth.get_hf_token", return_value=None)
    def test_architecture_that_cannot_be_checked_raises(self, _mock_token, mock_hf_download, mock_loader, tmp_path):
        """A finetuning checkpoint declares no architecture; an expectation must not route it to a dedicated loader."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        ckpt = _save_lightning_checkpoint(tmp_path / "model.ckpt", {}, finetuning_config={"adapter": {}})
        mock_hf_download.return_value = str(ckpt)

        with pytest.raises(
            ValueError, match="declares no architecture, so the expected 'dilated_cnn' cannot be checked"
        ):
            load_model_from_pretrained(
                "your-org/finetuned",
                source="huggingface_checkpoint",
                filename="model.ckpt",
                architecture="dilated_cnn",
            )
        mock_loader.assert_not_called()

    @patch("huggingface_hub.hf_hub_download")
    def test_unsupported_architecture_raises_before_download(self, mock_hf_download):
        """source='huggingface_checkpoint' with unknown architecture should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unsupported architecture 'unknown_arch'"):
            load_model_from_pretrained(
                "your-org/unknown-model",
                source="huggingface_checkpoint",
                filename="model.ckpt",
                architecture="unknown_arch",
            )
        mock_hf_download.assert_not_called()

    def test_unknown_source_raises(self):
        """An unrecognised source string should raise ValueError."""
        from regrex.models.checkpoint_utils import load_model_from_pretrained

        with pytest.raises(ValueError, match="Unknown source"):
            load_model_from_pretrained("some/model", source="gcs")


class TestDownloadFromS3:
    """Tests for the S3 download helper."""

    def test_returns_cached_path_if_exists(self, tmp_path):
        """No download should happen when the file already exists."""
        cached = tmp_path / "test" / "checkpoint.ckpt"
        cached.parent.mkdir(parents=True)
        cached.write_text("fake checkpoint")

        result = download_from_s3(
            "s3://bucket/test/checkpoint.ckpt",
            cache_dir=tmp_path,
        )

        assert result == cached

    @patch("boto3.client")
    def test_downloads_when_not_cached(self, mock_boto3_client, tmp_path):
        mock_client = MagicMock()
        mock_boto3_client.return_value = mock_client

        result = download_from_s3(
            "s3://bucket/enformer/bg/checkpoint.ckpt",
            cache_dir=tmp_path,
        )

        expected = tmp_path / "enformer" / "bg" / "checkpoint.ckpt"
        assert result == expected
        assert expected.exists()  # temp file was renamed into place
        mock_boto3_client.assert_called_once_with("s3")
        bucket_arg, key_arg, dest_arg = mock_client.download_file.call_args.args
        assert (bucket_arg, key_arg) == ("bucket", "enformer/bg/checkpoint.ckpt")
        assert dest_arg.endswith(".tmp")  # downloaded to a temp file, then renamed

    @patch("boto3.client")
    def test_failed_download_leaves_no_cached_file(self, mock_boto3_client, tmp_path):
        """An interrupted download must not poison the cache."""
        mock_client = MagicMock()
        mock_client.download_file.side_effect = OSError("connection reset")
        mock_boto3_client.return_value = mock_client

        with pytest.raises(OSError, match="connection reset"):
            download_from_s3("s3://bucket/test/checkpoint.ckpt", cache_dir=tmp_path)

        assert not (tmp_path / "test" / "checkpoint.ckpt").exists()
        assert list((tmp_path / "test").glob("*.tmp")) == []  # temp file cleaned up

    def test_missing_boto3_raises_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "boto3", None)
        with pytest.raises(ImportError, match="requires boto3"):
            download_from_s3("s3://bucket/test/checkpoint.ckpt", cache_dir=tmp_path)

    @patch("boto3.client")
    def test_forwards_s3_kwargs(self, mock_boto3_client, tmp_path):
        mock_client = MagicMock()
        mock_boto3_client.return_value = mock_client

        download_from_s3(
            "s3://bucket/test/checkpoint.ckpt",
            cache_dir=tmp_path,
            s3_kwargs={"aws_access_key_id": "AKID", "aws_secret_access_key": "SECRET"},
        )

        mock_boto3_client.assert_called_once_with(
            "s3",
            aws_access_key_id="AKID",
            aws_secret_access_key="SECRET",
        )

    def test_invalid_s3_path_no_scheme(self, tmp_path):
        with pytest.raises(ValueError, match="must start with 's3://'"):
            download_from_s3("https://bucket/key", cache_dir=tmp_path)

    def test_invalid_s3_path_no_key(self, tmp_path):
        with pytest.raises(ValueError, match="must include a key"):
            download_from_s3("s3://bucket", cache_dir=tmp_path)

    def test_path_traversal_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="escapes cache directory"):
            download_from_s3("s3://bucket/../../etc/passwd", cache_dir=tmp_path)


class TestLoadPretrainedWeights:
    """Tests for the native pretrained-weight loader helper."""

    def test_unsupported_architecture_raises(self):
        with pytest.raises(ValueError, match="Pretrained-weight loading not supported"):
            load_pretrained_weights("dilated_cnn", "some/model")


class TestBuildFromArchitecture:
    """Tests for dispatching an auto-detected architecture to its loader."""

    @patch("regrex.models.enformer.load_enformer_from_lightning_checkpoint")
    def test_enformer_dispatches_correctly(self, mock_loader):
        mock_loader.return_value = MagicMock(spec=nn.Module)
        _build_from_architecture("enformer", Path("/fake.ckpt"), "cpu")
        mock_loader.assert_called_once_with(Path("/fake.ckpt"), map_location="cpu")

    @patch("regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_dilated_cnn_dispatches_correctly(self, mock_loader):
        mock_loader.return_value = MagicMock(spec=nn.Module)
        _build_from_architecture("dilated_cnn", Path("/fake.ckpt"), "cuda:0")
        mock_loader.assert_called_once_with(Path("/fake.ckpt"), map_location="cuda:0")

    @pytest.mark.parametrize("architecture", ["alphagenome", "mystery_arch"])
    @patch("regrex.models.checkpoint_utils._load_via_lightning_module")
    def test_architecture_without_dedicated_loader_falls_back(self, mock_fallback, architecture):
        """AlphaGenome (no dedicated loader) and unknown archs reconstruct generically."""
        mock_model = MagicMock(spec=nn.Module)
        mock_fallback.return_value = mock_model
        result = _build_from_architecture(architecture, Path("/fake.ckpt"), None)
        mock_fallback.assert_called_once_with(Path("/fake.ckpt"))
        assert result is mock_model


class TestLoadHfCheckpoint:
    """Tests for the HuggingFace Lightning-checkpoint loader."""

    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("regrex.models.checkpoint_utils.load_lightning_checkpoint")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files")
    def test_downloads_and_loads_ckpt(self, mock_list, mock_download, mock_load_ckpt, _mock_token):
        mock_list.return_value = ["model.ckpt", "README.md"]
        mock_download.return_value = "/tmp/cached/model.ckpt"
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = load_hf_checkpoint("org/model", token="token")

        mock_list.assert_called_once_with("org/model", token="token")
        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with(Path("/tmp/cached/model.ckpt"), device=None, architecture=None)
        assert result is mock_model

    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("huggingface_hub.list_repo_files")
    def test_no_ckpt_file_raises(self, mock_list, _mock_token):
        mock_list.return_value = ["README.md", "config.json"]

        with pytest.raises(ValueError, match="No .ckpt file found"):
            load_hf_checkpoint("org/model", token="token")

    @pytest.mark.parametrize(
        "error", [RepositoryNotFoundError("404 Repository Not Found"), GatedRepoError("403 gated repo")]
    )
    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files")
    def test_failed_repo_listing_keeps_hub_error(self, mock_list, mock_download, _mock_token, error):
        """A Hub error keeps its type so callers can tell a missing repo from a gated one."""
        mock_list.side_effect = error

        with pytest.raises(type(error)) as raised:
            load_hf_checkpoint("org/nonexistent", token="token")
        assert raised.value is error
        mock_download.assert_not_called()


class TestLoadLightningCheckpoint:
    """Tests for the shared local-checkpoint loading primitive."""

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            load_lightning_checkpoint(tmp_path / "missing.ckpt")

    @patch("regrex.models.checkpoint_utils._build_from_architecture")
    @patch("regrex.hub.model_card._get_architecture", return_value="dilated_cnn")
    @patch("torch.load")
    def test_auto_detects_and_dispatches(self, mock_torch_load, _mock_arch, mock_build, tmp_path):
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_text("fake")
        mock_torch_load.return_value = {"hyper_parameters": {}}
        mock_model = MagicMock(spec=nn.Module)
        mock_build.return_value = mock_model

        result = load_lightning_checkpoint(ckpt, device="cpu")

        mock_build.assert_called_once_with("dilated_cnn", ckpt, "cpu")
        assert result is mock_model

    @patch("regrex.models.checkpoint_utils._load_via_lightning_module")
    @patch("regrex.hub.model_card._get_architecture", return_value=None)
    @patch("torch.load")
    def test_undetectable_architecture_falls_back(self, mock_torch_load, _mock_arch, mock_fallback, tmp_path):
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_text("fake")
        mock_torch_load.return_value = {"hyper_parameters": {"finetuning_config": {"adapter": {}}}}
        mock_model = MagicMock(spec=nn.Module)
        mock_fallback.return_value = mock_model

        result = load_lightning_checkpoint(ckpt, device="cpu")

        mock_fallback.assert_called_once_with(ckpt)
        assert result is mock_model


class TestLoadViaLightningModule:
    """Tests for the generic LightningModule reconstruction fallback."""

    def _save_checkpoint(self, path, hyper_parameters):
        import torch

        torch.save({"hyper_parameters": hyper_parameters, "state_dict": {}}, path)

    def test_finetuning_config_checkpoint_reconstructs(self, tmp_path):
        ckpt = tmp_path / "finetune.ckpt"
        self._save_checkpoint(ckpt, {"model_config": {}, "finetuning_config": {"adapter": {}}})
        fake_model = MagicMock(spec=nn.Module)
        fake_module = MagicMock()
        fake_module.model = fake_model

        with patch("regrex.models.lightning_module.BaseLightningModule", return_value=fake_module):
            result = _load_via_lightning_module(ckpt)

        assert result is fake_model
        fake_module.load_state_dict.assert_called_once_with({})

    def test_missing_target_and_finetuning_config_raises(self, tmp_path):
        ckpt = tmp_path / "broken.ckpt"
        self._save_checkpoint(ckpt, {"model_config": {}, "finetuning_config": None})
        with pytest.raises(ValueError, match="cannot reconstruct model"):
            _load_via_lightning_module(ckpt)
