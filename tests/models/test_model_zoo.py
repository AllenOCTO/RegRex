"""Tests for the model zoo registry and the unified load_model dispatcher."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn
import yaml

from regrex.models.model_zoo import (
    _build_from_architecture,
    _download_from_s3,
    _load_from_hf_repo,
    _load_local_checkpoint,
    _load_pretrained_weights,
    _load_registry,
    _load_via_lightning_module,
    list_models,
    load_model,
)


@pytest.fixture()
def sample_registry(tmp_path):
    """Write a minimal YAML registry covering all three source types."""
    data = {
        "test-pretrained-model": {
            "description": "Native pretrained foundation weights",
            "architecture": "enformer",
            "source": "pretrained",
            "path": "EleutherAI/enformer-official-rough",
        },
        "test-hf-model": {
            "description": "A Lightning .ckpt hosted on HuggingFace",
            "architecture": "enformer",
            "source": "checkpoint",
            "path": "org/bg-enformer",
        },
        "test-hf-dilated-cnn": {
            "description": "A dilated CNN .ckpt hosted on HuggingFace",
            "architecture": "dilated_cnn",
            "source": "checkpoint",
            "path": "org/bg-dilated-cnn",
        },
        "test-s3-model": {
            "description": "A test S3 model",
            "architecture": "dilated_cnn",
            "source": "checkpoint",
            "path": "s3://bucket/test/checkpoint.ckpt",
        },
    }
    p = tmp_path / "model_zoo.yaml"
    p.write_text(yaml.dump(data))
    return p


class TestLoadRegistry:
    """Tests for YAML registry loading and validation."""

    def test_loads_default_registry(self):
        registry = _load_registry()
        assert isinstance(registry, dict)
        assert len(registry) > 0

    def test_loads_custom_registry(self, sample_registry):
        registry = _load_registry(sample_registry)
        assert "test-hf-model" in registry
        assert "test-s3-model" in registry

    def test_missing_field_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(yaml.dump({"broken": {"description": "no other fields"}}))
        with pytest.raises(ValueError, match="missing fields"):
            _load_registry(bad)

    def test_empty_registry_raises(self, tmp_path):
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        with pytest.raises(ValueError, match="empty"):
            _load_registry(empty)

    def test_non_mapping_registry_raises(self, tmp_path):
        bad = tmp_path / "list.yaml"
        bad.write_text(yaml.dump(["a", "b"]))
        with pytest.raises(ValueError, match="must be a mapping"):
            _load_registry(bad)

    def test_null_entry_raises(self, tmp_path):
        bad = tmp_path / "null_entry.yaml"
        bad.write_text("broken:\n")
        with pytest.raises(ValueError, match="must be a mapping"):
            _load_registry(bad)


class TestListModels:
    """Tests for list_models()."""

    def test_returns_dict(self, sample_registry):
        result = list_models(registry_path=sample_registry)
        assert isinstance(result, dict)

    def test_all_registry_entries_present(self, sample_registry):
        result = list_models(registry_path=sample_registry)
        assert set(result.keys()) == {
            "test-pretrained-model",
            "test-hf-model",
            "test-hf-dilated-cnn",
            "test-s3-model",
        }

    def test_values_are_strings(self, sample_registry):
        for desc in list_models(registry_path=sample_registry).values():
            assert isinstance(desc, str)


class TestLoadModelValidation:
    """Tests for load_model input validation."""

    def test_unknown_model_raises(self, sample_registry):
        with pytest.raises(ValueError, match="Unknown model 'no-such-model'"):
            load_model("no-such-model", registry_path=sample_registry)

    def test_unknown_model_lists_available(self, sample_registry):
        with pytest.raises(ValueError, match="Available models:"):
            load_model("no-such-model", registry_path=sample_registry)

    def test_missing_local_ckpt_raises(self, sample_registry, tmp_path):
        missing = tmp_path / "does-not-exist.ckpt"
        with pytest.raises(FileNotFoundError, match="does not exist"):
            load_model(str(missing), registry_path=sample_registry)

    def test_invalid_mode_raises(self, sample_registry):
        with pytest.raises(ValueError, match="Invalid mode"):
            load_model("test-pretrained-model", mode="inference", registry_path=sample_registry)

    def test_bigwig_registry_source_is_not_a_model(self, tmp_path):
        registry = tmp_path / "registry.yaml"
        registry.write_text(
            yaml.safe_dump(
                {
                    "test-bigwig": {
                        "description": "Measured signal",
                        "architecture": "bigwig",
                        "source": "bigwig",
                        "path": "tracks.yaml",
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="Unsupported source 'bigwig'"):
            load_model("test-bigwig", registry_path=registry)


class TestLoadModelMode:
    """Tests that load_model puts the model in the requested mode."""

    @patch("regrex.models.model_zoo._load_pretrained_weights")
    def test_eval_mode_is_default(self, mock_pretrained, sample_registry):
        model = nn.Linear(1, 1).train()
        mock_pretrained.return_value = model
        load_model("test-pretrained-model", registry_path=sample_registry)
        assert not model.training

    @patch("regrex.models.model_zoo._load_pretrained_weights")
    def test_train_mode_requested(self, mock_pretrained, sample_registry):
        model = nn.Linear(1, 1).eval()
        mock_pretrained.return_value = model
        load_model("test-pretrained-model", mode="train", registry_path=sample_registry)
        assert model.training


class TestLoadModelPretrained:
    """Tests for the 'pretrained' source (native foundation weights)."""

    @patch("regrex.models.model_zoo._load_pretrained_weights")
    def test_dispatches_to_pretrained(self, mock_pretrained, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_pretrained.return_value = mock_model

        result = load_model("test-pretrained-model", registry_path=sample_registry)

        mock_pretrained.assert_called_once_with("enformer", "EleutherAI/enformer-official-rough", hf_token=None)
        assert result is mock_model

    @patch("regrex.models.model_zoo._load_pretrained_weights")
    def test_passes_hf_token(self, mock_pretrained, sample_registry):
        mock_pretrained.return_value = MagicMock(spec=nn.Module)

        load_model("test-pretrained-model", registry_path=sample_registry, hf_token="my-secret-token")

        mock_pretrained.assert_called_once_with(
            "enformer", "EleutherAI/enformer-official-rough", hf_token="my-secret-token"
        )


class TestLoadModelHuggingFaceCheckpoint:
    """Tests for the 'huggingface' source (Lightning .ckpt in an HF repo)."""

    @patch("regrex.models.model_zoo._load_from_hf_repo")
    def test_dispatches_to_hf_repo(self, mock_hf_repo, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf_repo.return_value = mock_model

        result = load_model("test-hf-model", registry_path=sample_registry)

        mock_hf_repo.assert_called_once()
        assert mock_hf_repo.call_args[0][0] == "org/bg-enformer"
        assert mock_hf_repo.call_args[1]["hf_token"] is None
        assert result is mock_model

    @patch("regrex.models.model_zoo._load_pretrained_weights")
    @patch("regrex.models.model_zoo._load_from_hf_repo")
    def test_dilated_cnn_routes_to_ckpt_not_pretrained(self, mock_hf_repo, mock_pretrained, sample_registry):
        """Regression test for #241: a dilated_cnn HF entry must load its .ckpt.

        Before the fix, ``source: huggingface`` routed through the native
        ``from_pretrained`` path, which raised
        ``ValueError: HuggingFace loading not supported for architecture 'dilated_cnn'``.
        """
        mock_hf_repo.return_value = MagicMock(spec=nn.Module)

        load_model("test-hf-dilated-cnn", registry_path=sample_registry)

        mock_hf_repo.assert_called_once()
        assert mock_hf_repo.call_args[0][0] == "org/bg-dilated-cnn"
        mock_pretrained.assert_not_called()


class TestLoadModelS3:
    """Tests for S3 source dispatching."""

    @patch("regrex.models.model_zoo._load_local_checkpoint")
    @patch("regrex.models.model_zoo._download_from_s3")
    def test_dispatches_to_s3(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/tmp/cached.ckpt")
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = load_model("test-s3-model", device="cpu", registry_path=sample_registry)

        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with(Path("/tmp/cached.ckpt"), device="cpu")
        assert result is mock_model

    @patch("regrex.models.model_zoo._load_local_checkpoint")
    @patch("regrex.models.model_zoo._download_from_s3")
    def test_custom_cache_dir(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/custom/cached.ckpt")
        mock_load_ckpt.return_value = MagicMock(spec=nn.Module)

        load_model("test-s3-model", cache_dir="/custom/cache", registry_path=sample_registry)

        assert mock_download.call_args[1].get("cache_dir") == Path("/custom/cache")


class TestDownloadFromS3:
    """Tests for the S3 download helper."""

    def test_returns_cached_path_if_exists(self, tmp_path):
        """No download should happen when the file already exists."""
        cached = tmp_path / "test" / "checkpoint.ckpt"
        cached.parent.mkdir(parents=True)
        cached.write_text("fake checkpoint")

        result = _download_from_s3(
            "s3://bucket/test/checkpoint.ckpt",
            cache_dir=tmp_path,
        )

        assert result == cached

    @patch("boto3.client")
    def test_downloads_when_not_cached(self, mock_boto3_client, tmp_path):
        mock_client = MagicMock()
        mock_boto3_client.return_value = mock_client

        result = _download_from_s3(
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
            _download_from_s3("s3://bucket/test/checkpoint.ckpt", cache_dir=tmp_path)

        assert not (tmp_path / "test" / "checkpoint.ckpt").exists()
        assert list((tmp_path / "test").glob("*.tmp")) == []  # temp file cleaned up

    def test_missing_boto3_raises_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "boto3", None)
        with pytest.raises(ImportError, match="requires boto3"):
            _download_from_s3("s3://bucket/test/checkpoint.ckpt", cache_dir=tmp_path)

    @patch("boto3.client")
    def test_forwards_s3_kwargs(self, mock_boto3_client, tmp_path):
        mock_client = MagicMock()
        mock_boto3_client.return_value = mock_client

        _download_from_s3(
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
            _download_from_s3("https://bucket/key", cache_dir=tmp_path)

    def test_invalid_s3_path_no_key(self, tmp_path):
        with pytest.raises(ValueError, match="must include a key"):
            _download_from_s3("s3://bucket", cache_dir=tmp_path)

    def test_path_traversal_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="escapes cache directory"):
            _download_from_s3("s3://bucket/../../etc/passwd", cache_dir=tmp_path)


class TestLoadPretrainedWeights:
    """Tests for the native pretrained-weight loader helper."""

    def test_unsupported_architecture_raises(self):
        with pytest.raises(ValueError, match="Pretrained-weight loading not supported"):
            _load_pretrained_weights("dilated_cnn", "some/model")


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
    @patch("regrex.models.model_zoo._load_via_lightning_module")
    def test_architecture_without_dedicated_loader_falls_back(self, mock_fallback, architecture):
        """AlphaGenome (no dedicated loader) and unknown archs reconstruct generically."""
        mock_model = MagicMock(spec=nn.Module)
        mock_fallback.return_value = mock_model
        result = _build_from_architecture(architecture, Path("/fake.ckpt"), None)
        mock_fallback.assert_called_once_with(Path("/fake.ckpt"))
        assert result is mock_model


class TestDefaultRegistryIntegrity:
    """Validate that the shipped model_zoo.yaml has valid entries."""

    @pytest.fixture()
    def registry(self):
        return _load_registry()

    def test_all_entries_have_required_fields(self, registry):
        for name, entry in registry.items():
            assert "description" in entry, f"{name} missing description"
            assert "architecture" in entry, f"{name} missing architecture"
            assert "source" in entry, f"{name} missing source"
            assert "path" in entry, f"{name} missing path"

    def test_architectures_are_valid(self, registry):
        for name, entry in registry.items():
            assert entry["architecture"] in ("enformer", "borzoi", "dilated_cnn"), (
                f"{name} has unknown architecture: {entry['architecture']}"
            )

    def test_sources_are_valid(self, registry):
        for name, entry in registry.items():
            assert entry["source"] in ("pretrained", "checkpoint"), f"{name} has unknown source: {entry['source']}"


class TestLoadModelDirectHubRepo:
    """Tests for loading models directly from HuggingFace Hub by repo ID."""

    @patch("regrex.models.model_zoo._load_from_hf_repo")
    def test_repo_id_with_slash_triggers_hub_download(self, mock_hf_repo, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf_repo.return_value = mock_model

        result = load_model("org/my-private-model", registry_path=sample_registry)

        mock_hf_repo.assert_called_once()
        assert result is mock_model

    @patch("regrex.models.model_zoo._load_from_hf_repo")
    def test_passes_hf_token_to_hub_repo_loader(self, mock_hf_repo, sample_registry):
        mock_hf_repo.return_value = MagicMock(spec=nn.Module)

        load_model("org/my-model", registry_path=sample_registry, hf_token="secret")

        assert mock_hf_repo.call_args[1]["hf_token"] == "secret"

    @patch("regrex.models.model_zoo._load_from_hf_repo")
    def test_passes_device_and_cache_dir(self, mock_hf_repo, sample_registry):
        mock_hf_repo.return_value = MagicMock(spec=nn.Module)

        load_model(
            "org/my-model",
            registry_path=sample_registry,
            device="cuda:0",
            cache_dir="/tmp/cache",
        )

        call_kwargs = mock_hf_repo.call_args[1]
        assert call_kwargs["device"] == "cuda:0"
        assert call_kwargs["cache_dir"] == Path("/tmp/cache")

    def test_name_without_slash_not_in_registry_raises(self, sample_registry):
        """Names without / that aren't in registry still raise ValueError."""
        with pytest.raises(ValueError, match="Unknown model"):
            load_model("not-a-repo-id", registry_path=sample_registry)


class TestLoadFromHfRepo:
    """Tests for the _load_from_hf_repo internal helper."""

    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("regrex.models.model_zoo._load_local_checkpoint")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files")
    def test_downloads_and_loads_ckpt(self, mock_list, mock_download, mock_load_ckpt, _mock_token):
        mock_list.return_value = ["model.ckpt", "README.md"]
        mock_download.return_value = "/tmp/cached/model.ckpt"
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = _load_from_hf_repo("org/model", hf_token="token")

        mock_list.assert_called_once_with("org/model", token="token")
        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with(Path("/tmp/cached/model.ckpt"), device=None)
        assert result is mock_model

    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("huggingface_hub.list_repo_files")
    def test_no_ckpt_file_raises(self, mock_list, _mock_token):
        mock_list.return_value = ["README.md", "config.json"]

        with pytest.raises(ValueError, match="No .ckpt file found"):
            _load_from_hf_repo("org/model", hf_token="token")

    @patch("regrex.hub.auth.get_hf_token", return_value="token")
    @patch("huggingface_hub.list_repo_files")
    def test_failed_repo_access_raises(self, mock_list, _mock_token):
        mock_list.side_effect = Exception("404 Not Found")

        with pytest.raises(ValueError, match="Failed to list files"):
            _load_from_hf_repo("org/nonexistent", hf_token="token")


class TestLoadLocalCheckpoint:
    """Tests for the shared local-checkpoint loading primitive."""

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            _load_local_checkpoint(tmp_path / "missing.ckpt")

    @patch("regrex.models.model_zoo._build_from_architecture")
    @patch("regrex.hub.model_card._get_architecture", return_value="dilated_cnn")
    @patch("torch.load")
    def test_auto_detects_and_dispatches(self, mock_torch_load, _mock_arch, mock_build, tmp_path):
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_text("fake")
        mock_torch_load.return_value = {"hyper_parameters": {}}
        mock_model = MagicMock(spec=nn.Module)
        mock_build.return_value = mock_model

        result = _load_local_checkpoint(ckpt, device="cpu")

        mock_build.assert_called_once_with("dilated_cnn", ckpt, "cpu")
        assert result is mock_model

    @patch("regrex.models.model_zoo._load_via_lightning_module")
    @patch("regrex.hub.model_card._get_architecture", return_value=None)
    @patch("torch.load")
    def test_undetectable_architecture_falls_back(self, mock_torch_load, _mock_arch, mock_fallback, tmp_path):
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_text("fake")
        mock_torch_load.return_value = {"hyper_parameters": {"finetuning_config": {"adapter": {}}}}
        mock_model = MagicMock(spec=nn.Module)
        mock_fallback.return_value = mock_model

        result = _load_local_checkpoint(ckpt, device="cpu")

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
