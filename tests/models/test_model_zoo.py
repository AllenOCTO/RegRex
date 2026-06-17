"""Tests for the model zoo registry and load_model dispatcher."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn
import yaml

from enhancerdesigner.models.model_zoo import (
    _download_from_s3,
    _load_from_checkpoint,
    _load_from_hub_repo,
    _load_from_huggingface,
    _load_registry,
    list_models,
    load_model,
)


@pytest.fixture()
def sample_registry(tmp_path):
    """Write a minimal YAML registry and return its path."""
    data = {
        "test-hf-model": {
            "description": "A test HuggingFace model",
            "architecture": "enformer",
            "source": "huggingface",
            "path": "EleutherAI/enformer-official-rough",
        },
        "test-s3-model": {
            "description": "A test S3 model",
            "architecture": "dilated_cnn",
            "source": "s3",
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
        assert set(result.keys()) == {"test-hf-model", "test-s3-model"}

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


class TestLoadModelHuggingFace:
    """Tests for HuggingFace source dispatching."""

    @patch("enhancerdesigner.models.model_zoo._load_from_huggingface")
    def test_dispatches_to_huggingface(self, mock_hf, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf.return_value = mock_model

        result = load_model("test-hf-model", registry_path=sample_registry)

        mock_hf.assert_called_once_with("enformer", "EleutherAI/enformer-official-rough", hf_token=None, filename=None)
        assert result is mock_model

    @patch("enhancerdesigner.models.model_zoo._load_from_huggingface")
    def test_passes_hf_token_to_huggingface_loader(self, mock_hf, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf.return_value = mock_model

        load_model("test-hf-model", registry_path=sample_registry, hf_token="my-secret-token")

        mock_hf.assert_called_once_with(
            "enformer", "EleutherAI/enformer-official-rough", hf_token="my-secret-token", filename=None
        )


class TestLoadModelS3:
    """Tests for S3 source dispatching."""

    @patch("enhancerdesigner.models.model_zoo._load_from_checkpoint")
    @patch("enhancerdesigner.models.model_zoo._download_from_s3")
    def test_dispatches_to_s3(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/tmp/cached.ckpt")
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = load_model("test-s3-model", device="cpu", registry_path=sample_registry)

        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with(
            "dilated_cnn",
            Path("/tmp/cached.ckpt"),
            "cpu",
        )
        assert result is mock_model

    @patch("enhancerdesigner.models.model_zoo._load_from_checkpoint")
    @patch("enhancerdesigner.models.model_zoo._download_from_s3")
    def test_custom_cache_dir(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/custom/cached.ckpt")
        mock_load_ckpt.return_value = MagicMock(spec=nn.Module)

        load_model("test-s3-model", cache_dir="/custom/cache", registry_path=sample_registry)

        call_args = mock_download.call_args
        assert call_args[1].get("cache_dir") == Path("/custom/cache")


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
        mock_boto3_client.assert_called_once_with("s3")
        mock_client.download_file.assert_called_once_with(
            "bucket",
            "enformer/bg/checkpoint.ckpt",
            str(expected),
        )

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


class TestLoadFromHuggingFace:
    """Tests for the HuggingFace loader helper."""

    def test_unsupported_architecture_raises(self):
        with pytest.raises(ValueError, match="HuggingFace loading not supported"):
            _load_from_huggingface("unknown_arch", "some/model")


class TestLoadFromCheckpoint:
    """Tests for the checkpoint loader helper."""

    def test_unsupported_architecture_raises(self):
        with pytest.raises(ValueError, match="Checkpoint loading not supported"):
            _load_from_checkpoint("unknown_arch", Path("/fake.ckpt"), None)

    @patch("enhancerdesigner.models.enformer.load_enformer_from_lightning_checkpoint")
    def test_enformer_dispatches_correctly(self, mock_loader):
        mock_loader.return_value = MagicMock(spec=nn.Module)
        _load_from_checkpoint("enformer", Path("/fake.ckpt"), "cpu")
        mock_loader.assert_called_once_with(Path("/fake.ckpt"), map_location="cpu")

    @patch("enhancerdesigner.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint")
    def test_dilated_cnn_dispatches_correctly(self, mock_loader):
        mock_loader.return_value = MagicMock(spec=nn.Module)
        _load_from_checkpoint("dilated_cnn", Path("/fake.ckpt"), "cuda:0")
        mock_loader.assert_called_once_with(Path("/fake.ckpt"), map_location="cuda:0")


class TestDefaultRegistryIntegrity:
    """Validate that the shipped conf/model_zoo.yaml has valid entries."""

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
            assert entry["architecture"] in ("enformer", "borzoi", "dilated_cnn", "decima"), (
                f"{name} has unknown architecture: {entry['architecture']}"
            )

    def test_sources_are_valid(self, registry):
        for name, entry in registry.items():
            assert entry["source"] in ("huggingface", "s3"), f"{name} has unknown source: {entry['source']}"

    def test_s3_entries_have_s3_path(self, registry):
        for name, entry in registry.items():
            if entry["source"] == "s3":
                assert entry["path"].startswith("s3://"), f"{name} S3 path doesn't start with s3://"


class TestLoadModelDirectHubRepo:
    """Tests for loading models directly from HuggingFace Hub by repo ID."""

    @patch("enhancerdesigner.models.model_zoo._load_from_hub_repo")
    def test_repo_id_with_slash_triggers_hub_download(self, mock_hub, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hub.return_value = mock_model

        result = load_model("org/my-private-model", registry_path=sample_registry)

        mock_hub.assert_called_once()
        assert result is mock_model

    @patch("enhancerdesigner.models.model_zoo._load_from_hub_repo")
    def test_passes_hf_token_to_hub_repo_loader(self, mock_hub, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hub.return_value = mock_model

        load_model("org/my-model", registry_path=sample_registry, hf_token="secret")

        call_kwargs = mock_hub.call_args[1]
        assert call_kwargs["hf_token"] == "secret"

    @patch("enhancerdesigner.models.model_zoo._load_from_hub_repo")
    def test_passes_device_and_cache_dir(self, mock_hub, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hub.return_value = mock_model

        load_model(
            "org/my-model",
            registry_path=sample_registry,
            device="cuda:0",
            cache_dir="/tmp/cache",
        )

        call_kwargs = mock_hub.call_args[1]
        assert call_kwargs["device"] == "cuda:0"
        assert call_kwargs["cache_dir"] == Path("/tmp/cache")

    def test_name_without_slash_not_in_registry_raises(self, sample_registry):
        """Names without / that aren't in registry still raise ValueError."""
        with pytest.raises(ValueError, match="Unknown model"):
            load_model("not-a-repo-id", registry_path=sample_registry)


class TestLoadFromHubRepo:
    """Tests for _load_from_hub_repo internal helper."""

    @patch("enhancerdesigner.models.model_zoo._load_from_checkpoint")
    @patch("torch.load")
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files")
    def test_downloads_and_loads_ckpt(self, mock_list, mock_download, mock_torch_load, mock_load_ckpt):
        mock_list.return_value = ["model.ckpt", "README.md"]
        mock_download.return_value = "/tmp/cached/model.ckpt"
        mock_torch_load.return_value = {
            "hyper_parameters": {"model_config": {"_target_": "enhancerdesigner.models.dilated_cnn.create_dilated_cnn"}}
        }
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = _load_from_hub_repo("org/model", hf_token="token")

        mock_list.assert_called_once_with("org/model", token="token")
        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with("dilated_cnn", Path("/tmp/cached/model.ckpt"), None)
        assert result is mock_model

    @patch("huggingface_hub.list_repo_files")
    def test_no_ckpt_file_raises(self, mock_list):
        mock_list.return_value = ["README.md", "config.json"]

        with pytest.raises(ValueError, match="No .ckpt file found"):
            _load_from_hub_repo("org/model", hf_token="token")

    @patch("huggingface_hub.list_repo_files")
    def test_failed_repo_access_raises(self, mock_list):
        mock_list.side_effect = Exception("404 Not Found")

        with pytest.raises(ValueError, match="Failed to list files"):
            _load_from_hub_repo("org/nonexistent", hf_token="token")
