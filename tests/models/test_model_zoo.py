"""Tests for the model zoo registry and the unified load_model dispatcher."""

import inspect
import sys
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import hydra.utils
import pytest
import torch.nn as nn
import yaml
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from omegaconf import OmegaConf

from regrex.models.borzoi import BorzoiWrapper
from regrex.models.enformer import EnformerWrapper
from regrex.models.model_zoo import (
    DEFAULT_CACHE_DIR,
    _build_from_architecture,
    _download_from_s3,
    _load_bundled_registry,
    _load_from_hf_repo,
    _load_local_checkpoint,
    _load_pretrained_weights,
    _load_registry,
    _load_via_lightning_module,
    list_models,
    load_model,
)


@pytest.fixture(autouse=True)
def hub_probe(monkeypatch):
    """Offline Hugging Face probe: a valid repo ID resolves unless a test sets ``side_effect``."""
    probe = MagicMock(name="model_info")
    monkeypatch.setattr("huggingface_hub.model_info", probe)
    return probe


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

    def test_unknown_bare_name_raises_hub_error(self, sample_registry, hub_probe):
        """A bare unknown name is a valid repo ID: the Hub's answer propagates unchanged."""
        error = RepositoryNotFoundError("404 Repository Not Found")
        hub_probe.side_effect = error
        with (
            patch("regrex.models.model_zoo._load_from_hf_repo") as hf_repo,
            pytest.raises(RepositoryNotFoundError) as raised,
        ):
            load_model("no-such-model", registry_path=sample_registry)
        assert raised.value is error
        hf_repo.assert_not_called()

    def test_unmatched_local_spelling_names_every_source(self, sample_registry, hub_probe):
        with pytest.raises(FileNotFoundError, match="No checkpoint source matches './no-such.ckpt'"):
            load_model("./no-such.ckpt", registry_path=sample_registry)
        hub_probe.assert_not_called()

    def test_missing_local_ckpt_raises(self, sample_registry, tmp_path, hub_probe):
        missing = tmp_path / "does-not-exist.ckpt"
        with pytest.raises(FileNotFoundError, match=f"no file at {missing}"):
            load_model(str(missing), registry_path=sample_registry)
        hub_probe.assert_not_called()

    def test_invalid_mode_raises(self, sample_registry):
        with pytest.raises(ValueError, match="Invalid mode"):
            load_model("test-pretrained-model", mode="inference", registry_path=sample_registry)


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


CONF = Path(__file__).resolve().parents[2] / "conf"
# zoo name -> (checkpoint descriptor, wrapper class, HuggingFace repo) for native weights
PRETRAINED_NAMES = {
    "enformer-pretrained": ("enformer_official", EnformerWrapper, "EleutherAI/enformer-official-rough"),
    "borzoi-pretrained": ("borzoi_replicate_0", BorzoiWrapper, "johahi/borzoi-replicate-0"),
    "borzoi-pretrained-1": ("borzoi_replicate_1", BorzoiWrapper, "johahi/borzoi-replicate-1"),
    "borzoi-pretrained-2": ("borzoi_replicate_2", BorzoiWrapper, "johahi/borzoi-replicate-2"),
    "borzoi-pretrained-3": ("borzoi_replicate_3", BorzoiWrapper, "johahi/borzoi-replicate-3"),
}
# zoo name -> (checkpoint descriptor, HuggingFace repo holding a Lightning .ckpt)
CHECKPOINT_NAMES = {
    "BG-human-enformer": ("bg_human_enformer", "AllenInstitute/BG-human-enformer"),
    "BG-human-dilatedCNN": ("bg_human_dilated_cnn", "AllenInstitute/BG-human-dilatedCNN"),
    "BG-macaque-dilatedCNN": ("bg_macaque_dilated_cnn", "AllenInstitute/BG-macaque-dilatedCNN"),
    "DeepBICCN": ("deep_biccn", "AllenInstitute/DeepBICCN"),
    "DeepBICCN2": ("deep_biccn2", "AllenInstitute/DeepBICCN2"),
}


def _effective_arguments(func, recorded) -> dict:
    """Bind a recorded call to *func*'s signature, with defaults applied."""
    bound = inspect.signature(func).bind(*recorded.args, **recorded.kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


class TestBundledRegistry:
    """The bundled zoo names resolve to conf/checkpoint/ descriptors."""

    def test_names_and_descriptions(self):
        models = list_models()
        assert list(models) == [
            "enformer-pretrained",
            "borzoi-pretrained",
            "BG-human-enformer",
            "BG-human-dilatedCNN",
            "BG-macaque-dilatedCNN",
            "DeepBICCN",
            "DeepBICCN2",
            "borzoi-pretrained-1",
            "borzoi-pretrained-2",
            "borzoi-pretrained-3",
        ]
        assert all(isinstance(description, str) and description for description in models.values())

    def test_names_select_unchanged_descriptors(self):
        registry = _load_bundled_registry()
        expected = {name: spec[0] for name, spec in {**PRETRAINED_NAMES, **CHECKPOINT_NAMES}.items()}
        assert {name: alias.checkpoint for name, alias in registry.items()} == expected
        for alias in registry.values():
            descriptor_file = CONF / "checkpoint" / f"{alias.checkpoint}.yaml"
            assert OmegaConf.to_container(alias.descriptor) == OmegaConf.to_container(OmegaConf.load(descriptor_file))
            assert not {"checkpoint", "description", "private"} & set(alias.descriptor)

    @pytest.mark.parametrize("name", list(PRETRAINED_NAMES))
    def test_pretrained_names_call_wrapper_with_resolved_token(self, name, monkeypatch):
        _, wrapper, repo = PRETRAINED_NAMES[name]
        monkeypatch.setenv("HF_TOKEN", "env-token")
        model = nn.Linear(1, 1).eval()
        with (
            patch.object(wrapper, "from_pretrained", return_value=model) as from_pretrained,
            patch("regrex.models.model_zoo._load_from_hf_repo") as hf_repo,
        ):
            result = load_model(name, mode="train", device="cpu")

        # Same effective call as loading the repo's native weights with the resolved token.
        original = inspect.getattr_static(wrapper, "from_pretrained").__func__.__get__(None, wrapper)
        assert _effective_arguments(original, from_pretrained.call_args) == _effective_arguments(
            original, call(repo, token="env-token")
        )
        hf_repo.assert_not_called()
        assert result is model and model.training

    def test_explicit_token_wins_for_pretrained_names(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "env-token")
        with patch.object(EnformerWrapper, "from_pretrained", return_value=nn.Linear(1, 1)) as from_pretrained:
            load_model("enformer-pretrained", hf_token="explicit-token")
        assert from_pretrained.call_args.kwargs["token"] == "explicit-token"

    @pytest.mark.parametrize("name", list(CHECKPOINT_NAMES))
    def test_checkpoint_names_load_hf_repo_ckpt(self, name, tmp_path):
        _, repo = CHECKPOINT_NAMES[name]
        model = nn.Linear(1, 1).eval()
        with (
            patch("regrex.models.model_zoo._load_from_hf_repo", return_value=model) as hf_repo,
            patch("regrex.models.model_zoo._download_from_s3") as s3,
            patch("regrex.models.model_zoo._load_pretrained_weights") as pretrained,
        ):
            result = load_model(name, mode="train", device="cpu", cache_dir=tmp_path, hf_token="tok")

        hf_repo.assert_called_once_with(repo, hf_token="tok", cache_dir=tmp_path, device="cpu")
        s3.assert_not_called()
        pretrained.assert_not_called()
        assert result is model and model.training

    @pytest.mark.parametrize("name", list(CHECKPOINT_NAMES))
    def test_checkpoint_names_ignore_same_named_local_file(self, name, tmp_path, monkeypatch):
        """A cwd file named like the registered repo ID must not replace the registered source."""
        _, repo = CHECKPOINT_NAMES[name]
        monkeypatch.chdir(tmp_path)
        (tmp_path / repo).parent.mkdir(parents=True)
        (tmp_path / repo).write_text("not the registered checkpoint")
        with (
            patch("regrex.models.model_zoo._load_from_hf_repo", return_value=nn.Linear(1, 1)) as hf_repo,
            patch("regrex.models.model_zoo._load_local_checkpoint") as local,
        ):
            load_model(name)
        hf_repo.assert_called_once_with(repo, hf_token=None, cache_dir=DEFAULT_CACHE_DIR, device=None)
        local.assert_not_called()

    def test_checkpoint_names_default_cache_and_eval_mode(self):
        model = nn.Linear(1, 1).train()
        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=model) as hf_repo:
            load_model("DeepBICCN")
        hf_repo.assert_called_once_with(
            "AllenInstitute/DeepBICCN", hf_token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
        )
        assert not model.training

    def test_pretrained_load_failure_propagates_without_other_source(self):
        with (
            patch.object(EnformerWrapper, "from_pretrained", side_effect=OSError("gated repo")),
            patch("regrex.models.model_zoo._load_from_hf_repo") as hf_repo,
            patch("regrex.models.model_zoo._download_from_s3") as s3,
        ):
            with pytest.raises(OSError, match="gated repo"):
                load_model("enformer-pretrained")
        hf_repo.assert_not_called()
        s3.assert_not_called()

    def test_checkpoint_download_failure_propagates_without_other_source(self):
        with (
            patch("regrex.models.model_zoo._load_from_hf_repo", side_effect=ValueError("Failed to list files")),
            patch("regrex.models.model_zoo._load_pretrained_weights") as pretrained,
            patch("regrex.models.model_zoo._download_from_s3") as s3,
        ):
            with pytest.raises(ValueError, match="Failed to list files"):
                load_model("BG-human-dilatedCNN")
        pretrained.assert_not_called()
        s3.assert_not_called()

    def test_saved_finetuning_zoo_name_still_reconstructs(self):
        """Checkpoints saved with ``pretrained_model: {load_model, name: <zoo name>}`` still load."""
        saved = {"_target_": "regrex.models.model_zoo.load_model", "name": "BG-human-dilatedCNN", "mode": "train"}
        model = nn.Linear(1, 1).eval()
        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=model) as hf_repo:
            result = hydra.utils.instantiate(saved, _convert_="all")
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", hf_token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
        )
        assert result is model and model.training

    def test_descriptors_instantiate_directly_with_hydra(self):
        """Descriptors stay ordinary Hydra loader specs, as the finetune configs use them."""
        with patch.object(EnformerWrapper, "from_pretrained", return_value=nn.Linear(1, 1)) as from_pretrained:
            hydra.utils.instantiate(OmegaConf.load(CONF / "checkpoint" / "enformer_official.yaml"), _convert_="all")
        from_pretrained.assert_called_once_with("EleutherAI/enformer-official-rough", use_tf_gamma=True)

        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=nn.Linear(1, 1)) as hf_repo:
            hydra.utils.instantiate(OmegaConf.load(CONF / "checkpoint" / "bg_human_dilated_cnn.yaml"))
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", hf_token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
        )

    def test_custom_registry_replaces_bundled_names(self, sample_registry, hub_probe):
        hub_probe.side_effect = RepositoryNotFoundError("404 Repository Not Found")
        with (
            patch.object(EnformerWrapper, "from_pretrained") as from_pretrained,
            pytest.raises(RepositoryNotFoundError),
        ):
            load_model("enformer-pretrained", registry_path=sample_registry)
        from_pretrained.assert_not_called()

    def test_custom_registry_entry_wins_over_same_named_bundled_name(self, tmp_path, hub_probe):
        custom = {
            "BG-human-dilatedCNN": {
                "description": "Caller's own entry",
                "architecture": "dilated_cnn",
                "source": "checkpoint",
                "path": "lab/own-dilated-cnn",
            }
        }
        registry_path = tmp_path / "registry.yaml"
        registry_path.write_text(yaml.dump(custom))
        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=nn.Linear(1, 1)) as hf_repo:
            load_model("BG-human-dilatedCNN", registry_path=registry_path, hf_token="tok")
        hf_repo.assert_called_once_with("lab/own-dilated-cnn", hf_token="tok", cache_dir=DEFAULT_CACHE_DIR, device=None)
        hub_probe.assert_not_called()

    def test_config_name_loads_like_its_zoo_name(self, tmp_path, hub_probe):
        """A checkpoint/ config option gets the same call-time settings as the zoo name aliasing it."""
        model = nn.Linear(1, 1).eval()
        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=model) as hf_repo:
            result = load_model("bg_human_dilated_cnn", mode="train", device="cpu", cache_dir=tmp_path, hf_token="tok")
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", hf_token="tok", cache_dir=tmp_path, device="cpu"
        )
        hub_probe.assert_not_called()
        assert result is model and model.training

        with patch.object(EnformerWrapper, "from_pretrained", return_value=nn.Linear(1, 1)) as from_pretrained:
            load_model("enformer_official", hf_token="explicit-token")
        assert from_pretrained.call_args.kwargs["token"] == "explicit-token"

    def test_registry_path_directory_is_not_reinterpreted(self, tmp_path):
        with pytest.raises(IsADirectoryError):
            list_models(registry_path=tmp_path)
        with pytest.raises(IsADirectoryError):
            load_model("enformer-pretrained", registry_path=tmp_path)


@pytest.fixture()
def config_root(tmp_path, monkeypatch):
    """A synthetic packaged config root holding checkpoint descriptors and zoo names."""
    group = tmp_path / "checkpoint"
    (group / "zoo").mkdir(parents=True)
    monkeypatch.setattr("regrex._config._config_root", lambda: tmp_path)

    def write(aliases: dict, **descriptors: dict) -> None:
        (group / "zoo" / "aliases.yaml").write_text(yaml.dump(aliases))
        for checkpoint, descriptor in descriptors.items():
            (group / f"{checkpoint}.yaml").write_text(yaml.dump(descriptor))

    return write


class TestBundledRegistryValidation:
    """Malformed zoo names or descriptors fail with the offending entry named."""

    def test_s3_descriptor_receives_call_time_arguments_unchanged(self, config_root, tmp_path):
        config_root(
            {"s3-model": {"checkpoint": "s3_model", "description": "S3 checkpoint"}},
            s3_model={"_target_": "regrex.models.model_zoo._load_checkpoint_source", "path": "s3://bucket/model.ckpt"},
        )
        s3_config = object()  # e.g. a botocore Config, which OmegaConf cannot hold
        with (
            patch("regrex.models.model_zoo._download_from_s3", return_value=tmp_path / "m.ckpt") as s3,
            patch("regrex.models.model_zoo._load_local_checkpoint", return_value=nn.Linear(1, 1)) as local,
        ):
            load_model("s3-model", device="cpu", cache_dir=tmp_path, s3_kwargs={"config": s3_config})
        s3.assert_called_once()
        assert s3.call_args.kwargs["cache_dir"] == tmp_path
        assert s3.call_args.kwargs["s3_kwargs"]["config"] is s3_config
        local.assert_called_once_with(tmp_path / "m.ckpt", device="cpu")

    @pytest.mark.parametrize(
        ("aliases", "descriptors", "error", "match"),
        [
            ({"m": {"checkpoint": "absent", "description": "d"}}, {}, FileNotFoundError, "missing descriptor"),
            ({"m": {"checkpoint": "c"}}, {"c": {"_target_": "x"}}, ValueError, "missing fields"),
            (
                {"m": {"checkpoint": "c", "description": "d", "path": "org/x"}},
                {"c": {"_target_": "x"}},
                ValueError,
                "unknown fields",
            ),
            ({"m": {"checkpoint": "c", "description": "d"}}, {"c": {"name": "org/x"}}, ValueError, "_target_"),
            (
                {"m": {"checkpoint": "c", "description": "d"}},
                {"c": {"_target_": "builtins.dict"}},
                ValueError,
                "zoo names support",
            ),
            (
                {"m": {"checkpoint": "c", "description": "d"}},
                {
                    "c": {
                        "_target_": "regrex.models.model_zoo._load_checkpoint_source",
                        "path": "org/x",
                        "hf_token": "secret",
                    }
                },
                ValueError,
                "call-time arguments",
            ),
            (
                {"m": {"checkpoint": "c", "description": "d"}},
                {
                    "c": {
                        "_target_": "regrex.models.checkpoint_utils.load_model_from_pretrained",
                        "source": "alphagenome",
                    }
                },
                ValueError,
                "only source 'huggingface'",
            ),
            (
                {"m": {"checkpoint": "c", "description": "d"}},
                {"c": {"_target_": "regrex.models.model_zoo.load_model", "name": "org/x"}},
                ValueError,
                "zoo names support",
            ),
        ],
    )
    def test_invalid_entries_raise(self, config_root, aliases, descriptors, error, match):
        config_root(aliases, **descriptors)
        with pytest.raises(error, match=match):
            list_models()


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

    def test_bare_name_is_probed_with_caller_token(self, sample_registry, hub_probe):
        with patch("regrex.models.model_zoo._load_from_hf_repo", return_value=nn.Linear(1, 1)) as hf_repo:
            load_model("bare-repo", registry_path=sample_registry, hf_token="secret")
        assert hub_probe.call_args.args == ("bare-repo",)
        assert hub_probe.call_args.kwargs["token"] == "secret"
        assert hf_repo.call_args.args == ("bare-repo",)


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

    @pytest.mark.parametrize(
        "error", [RepositoryNotFoundError("404 Repository Not Found"), GatedRepoError("403 gated repo")]
    )
    @patch("huggingface_hub.hf_hub_download")
    @patch("huggingface_hub.list_repo_files")
    def test_failed_repo_listing_keeps_hub_error(self, mock_list, mock_download, error):
        mock_list.side_effect = error

        with pytest.raises(type(error)) as raised:
            _load_from_hf_repo("org/nonexistent", hf_token="token")
        assert raised.value is error
        mock_download.assert_not_called()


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
