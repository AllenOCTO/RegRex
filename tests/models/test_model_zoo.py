"""Tests for the model zoo registry and the unified load_model dispatcher."""

import inspect
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import hydra.utils
import pytest
import torch.nn as nn
import yaml
from huggingface_hub.errors import RepositoryNotFoundError
from omegaconf import OmegaConf

from regrex.models.borzoi import BorzoiWrapper
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR
from regrex.models.enformer import EnformerWrapper
from regrex.models.model_zoo import (
    _load_bundled_registry,
    _load_registry,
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

    def test_private_entry_says_it_needs_a_token(self, tmp_path):
        entry = {"architecture": "enformer", "source": "checkpoint", "path": "org/repo"}
        registry = tmp_path / "registry.yaml"
        registry.write_text(
            yaml.dump(
                {
                    "open": {**entry, "description": "Open."},
                    "closed": {**entry, "description": "Closed.", "private": True},
                }
            )
        )
        listed = list_models(registry_path=registry)
        assert listed["open"] == "Open."
        assert listed["closed"].startswith("Closed. Private:") and "HF_TOKEN" in listed["closed"]

    def test_private_must_be_boolean(self, tmp_path):
        registry = tmp_path / "registry.yaml"
        registry.write_text(
            yaml.dump(
                {
                    "m": {
                        "description": "d",
                        "architecture": "enformer",
                        "source": "checkpoint",
                        "path": "o/r",
                        "private": "yes",
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="private='yes'; use true or false"):
            list_models(registry_path=registry)


class TestLoadModelValidation:
    """Tests for load_model input validation."""

    def test_unknown_bare_name_raises_hub_error(self, sample_registry, hub_probe):
        """A bare unknown name is a valid repo ID: the Hub's answer propagates unchanged."""
        error = RepositoryNotFoundError("404 Repository Not Found")
        hub_probe.side_effect = error
        with (
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint") as hf_repo,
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

    @patch("regrex.models.checkpoint_utils.load_pretrained_weights")
    def test_eval_mode_is_default(self, mock_pretrained, sample_registry):
        model = nn.Linear(1, 1).train()
        mock_pretrained.return_value = model
        load_model("test-pretrained-model", registry_path=sample_registry)
        assert not model.training

    @patch("regrex.models.checkpoint_utils.load_pretrained_weights")
    def test_train_mode_requested(self, mock_pretrained, sample_registry):
        model = nn.Linear(1, 1).eval()
        mock_pretrained.return_value = model
        load_model("test-pretrained-model", mode="train", registry_path=sample_registry)
        assert model.training


class TestLoadModelPretrained:
    """Tests for the 'pretrained' source (native foundation weights)."""

    @patch("regrex.models.checkpoint_utils.load_pretrained_weights")
    def test_dispatches_to_pretrained(self, mock_pretrained, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_pretrained.return_value = mock_model

        result = load_model("test-pretrained-model", registry_path=sample_registry)

        mock_pretrained.assert_called_once_with("enformer", "EleutherAI/enformer-official-rough", token=None)
        assert result is mock_model

    @patch("regrex.models.checkpoint_utils.load_pretrained_weights")
    def test_passes_hf_token(self, mock_pretrained, sample_registry):
        mock_pretrained.return_value = MagicMock(spec=nn.Module)

        load_model("test-pretrained-model", registry_path=sample_registry, hf_token="my-secret-token")

        mock_pretrained.assert_called_once_with(
            "enformer", "EleutherAI/enformer-official-rough", token="my-secret-token"
        )


class TestLoadModelHuggingFaceCheckpoint:
    """Tests for the 'huggingface' source (Lightning .ckpt in an HF repo)."""

    @patch("regrex.models.checkpoint_utils.load_hf_checkpoint")
    def test_dispatches_to_hf_repo(self, mock_hf_repo, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf_repo.return_value = mock_model

        result = load_model("test-hf-model", registry_path=sample_registry)

        mock_hf_repo.assert_called_once()
        assert mock_hf_repo.call_args[0][0] == "org/bg-enformer"
        assert mock_hf_repo.call_args[1]["token"] is None
        assert result is mock_model

    @patch("regrex.models.checkpoint_utils.load_pretrained_weights")
    @patch("regrex.models.checkpoint_utils.load_hf_checkpoint")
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

    @patch("regrex.models.checkpoint_utils.load_lightning_checkpoint")
    @patch("regrex.models.checkpoint_utils.download_from_s3")
    def test_dispatches_to_s3(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/tmp/cached.ckpt")
        mock_model = MagicMock(spec=nn.Module)
        mock_load_ckpt.return_value = mock_model

        result = load_model("test-s3-model", device="cpu", registry_path=sample_registry)

        mock_download.assert_called_once()
        mock_load_ckpt.assert_called_once_with(Path("/tmp/cached.ckpt"), device="cpu")
        assert result is mock_model

    @patch("regrex.models.checkpoint_utils.load_lightning_checkpoint")
    @patch("regrex.models.checkpoint_utils.download_from_s3")
    def test_custom_cache_dir(self, mock_download, mock_load_ckpt, sample_registry):
        mock_download.return_value = Path("/custom/cached.ckpt")
        mock_load_ckpt.return_value = MagicMock(spec=nn.Module)

        load_model("test-s3-model", cache_dir="/custom/cache", registry_path=sample_registry)

        assert mock_download.call_args[1].get("cache_dir") == Path("/custom/cache")


CONF = Path(__file__).resolve().parents[2] / "conf"
# zoo name -> (checkpoint descriptor, wrapper class, HuggingFace repo) for native weights
PRETRAINED_NAMES = {
    "enformer-pretrained": ("enformer_official", EnformerWrapper, "EleutherAI/enformer-official-rough"),
    "borzoi-pretrained": ("borzoi_replicate_0", BorzoiWrapper, "johahi/borzoi-replicate-0"),
    "borzoi-pretrained-1": ("borzoi_replicate_1", BorzoiWrapper, "johahi/borzoi-replicate-1"),
    "borzoi-pretrained-2": ("borzoi_replicate_2", BorzoiWrapper, "johahi/borzoi-replicate-2"),
    "borzoi-pretrained-3": ("borzoi_replicate_3", BorzoiWrapper, "johahi/borzoi-replicate-3"),
}
# Hub commits the Borzoi descriptors pin (conf/checkpoint/borzoi_replicate_*.yaml).
PINNED_REVISIONS = {
    "borzoi-pretrained": "521db103372769581b8d1d616e6a3b496da490c5",
    "borzoi-pretrained-1": "ad05f7a1c7d5b033149e4bd68620c4b54c557b2d",
    "borzoi-pretrained-2": "871a31b59e976b17a11d1f221b0907b0c593a57a",
    "borzoi-pretrained-3": "da3b900237f3914cf36859ff455cd63f5a7ecc9c",
}
# zoo name -> (checkpoint descriptor, HuggingFace repo holding a Lightning .ckpt)
CHECKPOINT_NAMES = {
    "BG-human-enformer": ("bg_human_enformer", "AllenInstitute/BG-human-enformer"),
    "BG-human-dilatedCNN": ("bg_human_dilated_cnn", "AllenInstitute/BG-human-dilatedCNN"),
    "BG-macaque-dilatedCNN": ("bg_macaque_dilated_cnn", "AllenInstitute/BG-macaque-dilatedCNN"),
    "DeepBICCN": ("deep_biccn", "AllenInstitute/DeepBICCN"),
    "DeepBICCN2": ("deep_biccn2", "AllenInstitute/DeepBICCN2"),
}
# zoo name -> (checkpoint descriptor, HuggingFace repo and file the AlphaGenome wrapper downloads itself)
ALPHAGENOME_NAMES = {
    "alphagenome-pretrained": ("alphagenome_all_folds", "gtca/alphagenome_pytorch", "model_all_folds.safetensors"),
}
DOCS = CONF.parent / "docs"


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
            "alphagenome-pretrained",
        ]
        assert all(isinstance(description, str) and description for description in models.values())

    def test_private_names_say_they_need_a_token(self):
        """Only weights that anonymous Hub access cannot reach are listed as private."""
        private = {name for name, description in list_models().items() if "Private:" in description}
        assert private == {"BG-human-enformer", "DeepBICCN", "DeepBICCN2"}

    def test_docs_table_lists_every_name(self):
        """The pretrained-models table in the API contracts names exactly the zoo names."""
        text = (DOCS / "api" / "python-contracts.md").read_text(encoding="utf-8")
        start = text.index("<!-- pretrained-models-table")
        table = text[start : text.index("<!-- end pretrained-models-table", start)]
        documented = {
            cell.strip("` ")
            for line in table.splitlines()
            if line.startswith("| `")
            for cell in line.split("|")[1].split(",")
        }
        assert documented == set(list_models())

    def test_names_select_unchanged_descriptors(self):
        registry = _load_bundled_registry()
        expected = {
            name: spec[0] for name, spec in {**PRETRAINED_NAMES, **CHECKPOINT_NAMES, **ALPHAGENOME_NAMES}.items()
        }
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
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint") as hf_repo,
        ):
            result = load_model(name, mode="train", device="cpu")

        # Same effective call as loading the repo's native weights with the resolved token,
        # at the pinned Hub commit when the descriptor pins one.
        original = inspect.getattr_static(wrapper, "from_pretrained").__func__.__get__(None, wrapper)
        pinned = {"revision": PINNED_REVISIONS[name]} if name in PINNED_REVISIONS else {}
        assert _effective_arguments(original, from_pretrained.call_args) == _effective_arguments(
            original, call(repo, token="env-token", **pinned)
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
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=model) as hf_repo,
            patch("regrex.models.checkpoint_utils.download_from_s3") as s3,
            patch("regrex.models.checkpoint_utils.load_pretrained_weights") as pretrained,
        ):
            result = load_model(name, mode="train", device="cpu", cache_dir=tmp_path, hf_token="tok")

        hf_repo.assert_called_once_with(repo, token="tok", cache_dir=tmp_path, device="cpu")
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
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=nn.Linear(1, 1)) as hf_repo,
            patch("regrex.models.checkpoint_utils.load_lightning_checkpoint") as local,
        ):
            load_model(name)
        hf_repo.assert_called_once_with(repo, token=None, cache_dir=DEFAULT_CACHE_DIR, device=None)
        local.assert_not_called()

    def test_checkpoint_names_default_cache_and_eval_mode(self):
        model = nn.Linear(1, 1).train()
        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=model) as hf_repo:
            load_model("DeepBICCN")
        hf_repo.assert_called_once_with(
            "AllenInstitute/DeepBICCN", token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
        )
        assert not model.training

    def test_pretrained_load_failure_propagates_without_other_source(self):
        with (
            patch.object(EnformerWrapper, "from_pretrained", side_effect=OSError("gated repo")),
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint") as hf_repo,
            patch("regrex.models.checkpoint_utils.download_from_s3") as s3,
        ):
            with pytest.raises(OSError, match="gated repo"):
                load_model("enformer-pretrained")
        hf_repo.assert_not_called()
        s3.assert_not_called()

    def test_checkpoint_download_failure_propagates_without_other_source(self):
        with (
            patch("regrex.models.checkpoint_utils.load_hf_checkpoint", side_effect=ValueError("Failed to list files")),
            patch("regrex.models.checkpoint_utils.load_pretrained_weights") as pretrained,
            patch("regrex.models.checkpoint_utils.download_from_s3") as s3,
        ):
            with pytest.raises(ValueError, match="Failed to list files"):
                load_model("BG-human-dilatedCNN")
        pretrained.assert_not_called()
        s3.assert_not_called()

    def test_saved_finetuning_zoo_name_still_reconstructs(self):
        """Checkpoints saved with ``pretrained_model: {load_model, name: <zoo name>}`` still load."""
        saved = {"_target_": "regrex.models.model_zoo.load_model", "name": "BG-human-dilatedCNN", "mode": "train"}
        model = nn.Linear(1, 1).eval()
        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=model) as hf_repo:
            result = hydra.utils.instantiate(saved, _convert_="all")
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
        )
        assert result is model and model.training

    def test_descriptors_instantiate_directly_with_hydra(self):
        """Descriptors stay ordinary Hydra loader specs, as the finetune configs use them."""
        with patch.object(EnformerWrapper, "from_pretrained", return_value=nn.Linear(1, 1)) as from_pretrained:
            hydra.utils.instantiate(OmegaConf.load(CONF / "checkpoint" / "enformer_official.yaml"), _convert_="all")
        from_pretrained.assert_called_once_with("EleutherAI/enformer-official-rough", token=None, use_tf_gamma=True)

        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=nn.Linear(1, 1)) as hf_repo:
            hydra.utils.instantiate(OmegaConf.load(CONF / "checkpoint" / "bg_human_dilated_cnn.yaml"))
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", token=None, cache_dir=DEFAULT_CACHE_DIR, device=None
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
        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=nn.Linear(1, 1)) as hf_repo:
            load_model("BG-human-dilatedCNN", registry_path=registry_path, hf_token="tok")
        hf_repo.assert_called_once_with("lab/own-dilated-cnn", token="tok", cache_dir=DEFAULT_CACHE_DIR, device=None)
        hub_probe.assert_not_called()

    def test_config_name_loads_like_its_zoo_name(self, tmp_path, hub_probe):
        """A checkpoint/ config option gets the same call-time settings as the zoo name aliasing it."""
        model = nn.Linear(1, 1).eval()
        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=model) as hf_repo:
            result = load_model("bg_human_dilated_cnn", mode="train", device="cpu", cache_dir=tmp_path, hf_token="tok")
        hf_repo.assert_called_once_with(
            "AllenInstitute/BG-human-dilatedCNN", token="tok", cache_dir=tmp_path, device="cpu"
        )
        hub_probe.assert_not_called()
        assert result is model and model.training

        with patch.object(EnformerWrapper, "from_pretrained", return_value=nn.Linear(1, 1)) as from_pretrained:
            load_model("enformer_official", hf_token="explicit-token")
        assert from_pretrained.call_args.kwargs["token"] == "explicit-token"

    def test_alphagenome_config_forwards_token_and_cache_dir(self, tmp_path, hub_probe):
        """The AlphaGenome descriptor downloads with the caller's token and cache directory."""
        pretrained = MagicMock()
        pretrained.heads = {"atac": MagicMock()}
        weights = tmp_path / "model_all_folds.safetensors"
        with (
            patch("regrex.models.alphagenome.AlphaGenome") as alphagenome_cls,
            patch("huggingface_hub.hf_hub_download", return_value=str(weights)) as download,
        ):
            alphagenome_cls.from_pretrained.return_value = pretrained
            model = load_model("alphagenome_all_folds", cache_dir=tmp_path, hf_token="tok")
        download.assert_called_once_with(
            repo_id="gtca/alphagenome_pytorch",
            filename="model_all_folds.safetensors",
            local_dir=str(tmp_path),
            token="tok",
        )
        alphagenome_cls.from_pretrained.assert_called_once_with(str(weights))
        hub_probe.assert_not_called()
        assert model.model is pretrained and not model.training

    @pytest.mark.parametrize("name", list(ALPHAGENOME_NAMES))
    def test_alphagenome_zoo_name_downloads_like_its_descriptor(self, name, tmp_path, hub_probe):
        """The AlphaGenome zoo name forwards the caller's token and cache directory, like the config name."""
        _, repo, filename = ALPHAGENOME_NAMES[name]
        pretrained = MagicMock()
        pretrained.heads = {"atac": MagicMock()}
        weights = tmp_path / filename
        with (
            patch("regrex.models.alphagenome.AlphaGenome") as alphagenome_cls,
            patch("huggingface_hub.hf_hub_download", return_value=str(weights)) as download,
        ):
            alphagenome_cls.from_pretrained.return_value = pretrained
            model = load_model(name, cache_dir=tmp_path, hf_token="tok")
        download.assert_called_once_with(repo_id=repo, filename=filename, local_dir=str(tmp_path), token="tok")
        hub_probe.assert_not_called()
        assert model.model is pretrained and not model.training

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
            s3_model={
                "_target_": "regrex.models.checkpoint_utils._load_checkpoint_source",
                "path": "s3://bucket/model.ckpt",
            },
        )
        s3_config = object()  # e.g. a botocore Config, which OmegaConf cannot hold
        with (
            patch("regrex.models.checkpoint_utils.download_from_s3", return_value=tmp_path / "m.ckpt") as s3,
            patch("regrex.models.checkpoint_utils.load_lightning_checkpoint", return_value=nn.Linear(1, 1)) as local,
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
                        "_target_": "regrex.models.checkpoint_utils._load_checkpoint_source",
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
                        "source": "huggingface_checkpoint",
                    }
                },
                ValueError,
                "zoo names support sources",
            ),
            (
                {"m": {"checkpoint": "c", "description": "d"}},
                {
                    "c": {
                        "_target_": "regrex.models.checkpoint_utils.load_model_from_pretrained",
                        "source": "alphagenome",
                        "model_name": "org/x",
                        "cache_dir": "/elsewhere",
                    }
                },
                ValueError,
                "call-time arguments",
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

    @patch("regrex.models.checkpoint_utils.load_hf_checkpoint")
    def test_repo_id_with_slash_triggers_hub_download(self, mock_hf_repo, sample_registry):
        mock_model = MagicMock(spec=nn.Module)
        mock_hf_repo.return_value = mock_model

        result = load_model("org/my-private-model", registry_path=sample_registry)

        mock_hf_repo.assert_called_once()
        assert result is mock_model

    @patch("regrex.models.checkpoint_utils.load_hf_checkpoint")
    def test_passes_hf_token_to_hub_repo_loader(self, mock_hf_repo, sample_registry):
        mock_hf_repo.return_value = MagicMock(spec=nn.Module)

        load_model("org/my-model", registry_path=sample_registry, hf_token="secret")

        assert mock_hf_repo.call_args[1]["token"] == "secret"

    @patch("regrex.models.checkpoint_utils.load_hf_checkpoint")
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
        with patch("regrex.models.checkpoint_utils.load_hf_checkpoint", return_value=nn.Linear(1, 1)) as hf_repo:
            load_model("bare-repo", registry_path=sample_registry, hf_token="secret")
        assert hub_probe.call_args.args == ("bare-repo",)
        assert hub_probe.call_args.kwargs["token"] == "secret"
        assert hf_repo.call_args.args == ("bare-repo",)


def test_pretrained_option_the_wrapper_lacks_is_rejected_before_loading():
    """A registry option such as ``revision`` reaches only wrappers that define it.

    ``EnformerWrapper.from_pretrained`` has no ``revision``; the error names the wrapper and
    its options instead of a bare ``TypeError``, and nothing is downloaded.
    """
    from regrex.models import checkpoint_utils

    with pytest.raises(ValueError, match=r"EnformerWrapper.from_pretrained does not accept \['revision'\]"):
        checkpoint_utils.load_pretrained_weights("enformer", "org/enformer", revision="abc123")
