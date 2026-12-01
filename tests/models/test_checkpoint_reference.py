"""Checkpoint-string resolution order, error propagation and fresh loading."""

import logging
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, OfflineModeIsEnabled, RepositoryNotFoundError
from omegaconf import OmegaConf

from regrex._config import _group_options
from regrex.models import _checkpoint_reference as ref_module
from regrex.models._checkpoint_reference import (
    _CheckpointReference,
    _classify_checkpoint_reference,
    _load_checkpoint_reference,
    _resolve_checkpoint_reference,
)
from regrex.models.checkpoint_utils import DEFAULT_CACHE_DIR
from regrex.models.lightning_module import BaseLightningModule
from regrex.models.model_zoo import _load_bundled_registry, load_model

CONF = Path(__file__).resolve().parents[2] / "conf"
ZOO_NAME = "BG-human-dilatedCNN"
CONFIG_NAME = "enformer_official"
SEQ_LEN = 32


class Calls:
    """Mocks for the HF probe and every loader, instantiation and download."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.probe = MagicMock(name="model_info")
        monkeypatch.setattr("huggingface_hub.model_info", self.probe)
        self.leaves = {}
        for name in ("_load_checkpoint_alias", "_load_checkpoint_source", "load_lightning_checkpoint"):
            self.leaves[name] = MagicMock(name=name)
            monkeypatch.setattr(ref_module, name, self.leaves[name])
        for target in (
            "hydra.utils.instantiate",
            "regrex.models.checkpoint_utils.download_from_s3",
            "huggingface_hub.hf_hub_download",
            "huggingface_hub.list_repo_files",
        ):
            self.leaves[target] = MagicMock(name=target)
            monkeypatch.setattr(target, self.leaves[target])

    def assert_no_construction(self) -> None:
        assert {name: mock.call_count for name, mock in self.leaves.items() if mock.call_count} == {}


@pytest.fixture()
def calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Calls:
    monkeypatch.chdir(tmp_path)
    return Calls(monkeypatch)


def _touch(name: str) -> Path:
    path = Path(name).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a checkpoint")
    return path


# ---------------------------------------------------------------------------
# Zoo and checkpoint configs (sources 1 and 2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "kind"), [(ZOO_NAME, "zoo"), (CONFIG_NAME, "config")])
def test_registered_names_win_over_same_named_file(calls: Calls, name: str, kind: str) -> None:
    _touch(name)
    assert _resolve_checkpoint_reference(name) == _CheckpointReference(kind, name)
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_zoo_load_uses_alias_loader_once(calls: Calls) -> None:
    reference = _resolve_checkpoint_reference(ZOO_NAME)
    model = _load_checkpoint_reference(reference)

    loader = calls.leaves["_load_checkpoint_alias"]
    assert model is loader.return_value
    loader.assert_called_once()
    alias, name = loader.call_args.args
    assert name == ZOO_NAME
    assert alias == _load_bundled_registry()[ZOO_NAME]
    calls.probe.assert_not_called()


def test_config_load_instantiates_composed_descriptor(calls: Calls) -> None:
    model = _load_checkpoint_reference(_resolve_checkpoint_reference(CONFIG_NAME))

    instantiate = calls.leaves["hydra.utils.instantiate"]
    instantiate.assert_called_once()
    descriptor = instantiate.call_args.args[0]
    assert OmegaConf.to_container(descriptor) == OmegaConf.to_container(
        OmegaConf.load(CONF / "checkpoint" / f"{CONFIG_NAME}.yaml")
    )
    # Same call-time arguments as a zoo name: the pretrained loader receives only the resolved token.
    assert instantiate.call_args.kwargs == {"_partial_": True, "_convert_": "all"}
    loader = instantiate.return_value
    assert model is loader.return_value
    assert set(loader.call_args.kwargs) == {"token"}
    calls.probe.assert_not_called()


def test_config_instantiation_error_propagates_without_fallback(calls: Calls) -> None:
    _touch(CONFIG_NAME)
    calls.leaves["hydra.utils.instantiate"].side_effect = RuntimeError("descriptor broke")

    with pytest.raises(RuntimeError, match="descriptor broke"):
        _load_checkpoint_reference(_resolve_checkpoint_reference(CONFIG_NAME))
    calls.probe.assert_not_called()
    calls.leaves["load_lightning_checkpoint"].assert_not_called()


def test_config_composition_error_propagates_without_fallback(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    _touch(CONFIG_NAME)
    monkeypatch.setattr("regrex._config._compose_config", MagicMock(side_effect=ValueError("cannot compose")))

    with pytest.raises(ValueError, match="cannot compose"):
        _load_checkpoint_reference(_resolve_checkpoint_reference(CONFIG_NAME))
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_zoo_alias_index_is_not_a_config_option() -> None:
    options = _group_options("checkpoint")
    assert CONFIG_NAME in options
    assert not {"aliases", "zoo/aliases", "zoo"} & set(options)


def test_malformed_registry_fails_even_for_local_file(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _touch("model.ckpt")
    monkeypatch.setattr(ref_module, "_load_bundled_registry", MagicMock(side_effect=ValueError("zoo index broken")))

    with pytest.raises(ValueError, match="zoo index broken"):
        _resolve_checkpoint_reference(str(path))


# ---------------------------------------------------------------------------
# Hugging Face (source 4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["best.ckpt", "org/model"])
def test_positive_hf_probe_wins_over_same_named_file(calls: Calls, name: str) -> None:
    _touch(name)
    assert _resolve_checkpoint_reference(name) == _CheckpointReference("huggingface", name)
    calls.probe.assert_called_once()
    assert calls.probe.call_args.args == (name,)
    calls.assert_no_construction()


@pytest.mark.parametrize(
    "error",
    [
        RepositoryNotFoundError("404 Repository Not Found"),
        GatedRepoError("403 gated repo"),
        HfHubHTTPError("401 Unauthorized"),
        HfHubHTTPError("503 Service Unavailable"),
        ConnectionError("connection refused"),
        OfflineModeIsEnabled("HF_HUB_OFFLINE=1"),
    ],
    ids=["not-found", "gated", "auth", "5xx", "connection", "offline"],
)
def test_ambiguous_hf_errors_propagate_without_local_fallback(calls: Calls, error: Exception) -> None:
    _touch("org/model")
    calls.probe.side_effect = error

    with pytest.raises(type(error)) as raised:
        _resolve_checkpoint_reference("org/model")
    assert raised.value is error
    calls.assert_no_construction()


@pytest.mark.parametrize("name", ["./model.ckpt", "runs/fold0/best.ckpt", "~/model.ckpt"])
def test_invalid_repo_id_skips_probe_and_resolves_local(
    calls: Calls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = _touch(str(Path(name).expanduser()))

    assert _resolve_checkpoint_reference(name) == _CheckpointReference("local", str(path))
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_absolute_path_skips_probe(calls: Calls) -> None:
    path = _touch("model.ckpt")
    assert _resolve_checkpoint_reference(str(path)) == _CheckpointReference("local", str(path))
    calls.probe.assert_not_called()


def test_hf_load_uses_source_loader_once(calls: Calls) -> None:
    model = _load_checkpoint_reference(_resolve_checkpoint_reference("org/model"))

    loader = calls.leaves["_load_checkpoint_source"]
    assert model is loader.return_value
    loader.assert_called_once_with("org/model", device=None, cache_dir=DEFAULT_CACHE_DIR, s3_kwargs=None, hf_token=None)


# ---------------------------------------------------------------------------
# S3 (source 3) and unmatched references
# ---------------------------------------------------------------------------
def test_s3_bypasses_hf_and_local(calls: Calls) -> None:
    uri = "s3://bucket/key.ckpt"
    _touch("s3:/bucket/key.ckpt")

    reference = _resolve_checkpoint_reference(uri)
    assert reference == _CheckpointReference("s3", uri)
    calls.probe.assert_not_called()
    calls.assert_no_construction()

    loader = calls.leaves["_load_checkpoint_source"]
    loader.side_effect = RuntimeError("s3 download failed")
    with pytest.raises(RuntimeError, match="s3 download failed"):
        _load_checkpoint_reference(reference)
    loader.assert_called_once_with(uri, device=None, cache_dir=DEFAULT_CACHE_DIR, s3_kwargs=None, hf_token=None)
    calls.leaves["load_lightning_checkpoint"].assert_not_called()


def test_no_match_names_every_source(calls: Calls) -> None:
    with pytest.raises(FileNotFoundError) as raised:
        _resolve_checkpoint_reference("./missing.ckpt")
    message = str(raised.value)
    for source in ("model zoo", "checkpoint config", "S3", "Hugging Face: skipped, not a valid repo ID", "local path"):
        assert source in message
    assert str(Path("missing.ckpt").absolute()) in message
    calls.probe.assert_not_called()


# ---------------------------------------------------------------------------
# Explicit checkpoint_source: one source, no fallback
# ---------------------------------------------------------------------------
def test_explicit_local_skips_hub_and_registered_names(calls: Calls) -> None:
    bare = _touch("best.ckpt")  # a valid repo ID: "auto" would probe the Hub
    zoo_file = _touch(ZOO_NAME)  # "auto" would pick the zoo name

    assert _resolve_checkpoint_reference("best.ckpt", checkpoint_source="local") == _CheckpointReference(
        "local", str(bare)
    )
    assert _resolve_checkpoint_reference(ZOO_NAME, checkpoint_source="local") == _CheckpointReference(
        "local", str(zoo_file)
    )
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_explicit_local_without_file_raises(calls: Calls) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint_source='local' but there is no file"):
        _resolve_checkpoint_reference("best.ckpt", checkpoint_source="local")
    calls.probe.assert_not_called()


@pytest.mark.parametrize(
    ("name", "source"), [(ZOO_NAME, "zoo"), (CONFIG_NAME, "config"), ("s3://bucket/key.ckpt", "s3")]
)
def test_explicit_source_selects_that_source(calls: Calls, name: str, source: str) -> None:
    assert _resolve_checkpoint_reference(name, checkpoint_source=source) == _CheckpointReference(source, name)
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_explicit_huggingface_probes_a_registered_name(calls: Calls) -> None:
    reference = _resolve_checkpoint_reference(CONFIG_NAME, checkpoint_source="huggingface")

    assert reference == _CheckpointReference("huggingface", CONFIG_NAME)
    assert calls.probe.call_args.args == (CONFIG_NAME,)


def test_explicit_huggingface_probe_error_propagates(calls: Calls) -> None:
    _touch("org/model")
    error = RepositoryNotFoundError("404 Repository Not Found")
    calls.probe.side_effect = error

    with pytest.raises(RepositoryNotFoundError) as raised:
        _resolve_checkpoint_reference("org/model", checkpoint_source="huggingface")
    assert raised.value is error
    calls.assert_no_construction()


@pytest.mark.parametrize(
    ("name", "source", "problem"),
    [
        (CONFIG_NAME, "zoo", "not a model zoo name"),
        (ZOO_NAME, "config", "not a checkpoint/ config option"),
        ("org/model", "s3", "not an s3:// URI"),
        ("./model.ckpt", "huggingface", "not a valid Hugging Face repo ID"),
    ],
)
def test_explicit_source_mismatch_raises_without_fallback(calls: Calls, name: str, source: str, problem: str) -> None:
    _touch(name)  # a same-named file must not be used as a fallback

    with pytest.raises(ValueError, match=f"checkpoint_source={source!r} but .* is {problem}"):
        _resolve_checkpoint_reference(name, checkpoint_source=source)
    calls.probe.assert_not_called()
    calls.assert_no_construction()


def test_unknown_checkpoint_source_raises(calls: Calls) -> None:
    with pytest.raises(ValueError, match="Unknown checkpoint_source 'hub'"):
        _resolve_checkpoint_reference("org/model", checkpoint_source="hub")  # type: ignore[arg-type]
    calls.probe.assert_not_called()


def test_auto_no_match_suggests_checkpoint_source(calls: Calls) -> None:
    with pytest.raises(FileNotFoundError, match="Pass checkpoint_source="):
        _resolve_checkpoint_reference("./missing.ckpt")


@pytest.mark.parametrize("source", ["auto", "huggingface"])
def test_classification_defers_repo_ids_to_the_probe_and_stays_offline(calls: Calls, source: str) -> None:
    _touch("best.ckpt")
    assert _classify_checkpoint_reference("best.ckpt", checkpoint_source=source) is None
    assert _classify_checkpoint_reference("best.ckpt", checkpoint_source="local") == _CheckpointReference(
        "local", str(Path("best.ckpt").absolute())
    )
    assert _classify_checkpoint_reference(ZOO_NAME) == _CheckpointReference("zoo", ZOO_NAME)
    with pytest.raises(ValueError, match="checkpoint_source='zoo' but 'best.ckpt' is not a model zoo name"):
        _classify_checkpoint_reference("best.ckpt", checkpoint_source="zoo")
    assert calls.probe.call_count == 0
    calls.assert_no_construction()


def test_corrupt_local_file_raises_load_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    path = _touch("corrupt.ckpt")

    reference = _resolve_checkpoint_reference("./corrupt.ckpt")
    assert reference == _CheckpointReference("local", str(path))
    with pytest.raises(Exception) as raised:
        _load_checkpoint_reference(reference)
    assert not isinstance(raised.value, FileNotFoundError)


# ---------------------------------------------------------------------------
# Fresh modules from a real synthetic checkpoint
# ---------------------------------------------------------------------------
@pytest.fixture()
def tiny_checkpoint(tmp_path: Path) -> Path:
    """Save a small DilatedCNN Lightning checkpoint with random nonzero weights."""
    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=["track_0", "track_1"],
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": SEQ_LEN,
            "output_bins": 1,
            "first_conv_filters": 4,
            "first_conv_filter_size": 3,
            "first_conv_activation": {"_target_": "torch.nn.GELU"},
            "first_conv_normalization": None,
            "first_conv_pool": None,
            "first_conv_dropout": None,
            "n_dil_layers": 1,
            "num_filters": 4,
            "filter_size": 3,
            "activation": {"_target_": "torch.nn.ReLU"},
            "normalization": None,
            "dropout": None,
            "output_activation": None,
            "dense_bias": True,
        },
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    path = tmp_path / "tiny.ckpt"
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return path


def test_each_load_builds_an_independent_module(tiny_checkpoint: Path) -> None:
    reference = _resolve_checkpoint_reference(str(tiny_checkpoint))
    first = _load_checkpoint_reference(reference)
    second = _load_checkpoint_reference(reference)

    assert first is not second
    first_state, second_state = first.state_dict(), second.state_dict()
    assert first_state
    assert any(tensor.abs().sum() > 0 for tensor in first_state.values())
    torch.testing.assert_close(first_state, second_state)
    for key in first_state:
        assert first_state[key].data_ptr() != second_state[key].data_ptr()

    expected = {key: tensor.clone() for key, tensor in second_state.items()}
    with torch.no_grad():
        for parameter in first.parameters():
            parameter.add_(1.0)
    torch.testing.assert_close(second.state_dict(), expected)


def test_local_reference_matches_load_model(tiny_checkpoint: Path) -> None:
    resolved = _load_checkpoint_reference(_resolve_checkpoint_reference(str(tiny_checkpoint))).eval()
    loaded = load_model(str(tiny_checkpoint))

    assert type(resolved) is type(loaded)
    torch.testing.assert_close(resolved.state_dict(), loaded.state_dict())
    x = torch.randint(0, 4, (2, SEQ_LEN), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(resolved(x), loaded(x))


# ---------------------------------------------------------------------------
# Public load_model follows the same resolution
# ---------------------------------------------------------------------------
HUB_ERRORS = [RepositoryNotFoundError("404 Repository Not Found"), GatedRepoError("403 gated repo")]


@pytest.fixture()
def hub(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Offline Hugging Face probe, file listing and download."""
    mocks = {name: MagicMock(name=name) for name in ("model_info", "list_repo_files", "hf_hub_download")}
    for name, mock in mocks.items():
        monkeypatch.setattr(f"huggingface_hub.{name}", mock)
    return mocks


@pytest.mark.parametrize("error", HUB_ERRORS, ids=["not-found", "gated"])
def test_load_model_same_named_file_needs_explicit_local_spelling(
    tiny_checkpoint: Path, hub: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copy(tiny_checkpoint, tmp_path / "best.ckpt")
    hub["model_info"].side_effect = error

    with pytest.raises(type(error)) as raised:
        load_model("best.ckpt")  # a valid repo ID: probed first, and the Hub's answer is final
    assert raised.value is error
    hub["list_repo_files"].assert_not_called()

    first = load_model("./best.ckpt", mode="train")
    second = load_model("./best.ckpt")
    assert hub["model_info"].call_count == 1  # the explicit local spelling skips the probe
    assert first is not second
    assert first.training and not second.training
    torch.testing.assert_close(first.state_dict(), second.state_dict())


@pytest.mark.parametrize("error", HUB_ERRORS, ids=["not-found", "gated"])
def test_load_model_hub_listing_errors_keep_their_type(hub: dict[str, MagicMock], error: Exception) -> None:
    hub["list_repo_files"].side_effect = error

    with pytest.raises(type(error)) as raised:
        load_model("org/model")
    assert raised.value is error
    hub["hf_hub_download"].assert_not_called()


def test_load_model_accessible_repo_without_checkpoint_is_a_content_error(hub: dict[str, MagicMock]) -> None:
    hub["list_repo_files"].return_value = ["README.md", "pytorch_model.bin"]
    with pytest.raises(ValueError, match=r"No \.ckpt file found in HuggingFace repo 'org/model'") as raised:
        load_model("org/model")
    assert "regrex.list_models()" in str(raised.value)  # published weights load by zoo name, never by bare ID


def test_load_model_threads_settings_and_hides_token(
    tiny_checkpoint: Path,
    hub: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "hf_explicit_secret_token"
    monkeypatch.setenv("HF_TOKEN", "env-token")
    hub["list_repo_files"].return_value = ["model.ckpt"]
    hub["hf_hub_download"].return_value = str(tiny_checkpoint)

    with caplog.at_level(logging.DEBUG):
        model = load_model("org/model", hf_token=secret, cache_dir=tmp_path / "cache", device="cpu")

    assert hub["model_info"].call_args.kwargs["token"] == secret
    assert hub["list_repo_files"].call_args.kwargs["token"] == secret
    download = hub["hf_hub_download"].call_args.kwargs
    assert (download["token"], download["cache_dir"]) == (secret, str(tmp_path / "cache" / "huggingface"))
    assert not model.training
    assert {parameter.device.type for parameter in model.parameters()} == {"cpu"}

    hub["model_info"].side_effect = RepositoryNotFoundError("404 Repository Not Found")
    with caplog.at_level(logging.DEBUG), pytest.raises(RepositoryNotFoundError):
        load_model("org/other", hf_token=secret)
    assert secret not in caplog.text


def test_load_model_s3_routes_by_scheme_with_caller_settings(
    tiny_checkpoint: Path, hub: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    _touch("s3:/bucket/key.ckpt")  # a same-spelled local file is never consulted
    s3_kwargs = {"region_name": "us-west-2"}
    with patch("regrex.models.checkpoint_utils.download_from_s3", return_value=tiny_checkpoint) as download:
        model = load_model("s3://bucket/key.ckpt", cache_dir=tmp_path / "cache", s3_kwargs=s3_kwargs, mode="train")

    download.assert_called_once_with("s3://bucket/key.ckpt", cache_dir=tmp_path / "cache", s3_kwargs=s3_kwargs)
    hub["model_info"].assert_not_called()
    assert model.training


def _checkpoint_strings(node: object) -> list[str]:
    if isinstance(node, dict):
        return [found for value in node.values() for found in _checkpoint_strings(value)]
    if isinstance(node, list):
        return [found for value in node for found in _checkpoint_strings(value)]
    return [node] if isinstance(node, str) and node.endswith(".ckpt") and not node.startswith("s3://") else []


def test_packaged_eval_examples_spell_local_checkpoints_so_they_skip_the_hub(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huggingface_hub.errors import HFValidationError
    from huggingface_hub.utils import validate_repo_id

    monkeypatch.delenv("EVAL_CHECKPOINT", raising=False)
    references = [
        reference
        for path in sorted((CONF / "eval").glob("*.yaml"))
        for reference in _checkpoint_strings(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    ]
    assert "./checkpoints/toy_model.ckpt" in references
    for reference in references:
        with pytest.raises(HFValidationError):
            validate_repo_id(reference)

    path = _touch("checkpoints/toy_model.ckpt")
    assert _resolve_checkpoint_reference("./checkpoints/toy_model.ckpt") == _CheckpointReference("local", str(path))
    calls.probe.assert_not_called()


def test_load_model_explicit_local_loads_bare_name_offline(
    tiny_checkpoint: Path, hub: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copy(tiny_checkpoint, tmp_path / "best.ckpt")
    hub["model_info"].side_effect = OfflineModeIsEnabled("HF_HUB_OFFLINE=1")

    model = load_model("best.ckpt", checkpoint_source="local")

    hub["model_info"].assert_not_called()
    torch.testing.assert_close(model.state_dict(), load_model(str(tmp_path / "best.ckpt")).state_dict())


@pytest.mark.parametrize("config_name", ["alphagenome_from_checkpoint", "borzoi_from_checkpoint"])
def test_from_checkpoint_model_configs_pass_checkpoint_source(
    tiny_checkpoint: Path, hub: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, config_name: str
) -> None:
    from hydra.utils import instantiate

    monkeypatch.chdir(tmp_path)
    shutil.copy(tiny_checkpoint, tmp_path / "best.ckpt")
    cfg = OmegaConf.load(CONF / "model" / f"{config_name}.yaml")
    assert cfg.checkpoint_source == "auto"

    cfg.name, cfg.checkpoint_source = "best.ckpt", "local"
    model = instantiate(cfg)

    hub["model_info"].assert_not_called()
    torch.testing.assert_close(model.state_dict(), load_model(str(tmp_path / "best.ckpt")).state_dict())
