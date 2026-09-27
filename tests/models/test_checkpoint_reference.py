"""Checkpoint-string resolution order, error propagation and fresh loading."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, OfflineModeIsEnabled, RepositoryNotFoundError
from omegaconf import OmegaConf

from regrex._config import _group_options
from regrex.models import _checkpoint_reference as ref_module
from regrex.models._checkpoint_reference import (
    _CheckpointReference,
    _load_checkpoint_reference,
    _resolve_checkpoint_reference,
)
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
        for name in ("_load_checkpoint_alias", "_load_checkpoint_source", "_load_local_checkpoint"):
            self.leaves[name] = MagicMock(name=name)
            monkeypatch.setattr(ref_module, name, self.leaves[name])
        for target in (
            "hydra.utils.instantiate",
            "regrex.models.model_zoo._download_from_s3",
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
# R1/R3: zoo and checkpoint configs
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
    assert model is instantiate.return_value
    instantiate.assert_called_once()
    descriptor = instantiate.call_args.args[0]
    assert OmegaConf.to_container(descriptor) == OmegaConf.to_container(
        OmegaConf.load(CONF / "checkpoint" / f"{CONFIG_NAME}.yaml")
    )
    assert instantiate.call_args.kwargs == {"_convert_": "all"}
    calls.probe.assert_not_called()


def test_config_instantiation_error_propagates_without_fallback(calls: Calls) -> None:
    _touch(CONFIG_NAME)
    calls.leaves["hydra.utils.instantiate"].side_effect = RuntimeError("descriptor broke")

    with pytest.raises(RuntimeError, match="descriptor broke"):
        _load_checkpoint_reference(_resolve_checkpoint_reference(CONFIG_NAME))
    calls.probe.assert_not_called()
    calls.leaves["_load_local_checkpoint"].assert_not_called()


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
# R2/R4: Hugging Face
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
    loader.assert_called_once_with("org/model")


# ---------------------------------------------------------------------------
# S3 and R5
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
    loader.assert_called_once_with(uri)
    calls.leaves["_load_local_checkpoint"].assert_not_called()


def test_no_match_names_every_source(calls: Calls) -> None:
    with pytest.raises(FileNotFoundError) as raised:
        _resolve_checkpoint_reference("./missing.ckpt")
    message = str(raised.value)
    for source in ("model zoo", "checkpoint config", "S3", "Hugging Face: skipped, not a valid repo ID", "local path"):
        assert source in message
    assert str(Path("missing.ckpt").absolute()) in message
    calls.probe.assert_not_called()


def test_corrupt_local_file_raises_load_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    path = _touch("corrupt.ckpt")

    reference = _resolve_checkpoint_reference("./corrupt.ckpt")
    assert reference == _CheckpointReference("local", str(path))
    with pytest.raises(Exception) as raised:
        _load_checkpoint_reference(reference)
    assert not isinstance(raised.value, FileNotFoundError)


# ---------------------------------------------------------------------------
# O2/F2: fresh modules from a real synthetic checkpoint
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
