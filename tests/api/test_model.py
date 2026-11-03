"""Public Model: offline declarations, geometry fill, path checks, live-state ownership and replay."""

from __future__ import annotations

import errno
import functools
import logging
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from huggingface_hub.errors import RepositoryNotFoundError

import regrex.api._config_context as config_context
from regrex import Data, Model, set_config_dirs
from regrex.models import _checkpoint_reference as ref_module
from regrex.models import checkpoint_utils, model_zoo
from regrex.models.alphagenome import ALPHAGENOME_DEFAULT_INPUT_LENGTH
from regrex.models.base import BaseModel, CutPoint, ModelConstraints
from regrex.models.dilated_cnn import DilatedCNN, create_dilated_cnn
from regrex.models.lightning_module import BaseLightningModule
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot
from tests.data.store_helpers import make_store

# Small DilatedCNN hyperparameters so builds stay fast; every key exists in conf/model/dilated_cnn.yaml.
TINY = {
    "first_conv_filters": 4,
    "first_conv_filter_size": 3,
    "first_conv_normalization": None,
    "first_conv_dropout": None,
    "n_dil_layers": 1,
    "num_filters": 4,
    "dropout": None,
    "output_activation": None,
}
K6_NOTE = "could not be reached"
PACKAGED_DILATED_CNN = yaml.safe_load((Path(__file__).parents[2] / "conf/model/dilated_cnn.yaml").read_text())


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------
def _data(tmp_path: Path, name: str, *, input_length: int, track_ids: tuple[str, ...] = ("t0", "t1")) -> Data:
    return Data(make_store(tmp_path / f"{name}.zarr", input_length=input_length, track_ids=track_ids))


@pytest.fixture()
def data32(tmp_path: Path) -> Data:
    return _data(tmp_path, "d32", input_length=32)


# Long enough for the packaged DilatedCNN's receptive field (1,021 bp).
PACKAGED_LENGTH = 1024


@pytest.fixture()
def data_packaged(tmp_path: Path) -> Data:
    return _data(tmp_path, "d1024", input_length=PACKAGED_LENGTH)


# TINY plus a batch norm, so the model has persistent buffers.
TINY_BN = {**TINY, "first_conv_normalization": {"_target_": "torch.nn.BatchNorm1d"}}
# The remaining DilatedCNN arguments, for building one directly or saving a checkpoint.
ARCHITECTURE = {
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_pool": None,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.ReLU"},
    "normalization": None,
    "dense_bias": True,
}


def _tiny_cnn(target_names: list[str], params: dict[str, Any] = TINY) -> DilatedCNN:
    return create_dilated_cnn(target_names, input_length=32, output_bins=1, **ARCHITECTURE, **params)


def _save_dilated_cnn(
    path: Path, *, input_length: int, target_names: list[str], seed: int = 0, params: dict[str, Any] = TINY
) -> Path:
    """Save a small DilatedCNN Lightning checkpoint with random nonzero weights (as in the T08 tests)."""
    torch.manual_seed(seed)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=target_names,
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": input_length,
            "output_bins": 1,
            **ARCHITECTURE,
            **params,
        },
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return path


@pytest.fixture()
def tiny_checkpoint(tmp_path: Path) -> Path:
    return _save_dilated_cnn(tmp_path / "tiny.ckpt", input_length=32, target_names=["t0", "t1"])


def _write_config(root: Path, group: str, name: str, config: dict[str, Any]) -> Path:
    path = root / group / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config))
    return root


@pytest.fixture(autouse=True)
def _restore_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_context, "_default_context", config_context._default_context)


def _forbid(monkeypatch: pytest.MonkeyPatch, target: str) -> MagicMock:
    spy = MagicMock(name=target, side_effect=AssertionError(f"{target} called during declaration"))
    monkeypatch.setattr(target, spy)
    return spy


def _forbid_factory(monkeypatch: pytest.MonkeyPatch, module: str, name: str) -> MagicMock:
    """Replace a factory with a raising spy that keeps its signature (so its class stays declared)."""
    original = getattr(__import__(module, fromlist=[name]), name)
    spy = MagicMock(side_effect=AssertionError(f"{name} called during declaration"))

    @functools.wraps(original)
    def forbidden(*args: object, **kwargs: object) -> object:
        return spy(*args, **kwargs)

    monkeypatch.setattr(f"{module}.{name}", forbidden)
    return spy


@pytest.fixture()
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[MagicMock]]:
    """Forbid Hugging Face, S3 and every checkpoint loader; yield the spies."""
    spies = [
        _forbid(monkeypatch, target)
        for target in (
            "huggingface_hub.model_info",
            "huggingface_hub.hf_hub_download",
            "huggingface_hub.list_repo_files",
            "regrex.models.checkpoint_utils.download_from_s3",
        )
    ]
    for name in ("_load_checkpoint_alias", "_load_checkpoint_source", "load_lightning_checkpoint"):
        spies.append(_forbid(monkeypatch, f"{ref_module.__name__}.{name}"))
    yield spies
    assert all(spy.call_count == 0 for spy in spies)


def _read_everything(model: Model) -> None:
    """Touch every offline surface; values that need Data or loading raise ValueError."""
    for name in ("config", "input_length", "bin_size", "output_bins", "target_names", "output_geometry"):
        try:
            getattr(model, name)
        except ValueError:
            pass
    assert model.training_config is None
    assert model.provenance is None
    _ = model.input_length_fixed, model.supported_heads
    model._preview()


# A tiny backbone with an `encoder` cut point, for the accepted encoder-head path without AlphaGenome.
class TinyEncoderModel(BaseModel):
    constraints = ModelConstraints("profile", min_input_length=64)
    cut_points = MappingProxyType(
        {"encoder": CutPoint(bin_size=8, channels=4, constraints=ModelConstraints("profile"), freezing={})}
    )

    def __init__(self, target_names: list[str], input_length: int = 64, output_bins: int = 8) -> None:
        super().__init__()
        self._names = list(target_names)
        self._length = input_length
        self._bins = output_bins
        self.encoder = torch.nn.Conv1d(NUM_BASES, 4, kernel_size=8, stride=8)
        self.head = torch.nn.Linear(4, len(target_names))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.head(self.embed(x, at="encoder"))

    def embed(self, x: torch.Tensor, at: str) -> torch.Tensor:
        padded = torch.nn.functional.pad(x.transpose(1, 2), (0, -x.size(1) % 8))
        return self.encoder(padded).transpose(1, 2)  # (B, ceil(L / 8), 4)

    @property
    def target_names(self) -> list[str]:
        return self._names

    @property
    def input_length(self) -> int:
        return self._length

    @property
    def bin_size(self) -> int:
        return 8

    @property
    def output_bins(self) -> int:
        return self._bins


def create_tiny_encoder(target_names: list[str], **params: Any) -> TinyEncoderModel:
    return TinyEncoderModel(target_names, **params)


def load_tiny_encoder(input_length: int) -> TinyEncoderModel:
    return TinyEncoderModel(["activity"], input_length=input_length)


def undeclared_factory(target_names, input_length, output_bins, **params):  # noqa: ANN001, ANN201
    """An unannotated user factory that ignores the requested length."""
    return create_dilated_cnn(target_names, input_length=16, output_bins=output_bins, **params)


def not_a_model_factory(**params):  # noqa: ANN003, ANN201
    """An unannotated user factory that returns a plain module, not a BaseModel."""
    return torch.nn.Linear(1, 1)


# ---------------------------------------------------------------------------
# 1. Offline declaration and preview (paper case 1)
# ---------------------------------------------------------------------------
def test_config_only_declaration_is_offline_and_filled_from_data(
    data_packaged: Data, offline: list[MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _forbid_factory(monkeypatch, "regrex.models.dilated_cnn", "create_dilated_cnn")
    instantiate = _forbid(monkeypatch, "hydra.utils.instantiate")

    model = Model("crested", data=data_packaged)
    _read_everything(model)

    assert (model.input_length, model.bin_size, model.output_bins) == (PACKAGED_LENGTH, 1, 1)
    assert model.output_geometry == "scalar"
    assert model.input_length_fixed is False
    assert model.target_names == ["t0", "t1"]
    assert model.supported_heads == ("dilated_cnn", "dilated_cnn_logits")
    config = model.config
    assert set(config) == {"model", "checkpoint", "head", "output_tracks"}
    assert config["checkpoint"] is None and config["head"] is None
    assert config["model"]["input_length"] == PACKAGED_LENGTH
    assert config["model"]["target_names"] == ["t0", "t1"]
    assert model._preview()["values"]["input_length"] == {"value": PACKAGED_LENGTH, "source": "data", "reason": None}
    with pytest.raises(RuntimeError, match="declaration with no live module"):
        _ = model.module
    assert factory.call_count == instantiate.call_count == 0


def test_config_is_a_copy(data_packaged: Data) -> None:
    model = Model("crested", data=data_packaged)
    model.config["model"]["target_names"].append("edited")
    assert model.config["model"]["target_names"] == ["t0", "t1"]


def test_without_data_values_stay_unresolved_with_guidance(caplog: pytest.LogCaptureFixture) -> None:
    model = Model("crested")
    with caplog.at_level(logging.ERROR):
        preview = model._preview()
    assert not caplog.records  # an unresolved value is reported, not logged as an error
    assert preview["values"]["target_names"]["reason"].endswith("let the experiment's Data fill it.")
    assert model.input_length == 2114  # the configured default
    with pytest.raises(ValueError, match="target_names is filled from Data; pass data="):
        _ = model.target_names
    with pytest.raises(ValueError, match="target_names is filled from Data"):
        model._build(seed=0)
    assert model._preview()["values"]["target_names"]["source"] == "unresolved"


def test_interpolations_follow_parameters_and_data(tmp_path: Path, data32: Data) -> None:
    linked = {
        **PACKAGED_DILATED_CNN,
        **TINY,
        "num_filters": "${model.first_conv_filters}",
        "input_length": 2114,
        "linked_length": "${model.input_length}",  # declaration only; never built
    }
    root = _write_config(tmp_path / "lab", "model", "lab_linked", linked)
    config = Model("lab_linked", data=data32, first_conv_filters=8, config_dirs=[root]).config["model"]
    assert (config["first_conv_filters"], config["num_filters"]) == (8, 8)
    assert config["linked_length"] == 32  # follows the Data-filled input_length, not 2114


def test_unknown_names_and_parameters_are_actionable() -> None:
    with pytest.raises(ValueError, match=r"Unknown model config 'crestemplate'.*Did you mean \['crested'\]"):
        Model("crestemplate")
    with pytest.raises(TypeError, match=r"no parameter 'num_filter' \(did you mean 'num_filters'\?\)"):
        Model("crested", num_filter=8)
    with pytest.raises(TypeError, match="no parameter 'bin_size'"):
        Model("crested", bin_size=1)  # DilatedCNN fixes bin_size; its config does not declare it
    with pytest.raises(TypeError, match=r"\['_target_'\] are reserved Hydra keys"):
        Model("crested", _target_="regrex.models.readout_head.ScalarReadoutHead")
    with pytest.raises(ValueError, match="Unknown head config 'mpraa'"):
        Model("alphagenome", head="mpraa")


@pytest.mark.parametrize("key", ["input_length", "bin_size", "output_bins", "target_names"])
def test_explicit_none_for_geometry_or_data_value_is_a_type_error(key: str, data32: Data) -> None:
    with pytest.raises(TypeError, match=rf"\['{key}'\] cannot be None; omit a parameter to keep the config value"):
        Model("crested", **{key: None})
    with pytest.raises(TypeError, match=rf"\['{key}'\] cannot be None"):
        Model("crested", data=data32, **{key: None})


def test_omission_and_meaningful_nulls_keep_their_contracts(data_packaged: Data) -> None:
    assert Model("crested").input_length == 2114  # omitted: the configured default
    model = Model("crested", data=data_packaged, checkpoint=None, head=None)  # None: no checkpoint, no head
    assert model.config["checkpoint"] is None and model.config["head"] is None
    assert model.input_length == PACKAGED_LENGTH
    with pytest.raises(ValueError, match="explicit input_length=2114 conflicts"):  # a real value error stays one
        Model("crested", data=data_packaged, input_length=2114)


# ---------------------------------------------------------------------------
# 2. Data/explicit length conflicts and one combined constraint message
# ---------------------------------------------------------------------------
def test_explicit_length_conflicting_with_data_raises(data_packaged: Data) -> None:
    with pytest.raises(ValueError, match="explicit input_length=2114 conflicts with Data.input_length=1024"):
        Model("crested", data=data_packaged, input_length=2114)
    assert Model("crested", data=data_packaged, input_length=PACKAGED_LENGTH).input_length == PACKAGED_LENGTH


def test_declaration_below_the_receptive_field_raises(data32: Data) -> None:
    # The minimum follows the configured layers, so the failure names it before any build.
    with pytest.raises(ValueError, match="input_length=32 bp is below the architectural minimum 1021 bp"):
        Model("crested", input_length=32)
    with pytest.raises(ValueError, match="input_length=32 bp is below the architectural minimum 1021 bp"):
        Model("crested", data=data32)
    assert Model("dilated_cnn", data=data32, **TINY).input_length == 32  # one dilated layer needs 5 bp


def test_enformer_crop_rule_and_length_conflict_share_one_message(tmp_path: Path) -> None:
    data = _data(tmp_path, "d1000", input_length=1000)
    with pytest.raises(ValueError, match="Invalid geometry for model 'enformer'") as error:
        Model("enformer", data=data, input_length=2000)
    message = str(error.value)
    assert "explicit input_length=2000 conflicts with Data.input_length=1000" in message
    assert "output_bins=896 exceeds input_length // bin_size = 7" in message


# ---------------------------------------------------------------------------
# 3. Heads at declaration (paper case 2)
# ---------------------------------------------------------------------------
def test_checkpoint_with_encoder_head_declares_offline(
    tmp_path: Path, offline: list[MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _forbid_factory(monkeypatch, "regrex.models.alphagenome", "create_alphagenome")
    instantiate = _forbid(monkeypatch, "hydra.utils.instantiate")  # no head component is built either
    data = _data(tmp_path, "mpra400", input_length=400, track_ids=("activity",))

    model = Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", data=data)
    _read_everything(model)

    assert model.config["head"]["pooling"]["n_bins"] == 4
    assert model.config["checkpoint"] == {
        "reference": "alphagenome_all_folds",
        "kind": "config",
        "checkpoint_source": "auto",
    }
    assert (model.input_length, model.bin_size, model.output_bins) == (400, 1, 1)
    assert model.input_length_fixed is False
    assert model.output_geometry == "scalar"
    assert model.target_names == ["activity"]
    assert factory.call_count == 0

    three_bins = {
        "_target_": "regrex.models.readout_head.ScalarReadoutHead",
        "attach": "encoder",
        "pooling": {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": 3},
    }
    with pytest.raises(ValueError, match="FlattenPool"):
        Model("alphagenome", checkpoint="alphagenome_all_folds", head=three_bins, data=data)
    explicit = Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", input_length=400)
    assert explicit.config["head"]["pooling"]["n_bins"] == 4
    assert instantiate.call_count == 0


def _encoder_head(pooling: dict[str, object]) -> dict[str, object]:
    return {"_target_": "regrex.models.readout_head.ScalarReadoutHead", "attach": "encoder", "pooling": pooling}


@pytest.mark.parametrize(
    ("pooling", "message"),
    [
        ({"_target_": "regrex.models.pooling.CenterCropPool", "n_bins": 0}, "CenterCropPool requires n_bins >= 1"),
        (
            {"_target_": "regrex.models.pooling.AdaptiveAvgPoolFlatten", "output_bins": 0},
            "AdaptiveAvgPoolFlatten requires output_bins >= 1",
        ),
        ({"n_bins": 3}, "pooling has no '_target_'"),
    ],
    ids=["center-crop-zero", "adaptive-zero", "no-target"],
)
def test_invalid_pooling_fails_at_declaration_without_building(
    monkeypatch: pytest.MonkeyPatch, pooling: dict[str, object], message: str
) -> None:
    instantiate = _forbid(monkeypatch, "hydra.utils.instantiate")
    with pytest.raises(ValueError, match=message):
        Model("alphagenome", checkpoint="alphagenome_all_folds", head=_encoder_head(pooling), input_length=400)
    assert instantiate.call_count == 0


def test_data_conflicts_and_head_problems_share_one_message(tmp_path: Path) -> None:
    data = _data(tmp_path, "mpra400", input_length=400)
    three_bins = _encoder_head({"_target_": "regrex.models.pooling.FlattenPool", "n_bins": 3})
    with pytest.raises(ValueError) as error:
        Model("alphagenome", checkpoint="alphagenome_all_folds", head=three_bins, data=data, input_length=281)
    assert "explicit input_length=281 conflicts with Data.input_length=400" in str(error.value)
    assert "input_bins (4) must equal n_bins (3)" in str(error.value)


def test_encoder_head_without_data_keeps_auto_unresolved() -> None:
    model = Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra")
    assert model.config["head"]["pooling"]["n_bins"] == "auto"
    with pytest.raises(ValueError, match="input_length is filled from Data"):
        _ = model.input_length


def test_mpra_head_on_borzoi_lists_supported_heads(tmp_path: Path) -> None:
    data = _data(tmp_path, "mpra400", input_length=400)
    with pytest.raises(ValueError, match=r"needs a backbone with an 'encoder' cut point.*supported.*\('borzoi',\)"):
        Model("borzoi", head="mpra", data=data)


def test_head_mapping_needs_target() -> None:
    with pytest.raises(ValueError, match="no '_target_' naming the head class"):
        Model("alphagenome", head={"attach": "encoder"})


# ---------------------------------------------------------------------------
# 4. Annotated external factories inherit constraints; undeclared ones are checked after building
# ---------------------------------------------------------------------------
def test_external_config_for_packaged_factory_inherits_constraints(tmp_path: Path, data32: Data) -> None:
    root = _write_config(
        tmp_path / "lab",
        "model",
        "lab_cnn",
        {"_target_": "regrex.models.dilated_cnn.create_dilated_cnn", "output_bins": 2},
    )
    with pytest.raises(ValueError, match="output_bins=2 must be 1 for a scalar output"):
        Model("lab_cnn", data=data32, config_dirs=[root])


def test_undeclared_factory_skips_prebuild_checks_but_not_postbuild(tmp_path: Path, data32: Data) -> None:
    root = _write_config(
        tmp_path / "lab",
        "model",
        "lab_undeclared",
        {**PACKAGED_DILATED_CNN, **TINY, "_target_": f"{__name__}.undeclared_factory"},
    )
    model = Model("lab_undeclared", data=data32, config_dirs=[root])
    assert model.input_length == 32
    assert model.supported_heads == ()
    with pytest.raises(ValueError, match="declares no ModelConstraints"):
        _ = model.output_geometry
    with pytest.raises(ValueError, match="built model has input_length=16; the declaration requires 32"):
        model._build(seed=0)


def test_non_model_class_is_rejected_as_model_config() -> None:
    with pytest.raises(ValueError, match="ScalarReadoutHead, which is not a BaseModel"):
        Model("scalar_readout_head")


def test_undeclared_factory_result_must_be_a_base_model(tmp_path: Path, data32: Data) -> None:
    root = _write_config(tmp_path / "lab", "model", "lab_linear", {"_target_": f"{__name__}.not_a_model_factory"})
    model = Model("lab_linear", data=data32, config_dirs=[root])
    with pytest.raises(TypeError, match="model config 'lab_linear' built Linear, not a BaseModel"):
        model._build(seed=0)


@pytest.mark.parametrize("config", ["borzoi_pretrained", "lab_undeclared"])
def test_checkpoint_needs_a_declared_architecture_to_check(
    config: str, tmp_path: Path, tiny_checkpoint: Path, data32: Data
) -> None:
    """Without a declared class the loaded checkpoint's architecture could not be checked."""
    root = _write_config(
        tmp_path / "lab",
        "model",
        "lab_undeclared",
        {**PACKAGED_DILATED_CNN, **TINY, "_target_": f"{__name__}.undeclared_factory"},
    )
    with pytest.raises(ValueError, match=rf"Model config '{config}' declares no model class.*checkpoint"):
        Model(config, checkpoint=tiny_checkpoint, config_dirs=[root])
    Model(config, data=data32, config_dirs=[root])  # without a checkpoint it stays usable


def test_data_values_must_be_parameters_of_the_config_target(data32: Data) -> None:
    """A loader-style config whose target takes no target_names cannot be filled from Data."""
    with pytest.raises(TypeError, match=r"'enformer_pretrained' cannot take \['target_names'\]"):
        Model("enformer_pretrained", data=data32)
    with pytest.raises(TypeError, match=r"cannot take \['target_names'\]"):
        Model("enformer_pretrained", target_names=["t0"])
    assert Model("enformer_pretrained").input_length == 196608  # no Data: nothing to inject


def test_preview_reports_configured_target_names_origin(tmp_path: Path) -> None:
    config = {**PACKAGED_DILATED_CNN, **TINY, "target_names": ["a", "b"]}
    root = _write_config(tmp_path / "lab", "model", "lab_named", config)
    preset = Model("lab_named", config_dirs=[root])._preview()["values"]["target_names"]
    explicit = Model("lab_named", target_names=["c"], config_dirs=[root])._preview()["values"]["target_names"]
    assert (preset["value"], preset["source"]) == (["a", "b"], "config")
    assert (explicit["value"], explicit["source"]) == (["c"], "parameter")


# ---------------------------------------------------------------------------
# 5. Checkpoint references: deferred HF errors, local paths and mappings
# ---------------------------------------------------------------------------
def test_repo_id_is_unprobed_until_build_and_keeps_error_type(data32: Data, monkeypatch: pytest.MonkeyPatch) -> None:
    probe = MagicMock(name="model_info")
    monkeypatch.setattr("huggingface_hub.model_info", probe)

    model = Model("dilated_cnn", checkpoint="org/private-model", data=data32)
    preview = model._preview()
    assert preview["checkpoint"]["kind"] == "unprobed"
    assert "resolved at load (D23)" in preview["checkpoint"]["resolution"]
    assert model.input_length_fixed is True
    with pytest.raises(ValueError, match="known after loading"):
        _ = model.input_length
    assert probe.call_count == 0

    error = RepositoryNotFoundError("404 Repository Not Found")
    probe.side_effect = error
    with pytest.raises(RepositoryNotFoundError) as raised:
        model._build(seed=0)
    assert raised.value is error
    note = "\n".join(raised.value.__notes__)
    assert K6_NOTE in note and "'org/private-model'" in note and "huggingface" in note
    assert "HF_TOKEN" in note and "hf auth login" in note and "./org/private-model" in note


@pytest.mark.parametrize(
    "error",
    [
        RepositoryNotFoundError("401 private repo"),
        # A wrapper that downloads through ``transformers`` raises a plain OSError offline.
        OSError("We couldn't connect to 'https://huggingface.co' to load the files"),
    ],
    ids=["hub-error", "plain-oserror"],
)
@pytest.mark.parametrize("named", [True, False], ids=["checkpoint-config", "mapping"])
def test_descriptor_loader_errors_keep_their_type_and_note(
    tmp_path: Path, data32: Data, monkeypatch: pytest.MonkeyPatch, named: bool, error: OSError
) -> None:
    def refused(path: str, **call_kwargs: object) -> BaseModel:
        raise error

    monkeypatch.setattr(checkpoint_utils, "_load_checkpoint_source", refused)
    descriptor = {"_target_": model_zoo._CHECKPOINT_TARGET, "path": "org/private-model"}
    root = _write_config(tmp_path / "lab", "checkpoint", "lab_private", descriptor)
    checkpoint = "lab_private" if named else descriptor
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32, config_dirs=[root])

    with pytest.raises(OSError) as raised:
        model._build(seed=0)
    assert raised.value is error
    note = "\n".join(raised.value.__notes__)
    assert K6_NOTE in note and "HF_TOKEN" in note
    assert ("'lab_private'" if named else "'org/private-model'") in note
    assert "./" not in note  # only a bare repo ID could also spell a local file


class TinyAlphaGenome(torch.nn.Module):
    """A deterministic stand-in for ``alphagenome_pytorch.AlphaGenome`` with the call contract the wrapper uses.

    Each bin's prediction is its per-base counts times ``weight``, so a test can state
    the expected output from the input alone. ``forward`` accepts only the call the
    ``alphagenome_all_folds`` descriptor should produce: the ATAC head at 128 bp in
    experimental (unscaled) prediction space, channels last.
    """

    modality = "atac"
    resolution = 128
    num_tracks = 3

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(NUM_BASES, self.num_tracks))
        self.heads: dict[str, object] = {"atac": object()}

    def forward(
        self,
        dna_sequence: torch.Tensor,
        organism_index: torch.Tensor,
        *,
        resolutions: tuple[int, ...],
        heads: tuple[str, ...],
        channels_last: bool = True,
        return_scaled_predictions: bool = False,
    ) -> dict[str, dict[int, torch.Tensor]]:
        assert heads == (self.modality,), heads
        assert resolutions == (self.resolution,), resolutions
        assert channels_last is True and return_scaled_predictions is False
        batch, length, _ = dna_sequence.shape
        counts = dna_sequence.reshape(batch, length // self.resolution, self.resolution, NUM_BASES).sum(dim=2)
        return {self.modality: {self.resolution: counts @ self.weight}}

    @classmethod
    def from_pretrained(cls, path: str) -> TinyAlphaGenome:
        """Read *path* as ``torch.load`` does, so a missing file raises ``FileNotFoundError``."""
        model = cls()
        model.load_state_dict(torch.load(path, weights_only=True))
        return model


def _local_lightning_descriptor(missing: Path) -> dict[str, Any]:
    return {"_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint", "checkpoint_path": str(missing)}


def _local_alphagenome_descriptor(missing: Path) -> dict[str, Any]:
    return {"_target_": model_zoo._PRETRAINED_TARGET, "model_name": str(missing), "source": "alphagenome"}


def _alphagenome_weights_path_descriptor(missing: Path) -> dict[str, Any]:
    """A Hub repo as ``model_name`` with an explicit local ``weights_path`` the wrapper reads instead."""
    return {
        "_target_": model_zoo._PRETRAINED_TARGET,
        "model_name": "org/alphagenome-weights",
        "source": "alphagenome",
        "weights_path": str(missing),
    }


@pytest.mark.parametrize(
    ("describe", "suffix"),
    [
        (_local_lightning_descriptor, "best.ckpt"),
        (_local_alphagenome_descriptor, "alphagenome.pt"),
        (_alphagenome_weights_path_descriptor, "alphagenome.pt"),
    ],
    ids=["lightning", "alphagenome", "alphagenome-weights-path"],
)
@pytest.mark.parametrize("named", [True, False], ids=["checkpoint-config", "mapping"])
def test_local_descriptor_errors_carry_no_hub_note(
    tmp_path: Path, data32: Data, monkeypatch: pytest.MonkeyPatch, named: bool, describe: Any, suffix: str
) -> None:
    """A descriptor whose loader reads a local file has no Hub to reach."""
    monkeypatch.setattr("regrex.models.alphagenome.AlphaGenome", TinyAlphaGenome)
    missing = tmp_path / "runs" / suffix
    descriptor = describe(missing)
    root = _write_config(tmp_path / "lab", "checkpoint", "lab_local", descriptor)
    checkpoint = "lab_local" if named else descriptor
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32, config_dirs=[root])

    with pytest.raises(FileNotFoundError) as raised:
        model._build(seed=0)
    assert str(missing) in str(raised.value)
    assert not getattr(raised.value, "__notes__", [])


@pytest.mark.parametrize("named", [True, False], ids=["checkpoint-config", "mapping"])
def test_null_alphagenome_weights_path_still_downloads_and_carries_the_note(
    tmp_path: Path, data32: Data, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    """``weights_path: null`` leaves the wrapper downloading, so an offline OSError keeps the note."""
    error = OSError("We couldn't connect to 'https://huggingface.co' to load the files")

    def offline(**kwargs: object) -> str:
        raise error

    monkeypatch.setattr("regrex.models.alphagenome.AlphaGenome", TinyAlphaGenome)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    descriptor = {**_alphagenome_weights_path_descriptor(tmp_path / "unused.pt"), "weights_path": None}
    root = _write_config(tmp_path / "lab", "checkpoint", "lab_null", descriptor)
    checkpoint = "lab_null" if named else descriptor
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32, config_dirs=[root])

    with pytest.raises(OSError) as raised:
        model._build(seed=0)
    assert raised.value is error
    assert K6_NOTE in "\n".join(raised.value.__notes__)


@pytest.mark.parametrize("named", [True, False], ids=["checkpoint-config", "mapping"])
def test_hub_errors_from_any_descriptor_loader_carry_the_note(
    tmp_path: Path, data32: Data, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    """A Hub error is a download failure whichever loader a descriptor names."""
    error = RepositoryNotFoundError("401 private repo")

    def refused(repo_id: str, **kwargs: object) -> BaseModel:
        raise error

    monkeypatch.setattr(checkpoint_utils, "load_hf_checkpoint", refused)
    descriptor = {"_target_": "regrex.models.checkpoint_utils.load_hf_checkpoint", "repo_id": "org/private-model"}
    root = _write_config(tmp_path / "lab", "checkpoint", "lab_hub", descriptor)
    checkpoint = "lab_hub" if named else descriptor
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32, config_dirs=[root])

    with pytest.raises(RepositoryNotFoundError) as raised:
        model._build(seed=0)
    assert raised.value is error
    assert K6_NOTE in "\n".join(raised.value.__notes__)


def test_alphagenome_pretrained_name_predicts_through_the_public_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Model.from_checkpoint("alphagenome-pretrained")`` yields a live module whose predictions follow its weights."""
    torch.manual_seed(0)
    source = TinyAlphaGenome()
    with torch.no_grad():
        source.weight.copy_(torch.arange(NUM_BASES * source.num_tracks, dtype=torch.float32).reshape(NUM_BASES, -1))
    weights = tmp_path / "model_all_folds.safetensors"
    torch.save(source.state_dict(), weights)
    monkeypatch.setattr("regrex.models.alphagenome.AlphaGenome", TinyAlphaGenome)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: str(weights))

    model = Model.from_checkpoint("alphagenome-pretrained")
    module = model.module

    assert isinstance(module, BaseModel)
    assert module.input_length == ALPHAGENOME_DEFAULT_INPUT_LENGTH
    assert module.bin_size == TinyAlphaGenome.resolution
    assert module.output_bins == ALPHAGENOME_DEFAULT_INPUT_LENGTH // TinyAlphaGenome.resolution
    assert not module.training and not module.model.training  # the wrapper, not only the inner model, is in eval mode

    x = torch.randint(0, NUM_BASES, (2, module.input_length))
    predictions = module(x)
    assert predictions.shape == (2, module.output_bins, TinyAlphaGenome.num_tracks)
    counts = torch.nn.functional.one_hot(x.reshape(2, module.output_bins, module.bin_size), NUM_BASES).sum(dim=2)
    expected = counts.float() @ source.weight.detach()
    torch.testing.assert_close(predictions, expected)

    onehot = indices_to_onehot(x).float().requires_grad_(True)
    onehot_predictions = module.forward_onehot(onehot)
    torch.testing.assert_close(onehot_predictions, expected)
    onehot_predictions.sum().backward()
    assert onehot.grad is not None and torch.any(onehot.grad != 0)


def test_local_checkpoint_read_errors_carry_no_hub_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = tmp_path / "best.ckpt"
    local.write_bytes(b"")

    def unreadable(path: Path, *, device: str | None = None) -> BaseModel:
        raise OSError("disk read failed")

    monkeypatch.setattr(ref_module, "load_lightning_checkpoint", unreadable)
    with pytest.raises(OSError, match="disk read failed") as raised:
        Model.from_checkpoint(local)
    assert not getattr(raised.value, "__notes__", [])  # a local file has no Hub to reach


def test_hf_load_errors_carry_the_note(monkeypatch: pytest.MonkeyPatch) -> None:
    error = RepositoryNotFoundError("401 gated")
    monkeypatch.setattr(ref_module, "_load_checkpoint_source", MagicMock(side_effect=error))
    with pytest.raises(RepositoryNotFoundError) as raised:
        ref_module._load_checkpoint_reference(ref_module._CheckpointReference("huggingface", "org/repo"))
    assert raised.value is error and K6_NOTE in "\n".join(error.__notes__)


_DISK_FAILURES = [
    PermissionError(errno.EACCES, "Permission denied", "/cache/models--org--repo"),
    OSError(errno.ENOSPC, "No space left on device", "/cache/blobs/partial"),
]


@pytest.mark.parametrize("error", _DISK_FAILURES, ids=["permission-denied", "disk-full"])
def test_download_disk_failures_carry_no_hub_note(monkeypatch: pytest.MonkeyPatch, error: OSError) -> None:
    """A downloading loader can fail on its own disk; that is not a reachability problem."""
    monkeypatch.setattr(ref_module, "_load_checkpoint_source", MagicMock(side_effect=error))
    with pytest.raises(OSError) as raised:
        ref_module._load_checkpoint_reference(ref_module._CheckpointReference("huggingface", "org/repo"))
    assert raised.value is error
    assert not getattr(error, "__notes__", [])


@pytest.mark.parametrize("error", _DISK_FAILURES, ids=["permission-denied", "disk-full"])
def test_remote_descriptor_disk_failures_carry_no_hub_note(
    tmp_path: Path, data32: Data, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    def refused(path: str, **call_kwargs: object) -> BaseModel:
        raise error

    monkeypatch.setattr(checkpoint_utils, "_load_checkpoint_source", refused)
    descriptor = {"_target_": model_zoo._CHECKPOINT_TARGET, "path": "org/private-model"}
    model = Model("dilated_cnn", checkpoint=descriptor, data=data32)

    with pytest.raises(OSError) as raised:
        model._build(seed=0)
    assert raised.value is error
    assert not getattr(error, "__notes__", [])


def test_explicit_local_paths_must_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="local path: no file at"):
        Model("dilated_cnn", checkpoint="./missing.ckpt")
    with pytest.raises(FileNotFoundError, match="a Path is always local"):
        Model("dilated_cnn", checkpoint=Path("org/repo"))
    with pytest.raises(ValueError, match="checkpoint mapping needs '_target_'"):
        Model("dilated_cnn", checkpoint={"path": "x.ckpt"})


def test_checkpoint_rejects_non_geometry_parameters(tiny_checkpoint: Path) -> None:
    with pytest.raises(TypeError, match=r"accepts only geometry parameters.*\['num_filters'\]"):
        Model("dilated_cnn", checkpoint=tiny_checkpoint, num_filters=8)


# ---------------------------------------------------------------------------
# 6. Materialization: once per declaration, then the exact live module (D40)
# ---------------------------------------------------------------------------
def _states_equal(first: BaseModel, second: BaseModel) -> None:
    torch.testing.assert_close(first.state_dict(), second.state_dict())


def _states_differ(first: BaseModel, second: BaseModel, part: str = "") -> bool:
    return any(
        not torch.equal(value, second.state_dict()[key])
        for key, value in first.state_dict().items()
        if part in key and value.is_floating_point()
    )


def test_separate_declarations_build_separate_modules_and_the_seed_only_initializes(data32: Data) -> None:
    rng_before = torch.random.get_rng_state()
    first = Model("dilated_cnn", data=data32, **TINY)._build(seed=7)
    same = Model("dilated_cnn", data=data32, **TINY)._build(seed=7)
    other = Model("dilated_cnn", data=data32, **TINY)._build(seed=8)

    assert isinstance(first, DilatedCNN) and first is not same
    _states_equal(first, same)
    assert _states_differ(first, other)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_build_does_not_reseed_cuda(data32: Data, monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_seed = MagicMock(name="torch.cuda.manual_seed_all")
    monkeypatch.setattr("torch.cuda.manual_seed_all", cuda_seed)
    Model("dilated_cnn", data=data32, **TINY)._build(seed=7)
    assert cuda_seed.call_count == 0


def test_new_head_initialization_follows_the_seed_and_keeps_checkpoint_weights(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    data = _data(tmp_path, "d32x3", input_length=32, track_ids=("a", "b", "c"))

    def build(seed: int) -> BaseModel:
        return Model("dilated_cnn", checkpoint=tiny_checkpoint, head="dilated_cnn", data=data)._build(seed=seed)

    first, same, other = build(3), build(3), build(4)
    assert first.target_names == ["a", "b", "c"]
    _states_equal(first, same)
    assert _states_differ(first, other, part="output_linear")
    assert not _states_differ(first, other, part="first_conv")


@pytest.fixture()
def bn_checkpoint(tmp_path: Path) -> Path:
    return _save_dilated_cnn(tmp_path / "bn.ckpt", input_length=32, target_names=["t0", "t1"], params=TINY_BN)


def _live_model(kind: str, data: Data, checkpoint: Path) -> Model:
    """Return a Model of *kind* whose module has parameters and persistent buffers, built once."""
    if kind == "config":
        model = Model("dilated_cnn", data=data, **TINY_BN)
    elif kind == "checkpoint-declaration":
        model = Model("dilated_cnn", checkpoint=checkpoint, data=data)
    elif kind == "from_checkpoint":
        return Model.from_checkpoint(checkpoint)
    else:
        torch.manual_seed(0)
        return Model.from_module(_tiny_cnn(["t0", "t1"], TINY_BN))
    model._build(seed=0)
    return model


LIVE_KINDS = ["config", "checkpoint-declaration", "from_checkpoint", "from_module"]


@pytest.mark.parametrize("kind", LIVE_KINDS)
def test_live_weights_and_buffers_survive_another_build_without_reloading(
    kind: str, data32: Data, bn_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _live_model(kind, data32, bn_checkpoint)
    module = model.module
    weight = module.first_conv.weight
    with torch.no_grad():
        weight.add_(1.0)
        module.first_bn.running_mean.fill_(3.0)
    expected = {key: value.clone() for key, value in module.state_dict().items()}
    loads = MagicMock(name="_load_checkpoint_reference", side_effect=AssertionError("reloaded"))
    monkeypatch.setattr("regrex.models._model_declaration._load_checkpoint_reference", loads)
    monkeypatch.setattr("regrex.models._model_state._load_checkpoint_reference", loads)
    instantiate = _forbid(monkeypatch, "hydra.utils.instantiate")
    rng_before = torch.random.get_rng_state()

    again = model._build(seed=123)

    assert again is module and model.module is module and module.first_conv.weight is weight
    torch.testing.assert_close(module.state_dict(), expected)
    assert loads.call_count == instantiate.call_count == 0
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    with pytest.raises(TypeError, match="seed must be an int"):
        model._build(seed="0")  # type: ignore[arg-type]


def test_unbuilt_module_access_has_no_side_effects(data32: Data, offline: list[MagicMock]) -> None:
    model = Model("dilated_cnn", data=data32, **TINY)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="declaration with no live module"):
            _ = model.module
    assert model._preview()["live"] is False
    assert isinstance(model._build(seed=0), DilatedCNN)


def test_failed_build_leaves_the_declaration_unbuilt(tiny_checkpoint: Path, tmp_path: Path) -> None:
    data = _data(tmp_path, "other-tracks", input_length=32, track_ids=("t1", "t0"))
    model = Model("dilated_cnn", checkpoint=tiny_checkpoint, data=data)
    for _ in range(2):
        with pytest.raises(ValueError, match="identical target names in the same order"):
            model._build(seed=0)
    with pytest.raises(RuntimeError, match="no live module"):
        _ = model.module


def test_materialized_declaration_reports_module_values(tiny_checkpoint: Path, data32: Data) -> None:
    model = Model("dilated_cnn", checkpoint=tiny_checkpoint, data=data32)
    with pytest.raises(ValueError, match="known after loading"):
        _ = model.output_bins
    model._build(seed=0)

    preview = model._preview()
    assert preview["origin"] == "declaration" and preview["live"] is True
    assert preview["values"]["output_bins"] == {"value": 1, "source": "module", "reason": None}
    assert preview["values"]["output_geometry"] == {"value": "scalar", "source": "constraints", "reason": None}
    assert (model.input_length, model.target_names) == (32, ["t0", "t1"])
    assert model.config["checkpoint"]["kind"] == "local"


# ---------------------------------------------------------------------------
# 7-8. Post-head checkpoint checks: length, architecture and tracks
# ---------------------------------------------------------------------------
def test_saved_length_conflicting_with_data_names_both(tmp_path: Path) -> None:
    checkpoint = _save_dilated_cnn(tmp_path / "long.ckpt", input_length=2114, target_names=["t0", "t1"])
    data = _data(tmp_path, "d1000", input_length=1000)
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data)
    with pytest.raises(
        ValueError, match="dilated_cnn checkpoint fixes input_length=2114; Data.input_length is 1000"
    ) as error:
        model._build(seed=0)
    assert "adapting a checkpoint to a new length is not supported yet" in str(error.value)


def test_checkpoint_for_another_architecture_raises(tiny_checkpoint: Path, data32: Data) -> None:
    with pytest.raises(ValueError, match="another architecture.*builds EnformerWrapper.*holds DilatedCNN"):
        Model("enformer", checkpoint=tiny_checkpoint, data=data32)._build(seed=0)


def test_checkpoint_without_head_requires_identical_tracks(tiny_checkpoint: Path, tmp_path: Path) -> None:
    data = _data(tmp_path, "other-tracks", input_length=32, track_ids=("t1", "t0"))
    with pytest.raises(ValueError, match="identical target names in the same order"):
        Model("dilated_cnn", checkpoint=tiny_checkpoint, data=data)._build(seed=0)


def test_encoder_head_takes_data_length_after_attachment(tmp_path: Path) -> None:
    root = _write_config(tmp_path / "lab", "model", "tiny_encoder", {"_target_": f"{__name__}.create_tiny_encoder"})
    saved = {"_target_": f"{__name__}.load_tiny_encoder", "input_length": 64}
    data = _data(tmp_path, "d40", input_length=40, track_ids=("activity",))

    model = Model("tiny_encoder", checkpoint=saved, head="mpra", data=data, config_dirs=[root])
    assert model.config["head"]["pooling"]["n_bins"] == 5
    module = model._build(seed=0)
    assert (module.input_length, module.output_bins, module.target_names) == (40, 1, ["activity"])
    output = module(torch.zeros(2, 40, dtype=torch.long))
    assert output.shape == (2, 1, 1)

    with pytest.raises(ValueError, match="tiny_encoder checkpoint fixes input_length=64; Data.input_length is 40"):
        Model("tiny_encoder", checkpoint=saved, data=data, config_dirs=[root])._build(seed=0)


# ---------------------------------------------------------------------------
# 9. One species
# ---------------------------------------------------------------------------
def test_multi_species_data_raises_the_species_error(tmp_path: Path) -> None:
    path = tmp_path / "multi.zarr"
    make_store(path, species="human", input_length=PACKAGED_LENGTH, track_ids=("t0",))
    make_store(path, species="mouse", input_length=PACKAGED_LENGTH, track_ids=("m0",), seed=1)
    with pytest.raises(ValueError, match=r"Model supports one species for now.*data.select\(species='human'\)"):
        Model("crested", data=Data(path))
    assert Model("crested", data=Data(path).select(species="mouse")).target_names == ["m0"]


# ---------------------------------------------------------------------------
# 10. Captured config context survives later default changes
# ---------------------------------------------------------------------------
def test_captured_directories_survive_default_changes(tmp_path: Path, tiny_checkpoint: Path, data32: Data) -> None:
    lab_a = _write_config(
        tmp_path / "a",
        "model",
        "lab_cnn",
        {**PACKAGED_DILATED_CNN, **TINY},
    )
    _write_config(
        lab_a,
        "checkpoint",
        "lab_ckpt",
        {
            "_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint",
            "checkpoint_path": str(tiny_checkpoint),
        },
    )
    lab_b = _write_config(
        tmp_path / "b",
        "model",
        "lab_cnn",
        {**yaml.safe_load((lab_a / "model" / "lab_cnn.yaml").read_text()), "first_conv_filters": 8},
    )

    set_config_dirs([lab_a])
    model = Model("lab_cnn", data=data32)
    from_checkpoint = Model("dilated_cnn", checkpoint="lab_ckpt", data=data32)
    set_config_dirs([lab_b])

    built = model._build(seed=0)
    assert built.first_conv.out_channels == 4
    assert from_checkpoint.config["checkpoint"] == {
        "reference": "lab_ckpt",
        "kind": "config",
        "checkpoint_source": "auto",
    }
    _states_equal(
        from_checkpoint._build(seed=0),
        ref_module._load_checkpoint_reference(ref_module._CheckpointReference("local", str(tiny_checkpoint))),
    )
    assert Model("lab_cnn", data=data32).config["model"]["first_conv_filters"] == 8


# ---------------------------------------------------------------------------
# 11. Explicit checkpoint loading
# ---------------------------------------------------------------------------
def test_from_checkpoint_loads_distinct_models_with_saved_weights(
    bn_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = _forbid(monkeypatch, "huggingface_hub.model_info")
    first, second = Model.from_checkpoint(bn_checkpoint), Model.from_checkpoint(str(bn_checkpoint))

    assert first is not second and first.module is not second.module
    _states_equal(first.module, second.module)
    assert isinstance(first.module, DilatedCNN)
    assert first.config == {
        "model": None,
        "checkpoint": {"reference": str(bn_checkpoint), "kind": "local", "checkpoint_source": "auto"},
        "head": None,
        "output_tracks": None,
    }
    assert first.training_config is None and first.provenance is None
    assert (first.input_length, first.output_bins, first.target_names) == (32, 1, ["t0", "t1"])
    assert first.input_length_fixed is True and first.output_geometry == "scalar"
    preview = first._preview()
    assert preview["origin"] == "checkpoint" and preview["live"] is True
    assert preview["values"]["input_length"] == {"value": 32, "source": "module", "reason": None}
    assert probe.call_count == 0


def test_from_checkpoint_local_source_never_probes(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = _forbid(monkeypatch, "huggingface_hub.model_info")
    monkeypatch.chdir(tmp_path)

    model = Model.from_checkpoint("tiny.ckpt", checkpoint_source="local")
    assert model.config["checkpoint"] == {
        "reference": str(tiny_checkpoint),
        "kind": "local",
        "checkpoint_source": "local",
    }
    declared = Model("dilated_cnn", checkpoint="tiny.ckpt", checkpoint_source="local")
    assert declared.config["checkpoint"]["kind"] == "local"
    _states_equal(declared._build(seed=0), model.module)
    assert probe.call_count == 0


def test_from_checkpoint_errors_propagate_without_fallback(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="checkpoint_source='zoo' but 'tiny.ckpt' is not a model zoo name"):
        Model.from_checkpoint("tiny.ckpt", checkpoint_source="zoo")
    with pytest.raises(ValueError, match="cannot apply to a Path"):
        Model.from_checkpoint(tiny_checkpoint, checkpoint_source="huggingface")
    with pytest.raises(ValueError, match="Unknown checkpoint_source 'disk'"):
        Model.from_checkpoint(tiny_checkpoint, checkpoint_source="disk")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a str or Path"):
        Model.from_checkpoint(1)  # type: ignore[arg-type]

    corrupt = tmp_path / "corrupt.ckpt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(Exception) as raised:
        Model.from_checkpoint(corrupt)
    assert not isinstance(raised.value, (FileNotFoundError, ValueError))

    error = RepositoryNotFoundError("404 Repository Not Found")
    monkeypatch.setattr("huggingface_hub.model_info", MagicMock(side_effect=error))
    (tmp_path / "org").mkdir()
    (tmp_path / "org" / "repo").write_bytes(tiny_checkpoint.read_bytes())
    with pytest.raises(RepositoryNotFoundError) as probed:
        Model.from_checkpoint("org/repo")  # a same-named local file is never the fallback
    assert probed.value is error


# ---------------------------------------------------------------------------
# 12. Borrowed modules
# ---------------------------------------------------------------------------
def test_from_module_borrows_without_changing_the_module(data32: Data) -> None:
    torch.manual_seed(0)
    module = _tiny_cnn(["t0", "t1"], TINY_BN).double()
    module.train()
    weight = module.first_conv.weight
    module.first_bn.weight.requires_grad_(False)
    weight.grad = torch.ones_like(weight)
    grad = weight.grad
    before = {key: value.clone() for key, value in module.state_dict().items()}
    rng_before = torch.random.get_rng_state()

    model = Model.from_module(module)
    _read_everything_live(model)
    assert model._build(seed=5) is module and model.module is module

    assert module.training is True and module.first_conv.weight is weight and weight.grad is grad
    assert weight.dtype == torch.float64 and weight.device.type == "cpu"
    assert module.first_bn.weight.requires_grad is False and weight.requires_grad is True
    torch.testing.assert_close(module.state_dict(), before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert model.supported_heads == ("dilated_cnn", "dilated_cnn_logits")
    assert model._preview()["config"] is None and model._preview()["origin"] == "module"
    with pytest.raises(ValueError, match="borrows a live module and has no config"):
        _ = model.config

    onehot = indices_to_onehot(torch.zeros(1, 32, dtype=torch.long)).double().requires_grad_(True)
    model.module.forward_onehot(onehot).sum().backward()
    assert onehot.grad is not None and onehot.grad.abs().sum() > 0


def _read_everything_live(model: Model) -> None:
    for name in ("input_length", "bin_size", "output_bins", "target_names", "output_geometry"):
        getattr(model, name)
    assert model.training_config is None and model.provenance is None
    _ = model.input_length_fixed, model.supported_heads
    model._preview()


def test_from_module_rejects_a_non_base_model() -> None:
    with pytest.raises(TypeError, match="needs a BaseModel, got Linear"):
        Model.from_module(torch.nn.Linear(1, 1))  # type: ignore[arg-type]


@pytest.mark.parametrize("origin", ["module", "checkpoint", "declaration"])
@pytest.mark.parametrize(
    ("head", "geometry"), [("dilated_cnn", "scalar"), ("generic", "profile"), ("encoder", "scalar")]
)
def test_live_adapters_use_attached_output_geometry(tmp_path: Path, origin: str, head: str, geometry: str) -> None:
    input_length = 32 if head == "dilated_cnn" else 64
    if head == "dilated_cnn":
        pretrained = {"_target_": f"{__name__}._tiny_cnn", "target_names": ["original"]}
        head_config = {"_target_": "regrex.models.head_adapters.DilatedCNNAdapter"}
    else:
        pretrained = {"_target_": f"{__name__}.load_tiny_encoder", "input_length": input_length}
        head_config = (
            _encoder_head({"_target_": "regrex.models.pooling.MeanPool"})
            if head == "encoder"
            else {"_target_": "regrex.models.head_adapters.GenericHeadAdapter", "head_attr_name": "head"}
        )
    torch.manual_seed(0)
    finetuned = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=["t0", "t1"],
        input_length=input_length,
        model_config={},
        finetuning_config={"pretrained_model": pretrained, "adapter": head_config},
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    if origin == "module":
        model = Model.from_module(finetuned.model)
        assert model.module is finetuned.model
    else:
        checkpoint = tmp_path / "finetuned.ckpt"
        torch.save({"hyper_parameters": dict(finetuned.hparams), "state_dict": finetuned.state_dict()}, checkpoint)
        if origin == "checkpoint":
            model = Model.from_checkpoint(checkpoint)
        else:
            root = _write_config(
                tmp_path / "lab", "model", "tiny_encoder", {"_target_": f"{__name__}.create_tiny_encoder"}
            )
            backbone = "dilated_cnn" if head == "dilated_cnn" else "tiny_encoder"
            model = Model(backbone, checkpoint=checkpoint, config_dirs=[root])
            assert model.output_geometry == ("scalar" if head == "dilated_cnn" else "profile")
            model._build(seed=0)
        _states_equal(model.module, finetuned.model)

    assert model.output_geometry == geometry
    assert model._preview()["values"]["output_geometry"] == {
        "value": geometry,
        "source": "module" if head == "encoder" else "constraints",
        "reason": None,
    }
    model.module.eval()
    with torch.no_grad():
        prediction = model.module(torch.zeros(2, input_length, dtype=torch.long))
    assert prediction.shape == (2, 1 if geometry == "scalar" else 8, 2)


# ---------------------------------------------------------------------------
# 13. checkpoint_source on declarations
# ---------------------------------------------------------------------------
def test_declared_huggingface_source_is_offline_until_build_and_never_falls_back(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = MagicMock(name="model_info", side_effect=RepositoryNotFoundError("404"))
    monkeypatch.setattr("huggingface_hub.model_info", probe)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "org").mkdir()
    (tmp_path / "org" / "repo").write_bytes(tiny_checkpoint.read_bytes())

    model = Model("dilated_cnn", checkpoint="org/repo", checkpoint_source="huggingface")
    assert model.config["checkpoint"] == {
        "reference": "org/repo",
        "kind": "huggingface",
        "checkpoint_source": "huggingface",
    }
    assert probe.call_count == 0
    with pytest.raises(RepositoryNotFoundError):
        model._build(seed=0)
    assert probe.call_count == 1


def test_incompatible_checkpoint_sources_raise(tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tiny_checkpoint.parent)
    descriptor = {"_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint", "checkpoint_path": "x"}
    with pytest.raises(ValueError, match="cannot apply to a checkpoint mapping"):
        Model("dilated_cnn", checkpoint=descriptor, checkpoint_source="local")
    with pytest.raises(ValueError, match="cannot apply to a Path"):
        Model("dilated_cnn", checkpoint=tiny_checkpoint, checkpoint_source="s3")
    with pytest.raises(ValueError, match="checkpoint_source='s3' but 'tiny.ckpt' is not an s3:// URI"):
        Model("dilated_cnn", checkpoint="tiny.ckpt", checkpoint_source="s3")
    with pytest.raises(ValueError, match="Unknown checkpoint_source"):
        Model("dilated_cnn", checkpoint="tiny.ckpt", checkpoint_source="disk")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="no checkpoint was given"):
        Model("dilated_cnn", checkpoint_source="local")
    assert Model("dilated_cnn", checkpoint=tiny_checkpoint, checkpoint_source="local").config["checkpoint"] == {
        "reference": str(tiny_checkpoint),
        "kind": "local",
        "checkpoint_source": "local",
    }


# ---------------------------------------------------------------------------
# 14. Replayability of the current weights
# ---------------------------------------------------------------------------
def test_unbuilt_and_unchanged_models_replay(data32: Data, bn_checkpoint: Path) -> None:
    declared = Model("dilated_cnn", data=data32, **TINY_BN)
    unbuilt = declared._state.replay()
    assert unbuilt.reason is None and unbuilt.recipe == {
        "origin": "declaration",
        "config": declared.config,
        "seed": None,
    }
    declared._build(seed=4)
    assert declared._state.replay().recipe == {"origin": "declaration", "config": declared.config, "seed": 4}

    loaded = Model.from_checkpoint(bn_checkpoint)
    loaded.module.to(torch.float32).eval()  # moving or switching mode does not change the weights
    assert loaded._state.replay().recipe == {"origin": "checkpoint", "config": loaded.config, "seed": None}


@pytest.mark.parametrize("kind", ["config", "checkpoint-declaration", "from_checkpoint"])
@pytest.mark.parametrize("edit", ["parameter-data", "buffer", "replaced-parameter"])
def test_edited_weights_or_buffers_do_not_replay(kind: str, edit: str, data32: Data, bn_checkpoint: Path) -> None:
    model = _live_model(kind, data32, bn_checkpoint)
    module = model.module
    original = module.first_conv.weight.detach().clone()
    if edit == "parameter-data":
        module.first_conv.weight.data[0, 0, 0] += 1.0  # bypasses autograd version counters
        name = "first_conv.weight"
    elif edit == "buffer":
        module.first_bn.num_batches_tracked += 1
        name = "first_bn.num_batches_tracked"
    else:
        module.first_conv.weight = torch.nn.Parameter(original + 1.0)
        name = "first_conv.weight"

    replay = model._state.replay()
    assert replay.recipe is None and name in cast(str, replay.reason)
    assert "Save the current weights as a checkpoint" in cast(str, replay.reason)
    assert model.config  # introspection still succeeds; it is not an exportability check
    assert model._state.replay().recipe is None  # the check neither resets nor saves anything


def test_restored_weights_replay_again(data32: Data) -> None:
    model = _live_model("config", data32, Path("unused"))
    weight = model.module.first_conv.weight
    original = weight.detach().clone()
    with torch.no_grad():
        weight.add_(1.0)
    assert model._state.replay().recipe is None
    with torch.no_grad():
        weight.copy_(original)
    assert model._state.replay().recipe is not None


def test_borrowed_modules_never_replay() -> None:
    model = Model.from_module(_tiny_cnn(["t0"]))
    replay = model._state.replay()
    assert replay.recipe is None and "borrows an unpersisted live module" in cast(str, replay.reason)
