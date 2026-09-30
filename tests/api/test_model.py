"""Public Model declarations: offline preview, geometry fill, path checks and seeded per-run builds."""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from huggingface_hub.errors import RepositoryNotFoundError

import regrex.api._config_context as config_context
from regrex import Data, Model, set_config_dirs
from regrex.models import _checkpoint_reference as ref_module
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


def _save_dilated_cnn(path: Path, *, input_length: int, target_names: list[str], seed: int = 0) -> Path:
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
            "first_conv_activation": {"_target_": "torch.nn.GELU"},
            "first_conv_pool": None,
            "filter_size": 3,
            "activation": {"_target_": "torch.nn.ReLU"},
            "normalization": None,
            "dense_bias": True,
            **TINY,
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
    data32: Data, offline: list[MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _forbid_factory(monkeypatch, "regrex.models.dilated_cnn", "create_dilated_cnn")
    instantiate = _forbid(monkeypatch, "hydra.utils.instantiate")

    model = Model("crested", data=data32)
    _read_everything(model)

    assert (model.input_length, model.bin_size, model.output_bins) == (32, 1, 1)
    assert model.output_geometry == "scalar"
    assert model.input_length_fixed is False
    assert model.target_names == ["t0", "t1"]
    assert model.supported_heads == ("dilated_cnn", "dilated_cnn_logits")
    config = model.config
    assert set(config) == {"model", "checkpoint", "head"}
    assert config["checkpoint"] is None and config["head"] is None
    assert config["model"]["input_length"] == 32
    assert config["model"]["target_names"] == ["t0", "t1"]
    assert model._preview()["values"]["input_length"] == {"value": 32, "source": "data", "reason": None}
    with pytest.raises(RuntimeError, match="declaration with no live module"):
        _ = model.module
    assert factory.call_count == instantiate.call_count == 0


def test_config_is_a_copy(data32: Data) -> None:
    model = Model("crested", data=data32)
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


def test_omission_and_meaningful_nulls_keep_their_contracts(data32: Data) -> None:
    assert Model("crested").input_length == 2114  # omitted: the configured default
    model = Model("crested", data=data32, checkpoint=None, head=None)  # None: no checkpoint, no head
    assert model.config["checkpoint"] is None and model.config["head"] is None
    assert model.input_length == 32
    with pytest.raises(ValueError, match="explicit input_length=2114 conflicts"):  # a real value error stays one
        Model("crested", data=data32, input_length=2114)


# ---------------------------------------------------------------------------
# 2. Data/explicit length conflicts and one combined constraint message
# ---------------------------------------------------------------------------
def test_explicit_length_conflicting_with_data_raises(data32: Data) -> None:
    with pytest.raises(ValueError, match="explicit input_length=2114 conflicts with Data.input_length=32"):
        Model("crested", data=data32, input_length=2114)
    assert Model("crested", data=data32, input_length=32).input_length == 32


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
    assert model.config["checkpoint"] == {"reference": "alphagenome_all_folds", "kind": "config"}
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


def failing_loader(**params: object) -> BaseModel:
    """A checkpoint loader whose download is refused."""
    raise RepositoryNotFoundError("401 private repo")


@pytest.mark.parametrize("named", [True, False], ids=["checkpoint-config", "mapping"])
def test_descriptor_loader_errors_keep_their_type_and_note(tmp_path: Path, data32: Data, named: bool) -> None:
    descriptor = {"_target_": f"{__name__}.failing_loader", "path": "org/private-model"}
    root = _write_config(tmp_path / "lab", "checkpoint", "lab_private", descriptor)
    checkpoint = "lab_private" if named else descriptor
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32, config_dirs=[root])

    with pytest.raises(RepositoryNotFoundError) as raised:
        model._build(seed=0)
    note = "\n".join(raised.value.__notes__)
    assert K6_NOTE in note and "HF_TOKEN" in note
    assert ("'lab_private'" if named else "'org/private-model'") in note


def test_hf_load_errors_carry_the_note(monkeypatch: pytest.MonkeyPatch) -> None:
    error = RepositoryNotFoundError("401 gated")
    monkeypatch.setattr(ref_module, "_load_checkpoint_source", MagicMock(side_effect=error))
    with pytest.raises(RepositoryNotFoundError) as raised:
        ref_module._load_checkpoint_reference(ref_module._CheckpointReference("huggingface", "org/repo"))
    assert raised.value is error and K6_NOTE in "\n".join(error.__notes__)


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
# 6. Fresh builds: distinct checkpoint modules, seeded initialization
# ---------------------------------------------------------------------------
def _states_equal(first: BaseModel, second: BaseModel) -> None:
    torch.testing.assert_close(first.state_dict(), second.state_dict())


def _states_differ(first: BaseModel, second: BaseModel, part: str = "") -> bool:
    return any(
        not torch.equal(value, second.state_dict()[key])
        for key, value in first.state_dict().items()
        if part in key and value.is_floating_point()
    )


@pytest.mark.parametrize("as_mapping", [False, True], ids=["path", "mapping"])
def test_checkpoint_builds_are_distinct_modules_with_equal_state(
    tiny_checkpoint: Path, data32: Data, as_mapping: bool
) -> None:
    checkpoint = (
        {
            "_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint",
            "checkpoint_path": str(tiny_checkpoint),
        }
        if as_mapping
        else tiny_checkpoint
    )
    model = Model("dilated_cnn", checkpoint=checkpoint, data=data32)
    first, second = model._build(seed=0), model._build(seed=1)

    assert first is not second
    _states_equal(first, second)
    with torch.no_grad():
        next(first.parameters()).add_(1.0)
    assert _states_differ(first, second)
    _states_equal(second, model._build(seed=2))


def test_configured_initialization_follows_the_run_seed(data32: Data) -> None:
    model = Model("dilated_cnn", data=data32, **TINY)
    rng_before = torch.random.get_rng_state()
    first, same, other = model._build(seed=7), model._build(seed=7), model._build(seed=8)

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
    model = Model("dilated_cnn", checkpoint=tiny_checkpoint, head="dilated_cnn", data=data)
    first, same, other = model._build(seed=3), model._build(seed=3), model._build(seed=4)

    assert first.target_names == ["a", "b", "c"]
    _states_equal(first, same)
    assert _states_differ(first, other, part="output_linear")
    assert not _states_differ(first, other, part="first_conv")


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
    make_store(path, species="human", track_ids=("t0",))
    make_store(path, species="mouse", track_ids=("m0",), seed=1)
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
    assert from_checkpoint.config["checkpoint"] == {"reference": "lab_ckpt", "kind": "config"}
    _states_equal(
        from_checkpoint._build(seed=0),
        ref_module._load_checkpoint_reference(ref_module._CheckpointReference("local", str(tiny_checkpoint))),
    )
    assert Model("lab_cnn", data=data32).config["model"]["first_conv_filters"] == 8
