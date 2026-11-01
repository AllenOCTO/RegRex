"""Model output adaptation: select learned outputs by identity, or replace the head, over a DilatedCNN checkpoint."""

from __future__ import annotations

import copy
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from regrex import Model
from regrex.models import _model_declaration as declaration_module
from regrex.models.base import BaseModel
from regrex.models.dilated_cnn import DilatedCNN, create_dilated_cnn
from regrex.models.head_adapters import DilatedCNNAdapter, GenericHeadAdapter
from regrex.models.head_builder import select_outputs
from regrex.models.lightning_module import BaseLightningModule
from regrex.utils.sequence_encoding import indices_to_onehot
from tests.api.test_model import (
    ARCHITECTURE,
    TINY,
    _data,
    _restore_config_defaults,  # noqa: F401  (autouse fixture shared with the Model tests)
    _states_differ,
    _states_equal,
    offline,  # noqa: F401  (fixture)
)

NAMES = ["A", "B", "C"]
SOFTPLUS = {"_target_": "torch.nn.Softplus"}
LENGTH = 32


def _distinct_output_rows(module: BaseModel) -> None:
    """Give each output row and bias a value no other row shares, so a wrong row is visible."""
    linear = module.output_linear  # type: ignore[attr-defined]
    with torch.no_grad():
        for row in range(linear.out_features):
            linear.weight[row] = (row + 1) * torch.linspace(-1.0, 1.0, linear.in_features)
            if linear.bias is not None:
                linear.bias[row] = 10.0 * (row + 1)


def _save(module: BaseLightningModule, path: Path) -> Path:
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return path


def _lightning(target_names: list[str], **kwargs: Any) -> BaseLightningModule:
    return BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=target_names,
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        **kwargs,
    )


def _save_bare(
    path: Path, target_names: list[str] = NAMES, activation: dict | None = SOFTPLUS, dense_bias: bool = True
) -> Path:
    """Save a bare DilatedCNN checkpoint whose outputs are labelled *target_names* (Softplus by default)."""
    torch.manual_seed(0)
    module = _lightning(
        target_names,
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": LENGTH,
            "output_bins": 1,
            **{**ARCHITECTURE, "dense_bias": dense_bias},
            **{**TINY, "output_activation": activation},
        },
    )
    _distinct_output_rows(module.model)
    return _save(module, path)


def _save_headed(path: Path, source: Path, target_names: list[str] = NAMES) -> Path:
    """Save a finetuning checkpoint: a DilatedCNNAdapter (raw logits) over the *source* checkpoint."""
    torch.manual_seed(1)
    module = _lightning(
        target_names,
        model_config={},
        finetuning_config={
            "pretrained_model": {
                "_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint",
                "checkpoint_path": str(source),
            },
            "adapter": {
                "_target_": "regrex.models.head_adapters.DilatedCNNAdapter",
                "disable_output_activation": True,
            },
        },
    )
    _distinct_output_rows(module.model.base_model)
    return _save(module, path)


@pytest.fixture()
def bare(tmp_path: Path) -> Path:
    return _save_bare(tmp_path / "bare.ckpt")


@pytest.fixture()
def headed(tmp_path: Path, bare: Path) -> Path:
    return _save_headed(tmp_path / "headed.ckpt", bare)


@pytest.fixture()
def unbiased(tmp_path: Path) -> Path:
    return _save_bare(tmp_path / "unbiased.ckpt", dense_bias=False)


@pytest.fixture(params=["bare", "headed"])
def checkpoint(request: pytest.FixtureRequest) -> Path:
    return request.getfixturevalue(request.param)


def _sequences(batch: int = 4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    return torch.randint(0, 4, (batch, LENGTH), generator=generator)


def _original(path: Path) -> BaseModel:
    return Model.from_checkpoint(path).module.eval()


def _selected(path: Path, names: list[str], seed: int = 0) -> BaseModel:
    return Model("dilated_cnn", checkpoint=path, output_tracks=names)._build(seed=seed).eval()


# ---------------------------------------------------------------------------
# 1-2. Selection copies the rows of the named outputs, in the requested order
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("names", [["C", "A"], *map(list, itertools.permutations(NAMES)), ["B"], ["C", "B"]])
def test_selection_copies_the_named_rows_in_the_requested_order(checkpoint: Path, names: list[str]) -> None:
    original, adapted = _original(checkpoint), _selected(checkpoint, names)
    rows = [NAMES.index(name) for name in names]

    assert adapted.target_names == names
    full = original.output_linear if isinstance(original, DilatedCNN) else original.base_model.output_linear
    kept = adapted.base_model.output_linear
    torch.testing.assert_close(kept.weight, full.weight[rows])
    torch.testing.assert_close(kept.bias, full.bias[rows])
    x = _sequences()
    with torch.no_grad():
        torch.testing.assert_close(adapted(x), original(x)[:, :, rows])
        onehot = indices_to_onehot(x)
        torch.testing.assert_close(adapted.forward_onehot(onehot), original.forward_onehot(onehot)[:, :, rows])


def test_selection_keeps_the_backbone_and_the_checkpoints_output_activation(bare: Path, headed: Path) -> None:
    original, from_bare = _original(bare), _selected(bare, ["C", "A"])
    assert isinstance(from_bare.base_model.output_activation, torch.nn.Softplus)  # kept, not replaced
    assert not _states_differ(original, from_bare.base_model, part="dil_layers") and not _states_differ(
        original, from_bare.base_model, part="first_conv"
    )
    from_headed = _selected(headed, ["C", "A"])
    assert isinstance(from_headed.base_model.output_activation, torch.nn.Identity)  # the headed checkpoint's logits
    assert not isinstance(from_headed.base_model, DilatedCNNAdapter)  # adapters never nest
    assert isinstance(from_headed, DilatedCNNAdapter)


def test_selection_is_not_inferred_from_equal_dimensions(bare: Path) -> None:
    """Two outputs requested: the rows come from the names, not from the first two rows."""
    adapted = _selected(bare, ["B", "C"])
    original = _original(bare)
    assert not torch.equal(adapted.base_model.output_linear.weight, original.output_linear.weight[:2])


@pytest.mark.parametrize("activation", [None, {"_target_": "torch.nn.Sigmoid"}])
def test_elementwise_activations_keep_the_selected_outputs(tmp_path: Path, activation: dict | None) -> None:
    source = _save_bare(tmp_path / "act.ckpt", activation=activation)
    x = _sequences()
    with torch.no_grad():
        torch.testing.assert_close(_selected(source, ["C", "A"])(x), _original(source)(x)[:, :, [2, 0]])


@pytest.mark.parametrize(
    "activation",
    [
        {"_target_": "torch.nn.Softmax", "dim": -1},
        {"_target_": "torch.nn.LogSoftmax", "dim": -1},
        {"_target_": "torch.nn.PReLU", "num_parameters": 3},
    ],
    ids=["softmax", "log-softmax", "per-output-prelu"],
)
def test_activations_that_couple_or_index_outputs_are_rejected(tmp_path: Path, activation: dict) -> None:
    """Selecting B under softmax would renormalize it to 1: the learned output would silently change."""
    source = _save_bare(tmp_path / "coupled.ckpt", activation=activation)
    with pytest.raises(ValueError, match=r"may combine outputs.*dilated_cnn_logits"):
        Model("dilated_cnn", checkpoint=source, output_tracks=["B"])._build(seed=0)

    loaded = _original(source)
    readout = loaded.output_linear
    with pytest.raises(ValueError, match="may combine outputs"):
        select_outputs(loaded, ["C", "A"])
    assert loaded.output_linear is readout and readout.out_features == 3  # rejected before any change


def test_selection_leaves_source_checkpoint_and_global_rng_alone(bare: Path) -> None:
    before = bare.read_bytes()
    state = torch.get_rng_state()
    _selected(bare, ["C", "A"])
    assert torch.equal(state, torch.get_rng_state())
    assert bare.read_bytes() == before


def test_selection_is_independent_of_the_construction_seed(bare: Path) -> None:
    _states_equal(_selected(bare, ["C", "A"], seed=1), _selected(bare, ["C", "A"], seed=2))


# ---------------------------------------------------------------------------
# 2. Unsupported inputs fail clearly instead of slicing whatever has the right size
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("names", "message"),
    [(["A", "Z"], r"\['Z'\] are not outputs of the checkpoint"), (["Z"], r"\['Z'\] are not outputs")],
)
def test_unknown_labels_fail_at_load(bare: Path, names: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Model("dilated_cnn", checkpoint=bare, output_tracks=names)._build(seed=0)


def test_duplicate_saved_labels_make_rows_ambiguous(tmp_path: Path) -> None:
    saved = _save_bare(tmp_path / "dup.ckpt", target_names=["A", "A", "C"])
    with pytest.raises(ValueError, match=r"track names repeat \['A'\]"):
        Model("dilated_cnn", checkpoint=saved, output_tracks=["C"])._build(seed=0)


def test_adapter_without_saved_names_cannot_be_selected() -> None:
    torch.manual_seed(0)
    adapter = DilatedCNNAdapter(
        create_dilated_cnn(NAMES, input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY), 3
    )
    with pytest.raises(ValueError, match="stores no track names"):
        select_outputs(adapter, ["track_0"])


def test_nonlinear_or_foreign_models_are_rejected() -> None:
    cnn = create_dilated_cnn(NAMES, input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY)
    mlp = DilatedCNNAdapter(
        cnn,
        2,
        head_factory=lambda features, tracks: torch.nn.Sequential(
            torch.nn.Linear(features, 8), torch.nn.ReLU(), torch.nn.Linear(8, tracks)
        ),
    )
    mlp.target_names = ["x", "y"]
    with pytest.raises(ValueError, match="not a plain nn.Linear"):
        select_outputs(mlp, ["x"])
    generic = GenericHeadAdapter(
        create_dilated_cnn(NAMES, input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY), 3, "output_linear"
    )
    generic.target_names = NAMES
    for foreign in (generic, torch.nn.Identity()):  # an ambiguous wrapper or another architecture
        with pytest.raises(ValueError, match="only a DilatedCNN or a DilatedCNNAdapter over one"):
            select_outputs(foreign, ["A"])  # type: ignore[arg-type]


def test_other_architectures_fail_at_declaration() -> None:
    with pytest.raises(ValueError, match="supported for DilatedCNN checkpoints only"):
        Model("alphagenome", checkpoint="alphagenome_all_folds", output_tracks=["a"])


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"output_tracks": []}, ValueError, "is empty"),
        ({"output_tracks": {"A", "B"}}, TypeError, "ordered list"),
        ({"output_tracks": "AB"}, TypeError, "ordered list"),
        ({"output_tracks": ["A", 1]}, TypeError, "non-empty strings"),
        ({"output_tracks": ["A", "A"]}, ValueError, r"distinct; repeated: \['A'\]"),
        ({"output_tracks": ["A"], "head": "dilated_cnn"}, ValueError, "keeps learned outputs while head="),
        ({"output_tracks": ["A"], "target_names": ["A"]}, TypeError, "accepts only geometry parameters"),
    ],
)
def test_invalid_selection_declarations(
    bare: Path, kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        Model("dilated_cnn", checkpoint=bare, **kwargs)


def test_selection_needs_a_checkpoint() -> None:
    with pytest.raises(ValueError, match="needs checkpoint="):
        Model("dilated_cnn", output_tracks=["A"])


def test_data_must_equal_the_selection_never_define_it(tmp_path: Path, bare: Path) -> None:
    shorter = _data(tmp_path, "ca", input_length=LENGTH, track_ids=("C", "A"))
    with pytest.raises(ValueError, match="conflict with the Data tracks"):
        Model("dilated_cnn", checkpoint=bare, data=shorter, output_tracks=["A", "C"])
    with pytest.raises(ValueError, match="conflict with the Data tracks"):
        Model("dilated_cnn", checkpoint=bare, data=shorter, output_tracks=["C"])
    model = Model("dilated_cnn", checkpoint=bare, data=shorter, output_tracks=["C", "A"])
    assert model._build(seed=0).target_names == ["C", "A"]


# ---------------------------------------------------------------------------
# 3. Head replacement keeps the backbone and creates fresh, raw-logit outputs
# ---------------------------------------------------------------------------
def test_head_none_without_selection_keeps_the_whole_original_head(checkpoint: Path) -> None:
    kept = Model("dilated_cnn", checkpoint=checkpoint)._build(seed=0)
    _states_equal(kept, _original(checkpoint))
    assert kept.target_names == NAMES


def test_logits_head_replaces_only_the_readout_of_either_checkpoint(tmp_path: Path, checkpoint: Path) -> None:
    classes = _data(tmp_path, "cls", input_length=LENGTH, track_ids=("x", "y", "z"))  # same size, other identities
    original = _original(checkpoint)
    replaced = Model("dilated_cnn", checkpoint=checkpoint, head="dilated_cnn_logits", data=classes)._build(seed=3)

    assert replaced.target_names == ["x", "y", "z"]
    assert not isinstance(replaced.base_model, DilatedCNNAdapter)
    assert isinstance(replaced.base_model.output_activation, torch.nn.Identity)
    old_backbone = original if isinstance(original, DilatedCNN) else original.base_model
    old_state = {k: v for k, v in old_backbone.state_dict().items() if "output_linear" not in k}
    new_state = {k: v for k, v in replaced.base_model.state_dict().items() if "output_linear" not in k}
    assert new_state.keys() == old_state.keys()
    torch.testing.assert_close(new_state, old_state)  # the whole backbone survives bit for bit
    old_head = (original if isinstance(original, DilatedCNN) else original.base_model).output_linear
    assert not torch.equal(replaced.base_model.output_linear.weight, old_head.weight)  # fresh, not the old rows
    assert _states_differ(
        replaced,
        Model("dilated_cnn", checkpoint=checkpoint, head="dilated_cnn_logits", data=classes)._build(seed=4),
        "output_linear",
    )
    with torch.no_grad():
        assert replaced.eval()(_sequences()).min() < 0  # raw logits, not softplus


def test_logits_head_initialization_follows_the_seed(tmp_path: Path, headed: Path) -> None:
    classes = _data(tmp_path, "cls", input_length=LENGTH, track_ids=("x", "y"))

    def build(seed: int) -> BaseModel:
        return Model("dilated_cnn", checkpoint=headed, head="dilated_cnn_logits", data=classes)._build(seed=seed)

    _states_equal(build(5), build(5))
    assert _states_differ(build(5), build(6), part="output_linear")


def test_replacing_a_non_dilated_cnn_saved_head_stays_unsupported(tmp_path: Path, headed: Path) -> None:
    # A saved head replaced by a head of another class is still rejected, not guessed at.
    mlp = {"_target_": "regrex.models.head_adapters.GenericHeadAdapter", "head_attr_name": "output_linear"}
    data = _data(tmp_path, "cls", input_length=LENGTH, track_ids=("x", "y"))
    with pytest.raises(NotImplementedError, match="only a DilatedCNNAdapter can be replaced"):
        Model("dilated_cnn", checkpoint=headed, head=mlp, data=data)._build(seed=0)


# ---------------------------------------------------------------------------
# 4. Names, order and geometry agree across output, properties and preview
# ---------------------------------------------------------------------------
def test_names_and_geometry_agree_everywhere(checkpoint: Path) -> None:
    model = Model("dilated_cnn", checkpoint=checkpoint, output_tracks=["C", "A"])
    preview = model._preview()
    assert preview["values"]["target_names"]["value"] == ["C", "A"]
    assert preview["values"]["target_names"]["source"] == "output_tracks"
    assert preview["values"]["input_length"]["reason"] is not None  # fixed by the checkpoint: unknown before loading
    assert preview["config"]["output_tracks"] == ["C", "A"]

    module = model._build(seed=0).eval()
    with torch.no_grad():
        out = module(_sequences())
    assert out.shape == (4, module.output_bins, 2) == (4, model.output_bins, len(model.target_names))
    assert model.target_names == module.target_names == ["C", "A"]
    assert (model.input_length, model.bin_size) == (module.input_length, module.bin_size) == (LENGTH, 1)
    assert model.output_geometry == _original_geometry(checkpoint)
    assert model._preview()["values"]["target_names"]["source"] == "module"


def _original_geometry(path: Path) -> str:
    return Model.from_checkpoint(path).output_geometry


def test_content_mask_and_gradients_survive_selection(bare: Path) -> None:
    original, adapted = _original(bare), _selected(bare, ["C", "A"])
    assert adapted.consumes_content_mask is True
    x = _sequences()
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, :6] = False
    mask[:, -6:] = False
    with torch.no_grad():
        masked = adapted(x, content_mask=mask)
        torch.testing.assert_close(masked, original(x, content_mask=mask)[:, :, [2, 0]])
        assert not torch.equal(masked, adapted(x))  # the mask reaches the pooling

    onehot = indices_to_onehot(x).requires_grad_(True)
    adapted.forward_onehot(onehot, content_mask=mask).sum().backward()
    assert onehot.grad is not None and onehot.grad.abs().sum() > 0


@pytest.mark.parametrize("adapter_cls", [DilatedCNNAdapter, GenericHeadAdapter])
@pytest.mark.parametrize("mask_kind", ["none", "all", "partial"])
def test_replaced_readout_delegates_masked_forward_and_gradients(bare: Path, adapter_cls, mask_kind: str) -> None:
    """Both wrappers use the backbone's entry points, including its optional mask."""
    from regrex.training.batch_utils import process_single_batch

    backbone = _original(bare)
    kwargs = {"head_attr_name": "output_linear"} if adapter_cls is GenericHeadAdapter else {}
    adapter = adapter_cls(backbone, num_tracks=2, **kwargs).eval()
    assert adapter.consumes_content_mask == backbone.consumes_content_mask
    seq = _sequences()
    mask = torch.ones_like(seq, dtype=torch.bool)
    if mask_kind == "partial":
        mask[:, :6] = False
        mask[:, -6:] = False
    forward_kwargs = {} if mask_kind == "none" else {"content_mask": mask}
    torch.testing.assert_close(adapter(seq, **forward_kwargs), backbone(seq, **forward_kwargs))

    onehot = indices_to_onehot(seq).requires_grad_(True)
    actual = adapter.forward_onehot(onehot, **forward_kwargs)
    expected = backbone.forward_onehot(onehot, **forward_kwargs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), onehot)[0], torch.autograd.grad(expected.sum(), onehot)[0]
    )
    if mask_kind != "none":
        batch = {"seq": seq, "content_mask": mask, "target": torch.ones(seq.size(0), 1, 2)}
        _, predictions, _, _ = process_single_batch(batch, adapter, torch.nn.MSELoss(), torch.device("cpu"))
        torch.testing.assert_close(predictions, backbone(seq, content_mask=mask))
        if mask_kind == "partial":
            assert not torch.equal(predictions, backbone(seq))


def test_dilated_adapter_preserves_checkpoint_paths_and_parameter_order(bare: Path) -> None:
    """The shared delegation must not change state keys or optimizer parameter order."""
    backbone = _original(bare)
    adapter = DilatedCNNAdapter(backbone, num_tracks=2).eval()
    saved_state = {
        f"{prefix}.{key}": value.clone()
        for prefix in ("base_model", "_inner.base_model")
        for key, value in backbone.state_dict().items()
    }
    assert set(adapter.state_dict()) == set(saved_state)
    assert list(adapter.named_parameters()) == [
        (f"base_model.{key}", value) for key, value in backbone.named_parameters()
    ]
    expected = adapter(_sequences()).detach()
    rebuilt = DilatedCNNAdapter(_original(bare), num_tracks=2).eval()
    rebuilt.load_state_dict(saved_state, strict=True)
    torch.testing.assert_close(rebuilt(_sequences()), expected)


# ---------------------------------------------------------------------------
# 5. Offline declaration; exactly one adaptation; live edits survive
# ---------------------------------------------------------------------------
def test_declaring_and_previewing_reads_no_weights(bare: Path, offline: list[MagicMock]) -> None:  # noqa: F811
    model = Model("dilated_cnn", checkpoint=bare, output_tracks=["C", "A"])
    head = Model("dilated_cnn", checkpoint=bare, head="dilated_cnn_logits")
    for declared in (model, head):
        declared._preview()
        with pytest.raises(RuntimeError, match="no live module yet"):
            _ = declared.module
    assert model.config["output_tracks"] == ["C", "A"] and head.config["output_tracks"] is None


def test_build_adapts_once_then_keeps_live_values(bare: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    select = MagicMock(wraps=declaration_module.select_outputs)
    monkeypatch.setattr(declaration_module, "select_outputs", select)
    model = Model("dilated_cnn", checkpoint=bare, output_tracks=["C", "A"])
    first = model._build(seed=1)
    with torch.no_grad():
        first.base_model.output_linear.weight.add_(1.0)
    edited = first.base_model.output_linear.weight.clone()

    again = model._build(seed=99)
    assert again is first and model.module is first
    torch.testing.assert_close(again.base_model.output_linear.weight, edited)
    assert select.call_count == 1


def test_head_replacement_is_applied_once_too(headed: Path, tmp_path: Path) -> None:
    data = _data(tmp_path, "cls", input_length=LENGTH, track_ids=("x", "y"))
    model = Model("dilated_cnn", checkpoint=headed, head="dilated_cnn_logits", data=data)
    first = model._build(seed=1)
    weight = first.base_model.output_linear.weight.clone()
    assert model._build(seed=2) is first
    torch.testing.assert_close(first.base_model.output_linear.weight, weight)


# ---------------------------------------------------------------------------
# 7. Reload through the shared checkpoint path
# ---------------------------------------------------------------------------
def _finetuning(source: Path, **recorded: Any) -> dict[str, Any]:
    """Return a finetuning config over *source* recording an adaptation (``output_tracks=`` or ``adapter=``)."""
    loader = {"_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint", "checkpoint_path": str(source)}
    return {"pretrained_model": loader, **recorded}


def _resave(adapted: BaseModel, names: list[str], finetuning: dict[str, Any], path: Path) -> Path:
    """Save *adapted* in the finetuning checkpoint format: *finetuning* config, names and weights."""
    module = _lightning(names, model_config={}, finetuning_config=finetuning)
    module.model.load_state_dict(adapted.state_dict())
    return _save(module, path)


def _trained(module: BaseModel) -> BaseModel:
    """Return a copy of *module* whose weights moved, as a training run would move them."""
    trained = copy.deepcopy(module)
    with torch.no_grad():
        for parameter in trained.parameters():
            parameter.add_(0.25)
    return trained


def _reconstruction(source: Path, names: list[str], adapted: BaseModel) -> dict[str, Any]:
    """Return the head config the shared builder reports for this selection, checking it builds *adapted*."""
    rebuilt, head_config = select_outputs(_original(source), names)
    _states_equal(rebuilt, adapted)
    return head_config


@pytest.mark.parametrize("names", [["C", "A"], ["C", "B", "A"]])
@pytest.mark.parametrize("source", ["bare", "headed", "unbiased"])
def test_finetuning_output_tracks_start_from_the_learned_rows(
    request: pytest.FixtureRequest, source: str, names: list[str]
) -> None:
    """The CLI/reload builder selects exactly what the Python declaration selects, so a replay starts alike."""
    checkpoint = request.getfixturevalue(source)
    built = _lightning(names, model_config={}, finetuning_config=_finetuning(checkpoint, output_tracks=names)).model
    assert built.target_names == names
    _states_equal(built, _selected(checkpoint, names))
    x = _sequences()
    with torch.no_grad():
        torch.testing.assert_close(built.eval()(x), _original(checkpoint)(x)[:, :, [NAMES.index(n) for n in names]])


@pytest.mark.parametrize("recorded", ["output_tracks", "adapter"])
@pytest.mark.parametrize("names", [["C", "A"], ["C", "B", "A"], ["B"]])
@pytest.mark.parametrize("source", ["bare", "headed", "unbiased"])
def test_trained_selection_reloads_with_its_weights_and_identity(
    request: pytest.FixtureRequest, source: str, tmp_path: Path, names: list[str], recorded: str
) -> None:
    checkpoint = request.getfixturevalue(source)
    adapted = _selected(checkpoint, names)
    if recorded == "output_tracks":
        finetuning = _finetuning(checkpoint, output_tracks=names)
    else:
        head_config = _reconstruction(checkpoint, names, adapted)
        assert head_config["dense_bias"] is (source != "unbiased")
        finetuning = _finetuning(checkpoint, adapter=head_config)
    trained = _trained(adapted).eval()
    saved = _resave(trained, names, finetuning, tmp_path / "adapted.ckpt")

    reloaded = Model.from_checkpoint(saved)
    module = reloaded.module.eval()
    assert module.target_names == names
    assert (reloaded.input_length, reloaded.bin_size, reloaded.output_bins) == (LENGTH, 1, 1)
    assert type(module.base_model.output_activation) is type(adapted.base_model.output_activation)
    assert (module.base_model.output_linear.bias is None) is (source == "unbiased")
    _states_equal(module, trained)  # the trained weights, not the selection reapplied to the source
    x = _sequences()
    with torch.no_grad():
        torch.testing.assert_close(module(x), trained(x))
    assert reloaded.config["output_tracks"] is None
    assert reloaded.output_geometry == _original_geometry(checkpoint)


@pytest.mark.parametrize(
    ("recorded", "names", "message"),
    [
        (
            {"output_tracks": ["C", "A"], "adapter": {"_target_": "regrex.models.head_adapters.DilatedCNNAdapter"}},
            ["C", "A"],
            "both 'adapter'",
        ),
        ({"output_tracks": ["A", "C"]}, ["C", "A"], "must equal the dataset targets"),
    ],
    ids=["with-adapter", "other-order"],
)
def test_finetuning_output_tracks_must_be_the_only_adaptation_and_match_the_targets(
    bare: Path, recorded: dict[str, Any], names: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _lightning(names, model_config={}, finetuning_config=_finetuning(bare, **recorded))


@pytest.mark.slow
def test_reload_in_a_fresh_process(unbiased: Path, tmp_path: Path) -> None:
    trained = _trained(_selected(unbiased, ["C", "A"])).eval()
    saved = _resave(trained, ["C", "A"], _finetuning(unbiased, output_tracks=["C", "A"]), tmp_path / "adapted.ckpt")
    script = (
        "import json, sys, torch; from regrex import Model\n"
        "m = Model.from_checkpoint(sys.argv[1]).module.eval()\n"
        "x = torch.randint(0, 4, (3, 32), generator=torch.Generator().manual_seed(5))\n"
        "print(json.dumps({'names': m.target_names, 'values': m(x).detach().flatten().tolist()}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(saved)], capture_output=True, text=True, check=True
    )
    reloaded = json.loads(result.stdout.strip().splitlines()[-1])
    assert reloaded["names"] == ["C", "A"]
    with torch.no_grad():
        expected = trained(torch.randint(0, 4, (3, 32), generator=torch.Generator().manual_seed(5))).flatten()
    torch.testing.assert_close(torch.tensor(reloaded["values"]), expected)


def test_replaced_head_reloads_with_its_new_identity(headed: Path, tmp_path: Path) -> None:
    data = _data(tmp_path, "cls", input_length=LENGTH, track_ids=("x", "y"))
    model = Model("dilated_cnn", checkpoint=headed, head="dilated_cnn_logits", data=data)
    replaced = model._build(seed=2).eval()
    # The pretrained source is already headed; the recorded head config replaces its readout again, without nesting.
    saved = _resave(replaced, ["x", "y"], _finetuning(headed, adapter=dict(model.config["head"])), tmp_path / "r.ckpt")
    reloaded = Model.from_checkpoint(saved).module.eval()
    assert reloaded.target_names == ["x", "y"]
    assert not isinstance(reloaded.base_model, DilatedCNNAdapter)
    _states_equal(reloaded, replaced)
    with torch.no_grad():
        torch.testing.assert_close(reloaded(_sequences()), replaced(_sequences()))


# ---------------------------------------------------------------------------
# 8. Recipe and replay
# ---------------------------------------------------------------------------
def test_recipe_records_the_adaptation_and_live_edits_invalidate_replay(bare: Path) -> None:
    model = Model("dilated_cnn", checkpoint=bare, output_tracks=["C", "A"])
    assert model._state.replay().recipe["config"]["output_tracks"] == ["C", "A"]
    module = model._build(seed=0)
    replay = model._state.replay()
    assert replay.recipe is not None and replay.recipe["config"]["output_tracks"] == ["C", "A"]  # baseline: adapted
    with torch.no_grad():
        module.base_model.output_linear.bias.add_(1.0)
    assert model._state.replay().recipe is None
    assert "output_linear.bias" in model._state.replay().reason


def test_property_access_returns_the_live_module_without_cloning(bare: Path) -> None:
    model = Model("dilated_cnn", checkpoint=bare, output_tracks=["C"])
    built = model._build(seed=0)
    _ = model.target_names, model.output_geometry, model._preview()
    assert model.module is model.module is built
