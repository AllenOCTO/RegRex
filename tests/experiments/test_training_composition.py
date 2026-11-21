"""regrex.experiments.Training: metadata-only binding, precedence, preview checks and YAML replay."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import hydra.utils
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import zarr
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

import regrex.api._config_context as config_context
import regrex.experiments as rexp
from regrex import Data, Model, Task
from regrex._config import _ConfigContext
from regrex.data.storage.annotation_access import add_annotation_variable, add_split
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.models import _checkpoint_reference, _model_declaration
from regrex.models.base import CutPoint, ModelConstraints
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.models.head_builder import attach_head
from tests.api.test_model import ARCHITECTURE, TINY, TinyEncoderModel, _save_dilated_cnn
from tests.data.store_helpers import make_store

LENGTH = 32
TRACKS = ("t0", "t1")
FOLD = ["train", "train", "val", "test"]
FULL_MINIMUM = 1021  # packaged DilatedCNN: 8 dilated layers of filter 3 remove 2 * (2 + 4 + ... + 256) bp
FULL_LENGTH = 1024
BASIC = {"max_epochs": 3, "batch_size": 2, "learning_rate": 1e-3, "seed": 7, "augment": []}


@pytest.fixture(autouse=True)
def _packaged_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config_context, "_default_context", _ConfigContext())


def _store(
    path: Path,
    *,
    kind: str | None = "continuous",
    output_bins: int = 1,
    tracks: tuple[str, ...] = TRACKS,
    class_order: list[str] | None = None,
    split: bool = True,
    input_length: int = LENGTH,
    strands: str | tuple[str, ...] | None = ".",
) -> str:
    make_store(path, n_sequences=4, input_length=input_length, output_bins=output_bins, track_ids=tracks)
    if kind is not None:
        metadata: dict[str, object] = {"kind": kind}
        if class_order is not None:
            metadata["class_order"] = class_order
        publish_target_metadata(str(path), "human", {"target": metadata})
    if strands is not None:
        add_annotation_variable(
            str(path),
            "human",
            "tracks",
            "strand",
            [strands] * len(tracks) if isinstance(strands, str) else list(strands),
            description="s",
            role="strand",
        )
    if split:
        add_split(str(path), "human", "fold_0", FOLD, description="Fold 0.")
    return str(path)


def _data(path: Path, **store: Any) -> Data:
    data = Data(_store(path, **store)).select(species="human")
    return data.split("fold_0") if store.get("split", True) else data


@pytest.fixture
def data(tmp_path: Path) -> Data:
    return _data(tmp_path / "data.zarr")


def _tiny(**params: Any) -> Model:
    return Model("dilated_cnn", **TINY, **params)


def _training(model: Model, data: Data, task: Any = "peak_regression", **kwargs: Any) -> rexp.Training:
    return rexp.Training(model=model, data=data, task=task, **{**BASIC, **kwargs})


def test_invalid_regularization_fails_during_composition(data: Data) -> None:
    with pytest.raises(ValueError, match="regularization.l2.kernels must be finite and non-negative"):
        _training(_tiny(), data, overrides=["regularization.l2.kernels=-0.1"])


def test_crested_model_defaults_to_kernel_l2_without_switching_training_setup(tmp_path: Path) -> None:
    data = _data(tmp_path / "crested.zarr", input_length=2114)
    model = Model("crested")
    task = "peak_regression_poisson"

    training = rexp.Training(model=model, data=data, task=task)
    default = training.preview()
    assert default["setup"] == "default"
    assert default["config"]["regularization"]["l2"] == {"kernels": 1e-5, "transformer": 0.0}
    assert default["config"]["optimizer"]["_target_"] == "torch.optim.AdamW"

    crested = rexp.Training(model=model, data=data, task=task, config="crested").preview()
    assert crested["setup"] == "crested"
    assert crested["config"]["regularization"]["l2"] == {"kernels": 1e-5, "transformer": 0.0}
    assert crested["config"]["optimizer"]["_target_"] == "torch.optim.Adam"
    assert crested["config"]["optimizer"]["weight_decay"] == 0

    disabled = rexp.Training(model=model, data=data, task=task, overrides=["regularization.l2.kernels=0"]).preview()
    assert disabled["config"]["regularization"]["l2"]["kernels"] == 0
    replayed = rexp.Training.from_yaml(training.to_yaml(tmp_path / "crested.yaml")).preview()
    assert replayed["config"]["regularization"] == default["config"]["regularization"]


def test_borzoi_model_defaults_to_published_kernel_l2(tmp_path: Path) -> None:
    data = _data(tmp_path / "borzoi.zarr", input_length=1024, output_bins=2)
    model = Model("borzoi", output_bins=2)
    training = rexp.Training(model=model, data=data, task="profile_regression")
    preview = training.preview()
    assert preview["setup"] == "default"
    assert preview["config"]["regularization"]["l2"] == {"kernels": 2e-8, "transformer": 1e-8}
    assert preview["config"]["optimizer"]["_target_"] == "torch.optim.AdamW"


def _rules(preview: Any, section: str) -> dict[str, dict[str, Any]]:
    return {result["rule"]: result for result in preview["compatibility"][section]}


def _write(root: Path, group: str, name: str, content: dict[str, Any], *, package: str | None = None) -> Path:
    (root / group).mkdir(parents=True, exist_ok=True)
    header = "" if package is None else f"# @package {package}\n"
    (root / group / f"{name}.yaml").write_text(header + yaml.safe_dump(content))
    return root


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a switch after which builds, loads, network probes and stored value reads fail."""
    original = zarr.Array.__getitem__

    def values(self: zarr.Array, selection: object) -> object:
        parts = self.name.strip("/").split("/")
        if len(parts) == 2 and parts[1] in {"seq", "target", "id"}:  # stored values, not annotation columns
            raise AssertionError(f"composition read {self.name}")
        return original(self, selection)

    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("composition built, loaded or probed something")

    def arm() -> None:
        monkeypatch.setattr(zarr.Array, "__getitem__", values)
        monkeypatch.setattr(Data, "sequences", property(forbidden))
        monkeypatch.setattr(_model_declaration, "_materialize", forbidden)
        monkeypatch.setattr(_checkpoint_reference, "_load_reference", forbidden)
        monkeypatch.setattr(_checkpoint_reference, "_probe_hf_repo", forbidden)
        monkeypatch.setattr(hydra.utils, "instantiate", forbidden)
        monkeypatch.setattr(torch, "load", forbidden)

    return arm


def _rng_state() -> tuple[Any, ...]:
    return torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()


def _assert_same_rng(before: tuple[Any, ...]) -> None:
    after = _rng_state()
    assert torch.equal(before[0], after[0])
    assert np.array_equal(before[1], after[1])
    assert before[2] == after[2]


# ---------------------------------------------------------------------------
# Binding the accepted example
# ---------------------------------------------------------------------------
def test_accepted_example_binds_a_bare_declaration_from_metadata_only(
    tmp_path: Path, guarded: Callable[[], None]
) -> None:
    data = _data(tmp_path / "long.zarr", input_length=FULL_LENGTH)
    model = Model("dilated_cnn")
    state, declaration, config = model._state, model._state.declaration, model.config
    output_dir = tmp_path / "runs" / "fold_0"
    rng = _rng_state()
    guarded()

    training = rexp.Training(
        model=model,
        data=data,
        task=rexp.TrainingTask("peak_regression"),
        max_epochs=5,
        batch_size=32,
        learning_rate=1e-4,
        seed=42,
        output_dir=output_dir,
        augment=[],
    )
    preview = training.preview()

    values = preview["components"]["model"]["values"]
    assert values["input_length"] == {"value": FULL_LENGTH, "source": "data", "reason": None}
    assert values["target_names"] == {"value": list(TRACKS), "source": "data", "reason": None}
    assert preview["config"]["model"]["input_length"] == FULL_LENGTH
    assert _rules(preview, "passed")["binding.min_input_length"]["reason"] == (
        f"input_length={FULL_LENGTH} >= the model's minimum {FULL_MINIMUM} bp"
    )
    assert preview["config"]["model"]["target_names"] == list(TRACKS)
    assert preview["compatibility"]["status"] == "pending"
    assert not preview["compatibility"]["failures"] and not preview["compatibility"]["missing"]
    partitions = _rules(preview, "passed")["data.partitions"]["reason"]
    assert partitions == "selected rows per partition: train=2, val=1, test=1"
    assert preview["setup"] == "default" and "without weights" in preview["origins"]["setup"]
    assert preview["seed"] == 42 and preview["output_dir"] == output_dir
    assert preview["stages"] == ({"name": "train", "max_epochs": 5, "learning_rate": 1e-4, "freezing": None},)
    assert preview["exportable"] is True
    # The caller's Model is untouched: same state and declaration, still unbuilt, no Data filled in.
    assert model._state is state and model._state.declaration is declaration and not state.live
    assert model.config == config and config["model"]["target_names"] is None
    assert not output_dir.exists()
    _assert_same_rng(rng)
    assert not GlobalHydra.instance().is_initialized()


def test_task_string_and_typed_recipe_compose_identical_runs(data: Data, tmp_path: Path) -> None:
    model = _tiny()
    typed = _training(model, data, rexp.TrainingTask("peak_regression"), output_dir=tmp_path / "run")
    named = _training(model, data, "peak_regression", output_dir=tmp_path / "run")
    plain = _training(model, data, Task("peak_regression"), output_dir=tmp_path / "run")
    assert typed.to_yaml(tmp_path / "typed.yaml").read_text() == named.to_yaml(tmp_path / "named.yaml").read_text()
    assert plain.to_yaml(tmp_path / "plain.yaml").read_text() == named.to_yaml(tmp_path / "named.yaml").read_text()
    assert typed.preview()["config"] == named.preview()["config"] == plain.preview()["config"]


def test_equal_size_but_differently_ordered_identities_fail(tmp_path: Path) -> None:
    data = _data(tmp_path / "data.zarr")
    reversed_tracks = list(reversed(TRACKS))

    explicit = _training(Model("dilated_cnn", target_names=reversed_tracks), data).preview()
    assert "target_names conflict" in _rules(explicit, "failures")["binding.model"]["reason"]

    live = Model.from_module(
        create_dilated_cnn(reversed_tracks, input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY)
    )
    borrowed = _training(live, data, config="finetune").preview()
    assert "different order" in _rules(borrowed, "failures")["binding.target_names"]["reason"]

    classes = _data(tmp_path / "classes.zarr", kind="categorical", class_order=reversed_tracks)
    classified = _training(Model("dilated_cnn", head="dilated_cnn_logits"), classes, "sequence_classification")
    failures = _rules(classified.preview(), "failures")
    assert "differs from the selected track IDs" in failures["requires.data.class_axis"]["reason"]


def test_fixed_geometry_and_scientific_semantics_fail_with_context(tmp_path: Path) -> None:
    data = _data(tmp_path / "data.zarr")
    fixed = Model.from_module(create_dilated_cnn(list(TRACKS), input_length=64, output_bins=1, **ARCHITECTURE, **TINY))
    failures = _rules(_training(fixed, data, config="finetune").preview(), "failures")
    assert "input_length=64; Data.input_length is 32" in failures["binding.input_length"]["reason"]

    conflict = _rules(_training(_tiny(input_length=64), data).preview(), "failures")
    assert "explicit input_length=64 conflicts with Data.input_length=32" in conflict["binding.model"]["reason"]

    profile = _data(tmp_path / "profile.zarr", output_bins=2)
    failures = _rules(_training(_tiny(), profile).preview(), "failures")
    assert "predicts 1 output bins; the target array has 2" in failures["binding.output_bins"]["reason"]
    assert "requires.data.output_bins" in failures

    continuous = _training(Model("dilated_cnn", head="dilated_cnn_logits"), data, "sequence_classification")
    preview = continuous.preview()
    assert preview["compatibility"]["status"] == "incompatible"
    assert (
        "continuous; the task needs one of ['categorical']"
        in _rules(preview, "failures")["requires.data.target_kind"]["reason"]
    )


def test_missing_metadata_stays_unknown_without_mutation(tmp_path: Path) -> None:
    data = _data(tmp_path / "undeclared.zarr", kind=None, strands=None)
    before = data.preview()
    training = _training(_tiny(), data, augment=["reverse_complement"])
    preview = training.preview()
    assert preview["compatibility"]["status"] == "incomplete"
    assert set(_rules(preview, "missing")) == {"requires.data.target_kind", "requires.augment.reverse_complement"}
    assert preview["components"]["data"]["target_metadata"]["target"]["kind"] is None
    assert preview["components"]["data"]["stranded"] is None
    with pytest.raises(ValueError, match="not runnable"):
        training.run()
    assert data.preview() == before
    assert Data(data.config["zarr_root"]).preview()["species"]["human"]["stranded"] is None
    replayed = rexp.Training.from_yaml(training.to_yaml(tmp_path / "unknown.yaml"))
    assert replayed.preview()["components"]["data"] == preview["components"]["data"]
    assert replayed.preview()["compatibility"]["status"] == "incomplete"
    for rule in ("requires.data.target_kind", "requires.augment.reverse_complement"):
        assert _rules(replayed.preview(), "missing")[rule] == _rules(preview, "missing")[rule]


@pytest.mark.parametrize("augment", [[], [{"reverse_complement": {"p": 0}}]])
def test_missing_strand_does_not_block_when_rc_disabled(tmp_path: Path, augment) -> None:
    data = _data(tmp_path / "unknown-strand.zarr", strands=None)
    preview = _training(_tiny(), data, augment=augment).preview()
    assert preview["compatibility"]["status"] == "pending"
    assert preview["components"]["data"]["stranded"] is None


@pytest.mark.parametrize("strands", [None, "."])
def test_missing_rc_probability_can_be_previewed_and_exported(tmp_path: Path, strands: str | None) -> None:
    data = _data(tmp_path / "data.zarr", strands=strands)
    training = _training(_tiny(), data, augment=[{"reverse_complement": {"p": "???"}}])
    exported = training.to_yaml(tmp_path / "incomplete.yaml")
    assert yaml.safe_load(exported.read_text())["data"]["augmentations"][0]["reverse_complement"]["p"] == "???"
    for recipe in (training, rexp.Training.from_yaml(exported)):
        preview = recipe.preview()
        assert preview["compatibility"]["status"] == "incomplete"
        missing = _rules(preview, "missing")
        assert "config.data.augmentations.0.reverse_complement.p" in missing
        assert ("requires.augment.reverse_complement" in missing) is (strands is None)
        with pytest.raises(ValueError, match="not runnable"):
            recipe.run()


def test_kind_is_required_only_when_task_depends_on_it(tmp_path: Path) -> None:
    data = _data(tmp_path / "unknown-kind.zarr", kind=None, strands=None)
    task = rexp.TrainingTask(
        "peak_regression", requires={"data": {"output_bins": 1}, "model": {"output": "scalar"}, "augment": {}}
    )
    assert _training(_tiny(), data, task).preview()["compatibility"]["status"] == "pending"
    preview = _training(_tiny(), data, task, augment=["reverse_complement"]).preview()
    assert "requires.augment.reverse_complement" in _rules(preview, "missing")


def test_explicit_metadata_is_not_replaced(tmp_path: Path) -> None:
    data = _data(tmp_path / "stranded.zarr", kind="binary", strands=("+", "-"))
    training = _training(_tiny(), data, augment=["reverse_complement"])
    preview = training.preview()
    assert preview["components"]["data"]["target_metadata"]["target"]["kind"] == "binary"
    assert preview["components"]["data"]["stranded"] is True
    assert preview["compatibility"]["status"] == "incompatible"
    with pytest.raises(ValueError, match="not runnable"):
        training.run()


def test_counts_task_keeps_value_checks_pending(tmp_path: Path) -> None:
    counts = _data(tmp_path / "counts.zarr", kind="counts")
    preview = _training(_tiny(), counts, "peak_regression_poisson").preview()
    pending = {item["check"] for item in preview["compatibility"]["pending"]}
    assert {"targets.integer_counts", "targets.finite_nonnegative"} <= pending
    assert preview["compatibility"]["status"] == "pending"


def test_checkpoint_declaration_defers_saved_facts_and_defaults_to_finetuning(
    data: Data, tmp_path: Path, guarded: Callable[[], None]
) -> None:
    checkpoint = tmp_path / "unloaded.ckpt"
    checkpoint.write_bytes(b"never read")
    guarded()
    training = rexp.Training(model=Model("dilated_cnn", checkpoint=checkpoint), data=data, task="peak_regression")
    preview = training.preview()
    deferred = _rules(preview, "deferred")
    assert {"binding.input_length", "binding.target_names", "binding.output_bins"} <= set(deferred)
    assert all(result["cause"] == "deferred" for result in deferred.values())
    assert preview["setup"] == "finetune" and "starts from weights" in preview["origins"]["setup"]
    assert preview["stages"][0]["freezing"] == {"unfreeze_groups": ["head"]}
    assert preview["config"]["finetuning"]["pretrained_model"] == {
        "_target_": "regrex.models.model_zoo.load_model",
        "name": str(checkpoint),
        "checkpoint_source": "local",
    }
    assert preview["compatibility"]["status"] == "pending"
    assert "freezing.groups" in {item["check"] for item in preview["compatibility"]["pending"]}


def test_record_less_named_target_and_missing_partitions_fail_precisely(tmp_path: Path) -> None:
    store = _store(tmp_path / "named.zarr")
    group = zarr.open_group(store, mode="a")["human"]
    group.create_array("target__scaled", data=np.zeros((4, 1, 2), dtype=np.float32))
    publish_target_metadata(store, "human", {"target__scaled": {"kind": "continuous"}})
    data = Data(store).select(species="human").split("fold_0")

    named = _training(_tiny(), data, rexp.TrainingTask("peak_regression", target_array="target__scaled")).preview()
    assert "no materialization record" in _rules(named, "failures")["data.target_array"]["reason"]
    default = _training(_tiny(), data).preview()
    assert "data.target_array" not in _rules(default, "failures")

    unsplit = _training(_tiny(), Data(store).select(species="human")).preview()
    failure = _rules(unsplit, "failures")["data.split"]
    assert "no train and validation partitions" in failure["reason"] and "fold_0" in failure["fix"]
    assert unsplit["config"]["data"]["split_config"] is None


def test_selection_keeps_partitions_rows_and_track_order(data: Data, tmp_path: Path) -> None:
    view = data.select(tracks=["t1", "t0"], sequences=["human_3", "human_0", "human_2"])
    reversed_model = _training(_tiny(), view, output_dir=tmp_path / "run")
    preview = reversed_model.preview()
    assert preview["config"]["model"]["target_names"] == ["t1", "t0"]
    assert preview["config"]["data"]["split_config"] == {"method": "annotation", "column": "fold_0"}
    assert preview["config"]["data"]["selection"]["tracks"] == [1, 0]
    assert preview["config"]["data"]["selection"]["sequences"] == [3, 0, 2]
    assert "loader.selection" not in {item["check"] for item in preview["compatibility"]["pending"]}

    replayed = rexp.Training.from_yaml(reversed_model.to_yaml(tmp_path / "view.yaml"))
    assert list(replayed._data.tracks["track_id"]) == ["t1", "t0"]
    assert list(replayed._data.sequences["id"]) == ["human_3", "human_0", "human_2"]
    assert replayed.preview()["config"] == preview["config"]

    empty = _training(_tiny(), data.select(tracks=[])).preview()
    assert "selects no tracks" in _rules(empty, "failures")["data.tracks"]["reason"]


# ---------------------------------------------------------------------------
# Precedence, nulls, overrides and search context
# ---------------------------------------------------------------------------
def test_precedence_runs_from_setup_to_arguments_to_overrides(data: Data, tmp_path: Path) -> None:
    base = rexp.Training(model=_tiny(), data=data, task="peak_regression").preview()
    assert base["config"]["learning_rate"] == 1e-4 and base["origins"].get("learning_rate") is None
    assert base["seed"] == 2137 and base["config"]["data"]["augmentations"] == ["reverse_complement"]

    training = _training(
        _tiny(),
        data,
        learning_rate=3e-3,
        seed=11,
        overrides=["optimizer=adam", "optimizer.weight_decay=0.5", "callbacks.early_stopping.patience=2"],
    )
    config = training.preview()["config"]
    assert config["optimizer"]["_target_"] == "torch.optim.Adam"
    assert config["optimizer"]["lr"] == 3e-3  # ${learning_rate} follows the named argument
    assert training.preview()["stages"][0]["learning_rate"] == 3e-3 == config["learning_rate"]
    assert config["optimizer"]["weight_decay"] == 0.5
    assert config["callbacks"]["early_stopping"]["patience"] == 2
    assert config["callbacks"]["visualize_tracks"]["seed"] == 11  # task callback interpolates ${seed}
    assert config["data"]["seed"] == 11
    assert config["callbacks"]["model_checkpoint"]["dirpath"] == f"{training.preview()['output_dir']}/checkpoints"

    disabled = _training(_tiny(), data, rexp.TrainingTask("peak_regression", callbacks={"early_stopping": None}))
    assert disabled.preview()["config"]["callbacks"]["early_stopping"] is None  # the task beats the setup
    assert disabled.preview()["origins"]["callbacks.early_stopping"] == "task"

    with pytest.raises(ValueError, match="conflicts with the learning_rate= argument"):
        _training(_tiny(), data, overrides=["learning_rate=1"])
    with pytest.raises(ValueError) as owned:
        _training(_tiny(), data, overrides=["model.input_length=8", "task=sequence_classification", "hydra.run.dir=x"])
    assert all(part in str(owned.value) for part in ("changes 'model'", "selects 'task'", "sets Hydra settings"))
    with pytest.raises(ValueError, match="conflicts with the max_epochs= argument"):
        _training(_tiny(), data, overrides=["trainer.max_epochs=9"])


def test_optimizer_lr_follows_learning_rate(data: Data, tmp_path: Path) -> None:
    """The run trains with ``optimizer.lr``; Training reports ``learning_rate``, so they must be one setting."""
    for kwargs in ({"learning_rate": 1e-4}, {}):
        with pytest.raises(ValueError, match="optimizer.lr=0.1' sets the optimizer's learning rate") as excinfo:
            _training(_tiny(), data, overrides=["optimizer.lr=0.1"], **kwargs)
        assert "learning_rate= argument" in str(excinfo.value)

    exported = _training(_tiny(), data, learning_rate=2e-3).to_yaml(tmp_path / "run.yaml")
    content = yaml.safe_load(exported.read_text())
    assert content["optimizer"]["lr"] == "${learning_rate}" and content["learning_rate"] == 2e-3
    replayed = rexp.Training.from_yaml(exported).preview()
    assert replayed["stages"][0]["learning_rate"] == 2e-3 == replayed["config"]["optimizer"]["lr"]

    content["optimizer"]["lr"] = 0.1
    edited = tmp_path / "edited.yaml"
    edited.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match=r"optimizer.lr=0.1 but learning_rate=0.002"):
        rexp.Training.from_yaml(edited)

    del content["optimizer"]["lr"]
    edited.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="does not set optimizer.lr"):
        rexp.Training.from_yaml(edited)

    # A preset without lr would train with the optimizer's default while the preview says otherwise.
    lab = _write(tmp_path / "lab", "optimizer", "bare", {"_target_": "torch.optim.Adam"})
    with pytest.raises(ValueError, match="does not set optimizer.lr"):
        _training(_tiny(), data, config_dirs=[lab], overrides=["optimizer=bare"])


def test_cli_module_trains_with_the_previewed_learning_rate(data: Data, tmp_path: Path) -> None:
    """The CLI module, given the composed nodes as DictConfig like train.py, builds an optimizer at the previewed rate."""
    from regrex.models.lightning_module import BaseLightningModule

    training = _training(_tiny(), data, learning_rate=2e-3, overrides=["optimizer=adam"])
    replayed = rexp.Training.from_yaml(training.to_yaml(tmp_path / "run.yaml"))
    for candidate in (training, replayed):
        config = candidate._composition.config
        nodes = {
            key: OmegaConf.create(OmegaConf.to_container(config[key], resolve=True))
            for key in ("model", "optimizer", "scheduler", "loss")
        }
        module = BaseLightningModule(
            mode=config.mode,
            species=config.data.species,
            target_names=list(TRACKS),
            model_config=nodes["model"],
            optimizer_config=nodes["optimizer"],
            scheduler_config=nodes["scheduler"],
            loss_fn_config=nodes["loss"],
            learning_rate=config.learning_rate,
            train_metrics_config=[],
            val_metrics_config=[],
            input_length=LENGTH,
        )
        optimizer = module.configure_optimizers()["optimizer"]
        assert isinstance(optimizer, torch.optim.Adam)
        # defaults["lr"] is the configured rate; the warmup scheduler already scaled the live group rate.
        assert optimizer.defaults["lr"] == 2e-3 == candidate.preview()["stages"][0]["learning_rate"]


def test_null_omitted_and_empty_values_stay_distinct(data: Data, tmp_path: Path) -> None:
    preview = _training(_tiny(), data, max_epochs=None, augment=None).preview()
    assert preview["config"]["trainer"]["max_epochs"] is None
    assert preview["config"]["data"]["augmentations"] is None
    assert _training(_tiny(), data, augment=[]).preview()["config"]["data"]["augmentations"] == []
    with pytest.raises(TypeError, match=r"(?s)batch_size cannot be None.*seed cannot be None"):
        _training(_tiny(), data, batch_size=None, seed=None)
    with pytest.raises(ValueError, match="batch_size: must be >= 1"):
        _training(_tiny(), data, batch_size=0)
    with pytest.raises(ValueError, match="freezing applies to a Model that starts from weights"):
        _training(_tiny(), data, freezing={"unfreeze_groups": ["head"]})
    with pytest.raises(ValueError, match="live Augmentation objects are not supported"):
        _training(_tiny(), data, augment=[object()])
    with pytest.raises(NotImplementedError, match="two_stage is not supported"):
        _training(_tiny(), data, two_stage={"unfreeze_groups": ["backbone"]})
    with pytest.raises(NotImplementedError, match="resume is not supported"):
        _training(_tiny(), data, resume="auto")
    with pytest.raises(TypeError, match="split"):
        _training(_tiny(), data, split="fold_0")


def test_freezing_and_setups_follow_the_model_source(data: Data, tmp_path: Path) -> None:
    checkpoint = tmp_path / "unloaded.ckpt"
    checkpoint.write_bytes(b"")
    declared = Model("dilated_cnn", checkpoint=checkpoint)
    frozen = _training(declared, data, freezing={"freeze_groups": ["backbone"]}).preview()
    assert frozen["config"]["finetuning"]["freezing"] == {"freeze_groups": ["backbone"]}
    unfrozen = _training(declared, data, freezing=None).preview()
    assert unfrozen["config"]["finetuning"]["freezing"] is None
    full = _training(declared, data, config="default").preview()
    assert "freezing" not in full["config"]["finetuning"] and full["setup"] == "default"
    with pytest.raises(ValueError, match="configures finetuning, but"):
        _training(_tiny(), data, config="finetune")
    with pytest.raises(NotImplementedError, match="two-stage"):
        _training(declared, data, config="mpra_probe_then_unfreeze")
    borrowed = Model.from_module(
        create_dilated_cnn(list(TRACKS), input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY)
    )
    with pytest.raises(ValueError, match="pass config='default' or config='finetune'"):
        _training(borrowed, data)
    head_only = _training(borrowed, data, config="finetune").preview()
    assert _rules(head_only, "passed")["finetuning.freezing"]["reason"] == "freezing groups ['head'] exist"
    missing = _training(borrowed, data, config="finetune", freezing={"freeze_groups": ["encoder"]}).preview()
    reason = _rules(missing, "failures")["finetuning.freezing"]["reason"]
    assert "['encoder'] are not in the model's freezing_structure" in reason


def test_external_search_context_round_trips_without_hydra_state(data: Data, tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    (lab / "training").mkdir(parents=True)
    (lab / "training" / "short.yaml").write_text(
        "# @package _global_\n"
        "defaults: [/trainer: default, /optimizer: adamw, /scheduler: warmup, _self_]\n"
        "learning_rate: 5.0e-4\n"
        "scheduler: {total_iters: '${trainer.max_epochs}'}\n"
        "trainer: {max_time: '???'}\n"
    )

    def external() -> rexp.Training:
        return _training(_tiny(), data, config="short", config_dirs=[lab], output_dir=tmp_path / "ext")

    (lab / "task").mkdir()
    (lab / "task" / "lab_peaks.yaml").write_text(
        "# @package _global_\n"
        "defaults: [/loss: mse, /metrics: scalar_regression, _self_]\n"
        "task: {name: lab_peaks, target_array: target, requires: {data: {output_bins: 1}, model: {output: scalar}, "
        "augment: {}}}\n"
    )
    named = _training(_tiny(), data, "lab_peaks", config="short", config_dirs=[lab], output_dir=tmp_path / "ext")
    assert named.preview()["components"]["task"]["name"] == "lab_peaks"

    def packaged() -> rexp.Training:
        return _training(_tiny(), data, output_dir=tmp_path / "pkg")

    first = [external().preview()["config"], packaged().preview()["config"]]
    second = [packaged().preview()["config"], external().preview()["config"]]
    assert first == second[::-1]
    assert not GlobalHydra.instance().is_initialized()

    training = external()
    preview = training.preview()
    assert preview["config"]["scheduler"]["total_iters"] == 3  # follows max_epochs=3
    assert preview["config"]["trainer"]["max_time"] == "???"
    assert preview["compatibility"]["status"] == "incomplete"
    assert "config.trainer.max_time" in _rules(preview, "missing")

    path = training.to_yaml(tmp_path / "external.yaml")
    written = yaml.safe_load(path.read_text())
    assert written["hydra"]["searchpath"] == [f"file://{lab}"]
    assert written["trainer"]["max_time"] == "???"
    replayed = rexp.Training.from_yaml(path)
    assert replayed.preview()["config"] == preview["config"]
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()


# ---------------------------------------------------------------------------
# YAML export, replay and the CLI
# ---------------------------------------------------------------------------
def test_literal_paths_replay_the_written_store_not_a_substituted_one(tmp_path: Path) -> None:
    literal = tmp_path / "${.species}"
    literal.mkdir()
    (tmp_path / "human").mkdir()
    data = _data(literal / "data.zarr")
    _store(tmp_path / "human" / "data.zarr", tracks=("other", "tracks"))  # where ${.species} would point
    output_dir = tmp_path / "runs" / "${name}"

    training = _training(_tiny(), data, output_dir=output_dir)
    path = training.to_yaml(tmp_path / "literal.yaml")
    replayed = rexp.Training.from_yaml(path)
    assert replayed.preview()["components"]["data"]["path"] == str(literal / "data.zarr")
    assert replayed.preview()["output_dir"] == output_dir
    assert replayed.preview()["config"]["model"]["target_names"] == list(TRACKS)
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()


def test_replay_fails_when_the_written_store_changed(data: Data, tmp_path: Path) -> None:
    path = _training(_tiny(), data, output_dir=tmp_path / "run").to_yaml(tmp_path / "run.yaml")
    written = yaml.safe_load(path.read_text())
    written["data"]["species"] = "mouse"
    path.write_text(yaml.safe_dump(written, sort_keys=False))
    with pytest.raises(KeyError, match="mouse"):
        rexp.Training.from_yaml(path)
    written["data"]["species"] = "human"
    written["model"]["target_names"] = ["t1", "t0"]
    path.write_text(yaml.safe_dump(written, sort_keys=False))
    replayed = rexp.Training.from_yaml(path)
    assert "binding.model" in _rules(replayed.preview(), "failures")


@pytest.fixture
def exported(data: Data, tmp_path: Path) -> Iterator[tuple[rexp.Training, Path]]:
    training = _training(_tiny(), data, output_dir=tmp_path / "cli run")
    yield training, training.to_yaml(tmp_path / "cli.yaml")


@pytest.mark.slow
def test_exported_yaml_composes_through_the_cli(exported: tuple[rexp.Training, Path]) -> None:
    training, path = exported
    command = [sys.executable, "-m", "regrex.train", "--config-dir", str(path.parent), "--config-name", path.stem]
    result = subprocess.run(
        [*command, "--cfg", "job"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    composed = yaml.safe_load(result.stdout)
    assert composed == OmegaConf.to_container(training._composition.config, resolve=False)


def test_exported_yaml_passes_the_cli_preflight(exported: tuple[rexp.Training, Path]) -> None:
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from hydra._internal.utils import create_config_search_path
    from hydra.types import RunMode

    from regrex._config import _config_path
    from regrex.train import _validate_two_stage_config

    _, path = exported
    search_path = create_config_search_path(_config_path())
    search_path.prepend("command-line", f"file://{path.parent}")
    cfg = ConfigLoaderImpl(config_search_path=search_path).load_configuration(
        config_name=path.stem, overrides=[], run_mode=RunMode.RUN, from_shell=False
    )
    _validate_two_stage_config(cfg, is_finetuning=cfg.get("finetuning") is not None)
    assert cfg.hydra.runtime.choices["model"] == "dilated_cnn"
    assert cfg.hydra.run.dir == str(path.parent / "cli run")
    assert cfg.data.target_array == "target" and cfg.task.name == "peak_regression"


def test_checkpoint_config_reference_replays_through_the_search_path(data: Data, tmp_path: Path) -> None:
    checkpoint = _save_dilated_cnn(tmp_path / "lab.ckpt", input_length=LENGTH, target_names=list(TRACKS))
    lab = _write(
        tmp_path / "lab",
        "checkpoint",
        "lab_ckpt",
        {
            "_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint",
            "checkpoint_path": str(checkpoint),
        },
    )
    model = Model("dilated_cnn", checkpoint="lab_ckpt", config_dirs=[lab])
    training = _training(model, data, config_dirs=[lab], output_dir=tmp_path / "run")
    path = training.to_yaml(tmp_path / "ckpt.yaml")
    written = yaml.safe_load(path.read_text())
    assert {"checkpoint@finetuning.pretrained_model": "lab_ckpt"} in written["defaults"]
    assert "pretrained_model" not in written["finetuning"]
    replayed = rexp.Training.from_yaml(path)
    assert replayed._model.config["checkpoint"]["reference"] == "lab_ckpt"
    assert replayed.preview()["config"] == training.preview()["config"]
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()


# ---------------------------------------------------------------------------
# Exportability and detached snapshots
# ---------------------------------------------------------------------------
def test_exportability_is_honest_for_each_model_and_data_source(data: Data, tmp_path: Path) -> None:
    checkpoint = _save_dilated_cnn(tmp_path / "tiny.ckpt", input_length=LENGTH, target_names=list(TRACKS))

    declared = _training(Model("dilated_cnn", checkpoint=checkpoint), data, output_dir=tmp_path / "a")
    assert declared.preview()["exportable"]
    replayed = rexp.Training.from_yaml(declared.to_yaml(tmp_path / "declared.yaml"))
    assert replayed._model.config["checkpoint"]["reference"] == str(checkpoint)

    loaded = Model.from_checkpoint(checkpoint)
    unchanged = _training(loaded, data, output_dir=tmp_path / "b")
    path = unchanged.to_yaml(tmp_path / "loaded.yaml")
    from_yaml = rexp.Training.from_yaml(path)
    assert not from_yaml._model._state.live  # declared again; loads at the run, not now
    assert from_yaml.to_yaml(tmp_path / "loaded_again.yaml").read_text() == path.read_text()

    with torch.no_grad():
        next(loaded.module.parameters()).add_(1.0)
    edited = unchanged.preview()
    assert not edited["exportable"] and "no longer reproduce" in edited["export_blockers"][0]
    with pytest.raises(ValueError, match="no longer reproduce"):
        unchanged.to_yaml(tmp_path / "edited.yaml")
    assert not (tmp_path / "edited.yaml").exists()

    built = Model("dilated_cnn", data=data, **TINY)
    built._build(seed=5)
    same_seed = _training(built, data, seed=5, output_dir=tmp_path / "c")
    assert same_seed.preview()["exportable"]
    other_seed = _training(built, data, seed=6, output_dir=tmp_path / "c").preview()
    assert "initialized under seed 5" in other_seed["export_blockers"][0]

    module = create_dilated_cnn(list(TRACKS), input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY)
    borrowed = _training(Model.from_module(module), data, config="finetune").preview()
    assert "borrows an unpersisted live module" in borrowed["export_blockers"][0]

    rng = np.random.default_rng(0)
    memory = Data.from_arrays(
        rng.integers(0, 4, size=(4, LENGTH)),
        rng.random((4, 1, len(TRACKS))).astype(np.float32),
        tracks=pd.DataFrame({"track_id": list(TRACKS), "strand": ["."] * len(TRACKS)}),
        sequences=pd.DataFrame({"id": [f"s{i}" for i in range(4)], "fold_0": FOLD}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        sequence_roles={"fold_0": "split"},
        track_roles={"strand": "strand"},
    ).split("fold_0")
    in_memory = _training(_tiny(), memory)
    preview = in_memory.preview()
    assert preview["compatibility"]["status"] == "pending"
    assert "held in memory" in preview["export_blockers"][0]
    assert {"loader.memory_store", "partitions.membership"} <= {
        item["check"] for item in preview["compatibility"]["pending"]
    }

    live_loss = _training(_tiny(), data, rexp.TrainingTask("peak_regression", loss=torch.nn.MSELoss())).preview()
    assert "borrows a live MSELoss loss" in live_loss["export_blockers"][0]


def test_borrowed_module_is_never_moved_copied_or_changed(data: Data, guarded: Callable[[], None]) -> None:
    module = create_dilated_cnn(list(TRACKS), input_length=LENGTH, output_bins=1, **ARCHITECTURE, **TINY)
    module.eval()
    before = {name: (tensor, tensor.clone()) for name, tensor in module.state_dict(keep_vars=True).items()}
    model = Model.from_module(module)
    guarded()
    preview = _training(model, data, config="finetune").preview()
    assert preview["components"]["model"]["origin"] == "module"
    assert model.module is module and not module.training
    for name, tensor in module.state_dict(keep_vars=True).items():
        original, copy = before[name]
        assert tensor is original and tensor.device == copy.device
        torch.testing.assert_close(tensor, copy)


def test_snapshots_are_detached_from_caller_objects(data: Data, tmp_path: Path) -> None:
    checkpoint = tmp_path / "unloaded.ckpt"
    checkpoint.write_bytes(b"")
    freezing = {"unfreeze_groups": ["head"]}
    augment: list[Any] = [{"stochastic_shift": {"max_shift": 1}}]
    training = _training(
        Model("dilated_cnn", checkpoint=checkpoint), data, freezing=freezing, augment=augment, output_dir=tmp_path / "r"
    )
    before = training.preview()
    freezing["unfreeze_groups"].append("backbone")
    augment[0]["stochastic_shift"]["max_shift"] = 9
    augment.append("reverse_complement")
    after = training.preview()
    assert after["config"] == before["config"]
    assert after["config"]["finetuning"]["freezing"] == {"unfreeze_groups": ["head"]}
    assert after["config"]["data"]["augmentations"] == [{"stochastic_shift": {"max_shift": 1}}]


def test_multi_species_data_and_wrong_inputs_fail(tmp_path: Path) -> None:
    store = _store(tmp_path / "two.zarr")
    make_store(store, species="mouse", n_sequences=2, input_length=LENGTH, track_ids=("m0",), seed=1)
    with pytest.raises(ValueError, match="supports one species"):
        rexp.Training(model=_tiny(), data=Data(store), task="peak_regression")
    with pytest.raises(TypeError, match="model must be a regrex.Model"):
        rexp.Training(model=object(), data=Data(store), task="peak_regression")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="inference recipe"):
        rexp.Training(model=_tiny(), data=Data(store), task=rexp.InferenceTask("predict"))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Regressions: setup declarations, adaptation and overrides
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_adaptation", [None, "head", "output_tracks"])
@pytest.mark.parametrize("setup_adaptation", ["adapter", "output_tracks", "both"])
def test_model_replaces_setup_provided_model_declarations(
    data: Data, tmp_path: Path, guarded: Callable[[], None], model_adaptation: str | None, setup_adaptation: str
) -> None:
    checkpoint = tmp_path / "unloaded.ckpt"
    checkpoint.write_bytes(b"never read")
    setup_finetuning: dict[str, Any] = {
        "freezing": {"freeze_groups": ["backbone"]},
        "pretrained_model": "${setup_checkpoint}",
    }
    if setup_adaptation in ("adapter", "both"):
        setup_finetuning["adapter"] = {"_target_": "regrex.models.head_adapters.GenericHeadAdapter"}
    if setup_adaptation in ("output_tracks", "both"):
        setup_finetuning["output_tracks"] = ["setup_only"]
    lab = _write(
        tmp_path / "lab",
        "training",
        "custom",
        {
            "defaults": [{"/trainer": "default"}, {"/optimizer": "adam"}, {"/scheduler": "warmup"}, "_self_"],
            "finetuning": setup_finetuning,
        },
        package="_global_",
    )
    model_params = (
        {}
        if model_adaptation is None
        else {model_adaptation: "dilated_cnn_logits" if model_adaptation == "head" else list(TRACKS)}
    )
    model = Model("dilated_cnn", checkpoint=checkpoint, **model_params)
    guarded()
    training = _training(model, data, config="custom", config_dirs=[lab], output_dir=tmp_path / "run")
    preview = training.preview()
    finetuning = preview["config"]["finetuning"]
    assert finetuning["freezing"] == {"freeze_groups": ["backbone"]}
    assert finetuning["pretrained_model"]["name"] == str(checkpoint)
    if model_adaptation == "head":
        assert finetuning["adapter"]["_target_"] == "regrex.models.head_adapters.DilatedCNNAdapter"
    else:
        assert "adapter" not in finetuning
    if model_adaptation == "output_tracks":
        assert finetuning["output_tracks"] == list(TRACKS)
    else:
        assert "output_tracks" not in finetuning
    path = training.to_yaml(tmp_path / "training.yaml")
    replayed = rexp.Training.from_yaml(path)
    assert replayed.preview()["config"] == preview["config"]
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()


@pytest.mark.parametrize("reference", ["loss", "metrics", "name", "target_array", "requires", "all"])
def test_exported_task_retains_root_interpolation_dependencies(
    data: Data, tmp_path: Path, guarded: Callable[[], None], reference: str
) -> None:
    loss = {"_target_": "torch.nn.MSELoss"}
    metrics = {"train_metrics": [], "val_metrics": []}
    metadata = {"name": "external", "target_array": "target", "requires": {"data": {}, "model": {}, "augment": {}}}
    task_metadata = {
        key: f"${{metadata.{key}}}" if reference in (key, "all") else value for key, value in metadata.items()
    }
    lab = _write(
        tmp_path / "lab",
        "task",
        "references",
        {
            "loss_recipe": loss,
            "metric_recipe": metrics,
            "metadata": metadata,
            "loss": "${loss_recipe}" if reference in ("loss", "all") else loss,
            "metrics": "${metric_recipe}" if reference in ("metrics", "all") else metrics,
            "task": {**task_metadata, "trainer": "task-only metadata"},
        },
        package="_global_",
    )
    task = Task("references", config_dirs=[lab])
    guarded()
    training = _training(_tiny(), data, task, config_dirs=[lab], output_dir=tmp_path / "run")
    path = training.to_yaml(tmp_path / "references.yaml")
    written = yaml.safe_load(path.read_text())
    assert written["loss"] == ("${loss_recipe}" if reference in ("loss", "all") else loss)
    assert written["metrics"] == ("${metric_recipe}" if reference in ("metrics", "all") else metrics)
    assert written["task"] == {**task_metadata, "trainer": "task-only metadata"}
    replayed = rexp.Training.from_yaml(path)
    before, after = training.preview(), replayed.preview()
    assert after["config"] == before["config"]
    assert after["components"]["task"] == before["components"]["task"]
    # Model binding provenance can change on replay; task checks must not.
    for section in ("failures", "missing", "deferred", "pending"):
        assert after["compatibility"][section] == before["compatibility"][section]
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()

    # Keeping resolution context must not hide invalid references in edited exports.
    dependency = (
        "loss_recipe" if reference in ("loss", "all") else "metric_recipe" if reference == "metrics" else "metadata"
    )
    del written[dependency]
    path.write_text(yaml.safe_dump(written))
    with pytest.raises(ValueError, match="must resolve within the task config"):
        rexp.Training.from_yaml(path)


def _loader_config(root: Path, checkpoint: Path) -> Path:
    return _write(
        root,
        "checkpoint",
        "shared",
        {"_target_": "regrex.models.checkpoint_utils.load_lightning_checkpoint", "checkpoint_path": str(checkpoint)},
    )


@pytest.mark.parametrize("training_dirs", ["colliding", "missing"])
def test_checkpoint_config_keeps_the_models_resolution_on_replay(
    data: Data, tmp_path: Path, training_dirs: str
) -> None:
    first, second = tmp_path / "first.ckpt", tmp_path / "second.ckpt"
    model_dirs = [_loader_config(tmp_path / "a", first)]
    dirs = [_loader_config(tmp_path / "b", second)] if training_dirs == "colliding" else []
    model = Model("dilated_cnn", checkpoint="shared", config_dirs=model_dirs)
    training = _training(model, data, config_dirs=dirs, output_dir=tmp_path / "run")
    assert training.preview()["config"]["finetuning"]["pretrained_model"]["checkpoint_path"] == str(first)

    path = training.to_yaml(tmp_path / "shared.yaml")
    written = yaml.safe_load(path.read_text())
    assert written["finetuning"]["pretrained_model"]["checkpoint_path"] == str(first)
    assert not any("checkpoint@finetuning.pretrained_model" in entry for entry in written["defaults"][:-2])
    replayed = rexp.Training.from_yaml(path)
    assert replayed.preview()["config"]["finetuning"]["pretrained_model"]["checkpoint_path"] == str(first)
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()


def test_model_config_resolved_elsewhere_is_not_exportable(data: Data, tmp_path: Path) -> None:
    lab = _write(tmp_path / "lab", "model", "lab_cnn", {"defaults": ["dilated_cnn", "_self_"], **TINY})
    training = _training(Model("lab_cnn", config_dirs=[lab]), data, output_dir=tmp_path / "run")
    blockers = training.preview()["export_blockers"]
    assert "model config 'lab_cnn'" in blockers[0] and "resolve differently or not at all" in blockers[0]
    with pytest.raises(ValueError, match="lab_cnn"):
        training.to_yaml(tmp_path / "lab.yaml")
    assert _training(Model("lab_cnn", config_dirs=[lab]), data, config_dirs=[lab]).preview()["exportable"]


def test_obligations_follow_the_loss_after_overrides(data: Data, tmp_path: Path) -> None:
    counts = _data(tmp_path / "counts.zarr", kind="counts")
    task = rexp.TrainingTask("peak_regression_poisson", loss={"_target_": "torch.nn.PoissonNLLLoss", "log_input": True})
    log_space = _training(_tiny(), counts, task, output_dir=tmp_path / "log")
    assert "predictions.nonnegative" not in {item["check"] for item in log_space.preview()["compatibility"]["pending"]}

    rates = _training(_tiny(), counts, task, overrides=["loss.log_input=false"], output_dir=tmp_path / "rate")
    pending = rates.preview()["compatibility"]["pending"]
    assert "predictions.nonnegative" in {item["check"] for item in pending}
    replayed = rexp.Training.from_yaml(rates.to_yaml(tmp_path / "rate.yaml"))
    assert replayed.preview()["compatibility"]["pending"] == pending


def test_selection_without_a_required_partition_fails(data: Data, tmp_path: Path) -> None:
    train_only = _training(_tiny(), data.select(sequences=["human_0", "human_1"])).preview()
    failure = _rules(train_only, "failures")["data.partitions"]
    assert failure["reason"] == "the selected rows have no val rows under the chosen split (train=2, val=0, test=0)"
    assert "partitions.membership" not in {item["check"] for item in train_only["compatibility"]["pending"]}

    store = _store(tmp_path / "chroms.zarr", split=False)  # rows on chr1..chr4
    split = {"method": "chromosome", "train_chroms": "auto", "val_chroms": ["chr3"], "test_chroms": ["chr4"]}
    chromosomes = Data(config="single_species", zarr_root=store, species="human", split_config=split)
    whole = _training(_tiny(), chromosomes).preview()
    assert _rules(whole, "passed")["data.partitions"]["reason"] == "selected rows per partition: train=2, val=1, test=1"
    held_out = _training(_tiny(), chromosomes.select(sequences=["human_0", "human_3"])).preview()
    reason = _rules(held_out, "failures")["data.partitions"]["reason"]
    assert reason == "the selected rows have no val rows under the chosen split (train=1, val=0, test=1)"


def test_overrides_and_yaml_cannot_enable_two_stages(data: Data, tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="enables two-stage training"):
        _training(_tiny(), data, overrides=["+two_stage={enabled:true}"])
    with pytest.raises(ValueError, match="configures finetuning, but"):
        _training(_tiny(), data, overrides=["+finetuning.freezing={unfreeze_groups:[head]}"])
    path = _training(_tiny(), data, output_dir=tmp_path / "run").to_yaml(tmp_path / "run.yaml")
    written = yaml.safe_load(path.read_text())
    written["two_stage"] = {"enabled": True, "second_stage_lr": 1e-5, "second_stage_epochs": 2}
    path.write_text(yaml.safe_dump(written, sort_keys=False))
    with pytest.raises(NotImplementedError, match="enables two-stage training"):
        rexp.Training.from_yaml(path)


def test_input_shorter_than_the_receptive_field_fails_from_metadata(data: Data, guarded: Callable[[], None]) -> None:
    module = create_dilated_cnn(
        list(TRACKS), input_length=LENGTH, output_bins=1, **ARCHITECTURE, **{**TINY, "n_dil_layers": 4}
    )
    guarded()
    declared = _training(Model("dilated_cnn"), data).preview()
    # A declaration's own geometry rules report it, as Model(..., data=) would raise.
    failure = _rules(declared, "failures")["binding.model"]
    assert f"input_length={LENGTH} bp is below the architectural minimum {FULL_MINIMUM} bp" in failure["reason"]
    assert declared["compatibility"]["status"] == "incompatible"

    live = _training(Model.from_module(module), data, config="finetune").preview()
    assert "needs input_length >= 61 bp" in _rules(live, "failures")["binding.min_input_length"]["reason"]
    assert _rules(_training(_tiny(), data).preview(), "passed")["binding.min_input_length"]["reason"] == (
        "input_length=32 >= the model's minimum 5 bp"
    )


class _CutMinimumModel(TinyEncoderModel):
    """The tiny encoder backbone (minimum 64 bp) with its own 16 bp minimum at the ``encoder`` cut point."""

    cut_points = MappingProxyType(
        {
            "encoder": CutPoint(
                bin_size=8, channels=4, constraints=ModelConstraints("profile", min_input_length=16), freezing={}
            )
        }
    )


def test_head_at_a_cut_point_is_bound_by_the_cut_point_minimum(data: Data) -> None:
    """A head at a cut point runs only the layers up to it: the backbone's deeper minimum does not apply.

    The Data is 32 bp, below the backbone's 64 bp floor and above the cut point's 16 bp floor
    (the AlphaGenome case: a 281 bp MPRA head at the encoder, under the transformer's 2,048 bp floor).
    """
    head = {
        "_target_": "regrex.models.readout_head.ScalarReadoutHead",
        "attach": "encoder",
        "pooling": {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": 4},
    }
    attached, _ = attach_head(_CutMinimumModel(list(TRACKS)), head, num_tracks=len(TRACKS), input_length=LENGTH)
    attached.target_names = list(TRACKS)
    assert attached.cut_point.constraints is not None and attached.cut_point.constraints.min_input_length == 16

    preview = _training(Model.from_module(attached), data, task="mpra_regression", config="finetune").preview()
    assert not _rules(preview, "failures"), _rules(preview, "failures")
    assert _rules(preview, "passed")["binding.min_input_length"]["reason"] == (
        f"input_length={LENGTH} >= the model's minimum 16 bp"
    )


# ---------------------------------------------------------------------------
# Kept learned outputs (output_tracks)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source", ["bare", "headed", "unbiased"])
def test_output_selection_survives_binding_export_and_the_cli_module(tmp_path: Path, source: str) -> None:
    from regrex.models.lightning_module import BaseLightningModule
    from tests.api import test_model_output_adaptation as adaptation

    bare = adaptation._save_bare(tmp_path / "bare.ckpt")
    checkpoint = {
        "bare": bare,
        "headed": adaptation._save_headed(tmp_path / "headed.ckpt", bare),
        "unbiased": adaptation._save_bare(tmp_path / "unbiased.ckpt", dense_bias=False),
    }[source]
    names = ["C", "A", "B"]  # a full permutation
    data = _data(tmp_path / "abc.zarr", tracks=tuple(names))
    model = Model("dilated_cnn", checkpoint=checkpoint, output_tracks=names)
    training = _training(model, data, output_dir=tmp_path / "run")
    preview = training.preview()
    assert "binding.model" not in _rules(preview, "failures")
    assert preview["config"]["finetuning"]["output_tracks"] == names
    assert "adapter" not in preview["config"]["finetuning"]

    path = training.to_yaml(tmp_path / "selected.yaml")
    assert yaml.safe_load(path.read_text())["finetuning"]["output_tracks"] == names
    replayed = rexp.Training.from_yaml(path)
    assert replayed._model._state.declaration.output_tracks == tuple(names)
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()

    # The CLI's module rebuilds the same learned rows from the canonical finetuning config.
    finetuning = OmegaConf.to_container(training._composition.config.finetuning, resolve=True)
    cli = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=names,
        model_config={},
        finetuning_config={key: value for key, value in finetuning.items() if key != "freezing"},
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
        input_length=LENGTH,
    ).model.eval()
    expected = model._build(seed=0).eval()
    sequences = torch.randint(0, 4, (3, LENGTH), generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(cli(sequences), expected(sequences))
    assert cli.target_names == names


def test_output_selection_that_disagrees_with_the_data_fails_binding(tmp_path: Path) -> None:
    from tests.api import test_model_output_adaptation as adaptation

    checkpoint = adaptation._save_bare(tmp_path / "bare.ckpt")
    data = _data(tmp_path / "ac.zarr", tracks=("A", "C"))
    model = Model("dilated_cnn", checkpoint=checkpoint, output_tracks=["C", "A"])
    failure = _rules(_training(model, data).preview(), "failures")["binding.model"]
    assert "output_tracks" in failure["reason"]


@pytest.mark.parametrize(
    "override",
    [
        "+finetuning.output_tracks=[C,A,B]",
        "finetuning.adapter={_target_:x}",
        "finetuning.pretrained_model.name=other.ckpt",
        "finetuning=null",
        "data.selection=null",
    ],
)
def test_overrides_cannot_change_what_the_model_or_data_sets(tmp_path: Path, override: str) -> None:
    # Export writes these from the Model and Data, so an accepted override would change the
    # composed run but not the YAML, and a run's saved hyperparameters but not its weights.
    from tests.api import test_model_output_adaptation as adaptation

    checkpoint = adaptation._save_bare(tmp_path / "bare.ckpt")
    data = _data(tmp_path / "abc.zarr", tracks=("A", "B", "C"))
    with pytest.raises(ValueError, match="which the Model, Data or task sets"):
        _training(Model("dilated_cnn", checkpoint=checkpoint), data, overrides=[override])
