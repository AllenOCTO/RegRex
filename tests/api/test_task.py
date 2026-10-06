"""Task declarations: composition, inline pieces, discovery, preview and YAML replay."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import MissingConfigException
from omegaconf import OmegaConf

import regrex
from regrex import Task
from regrex._config import _ConfigContext
from regrex.api import _config_context

BUNDLED_TASKS = [
    "mpra_regression",
    "peak_regression",
    "peak_regression_poisson",
    "profile_regression",
    "profile_regression_multinomial",
    "sequence_classification",
]
PEAK_REQUIRES = {
    "data": {"target_kind": ["continuous", "counts"], "output_bins": 1},
    "model": {"output": "scalar"},
    "augment": {"reverse_complement": {"stranded": False}},
}
# The smallest complete requirement declaration: every section present, one rule.
MINIMAL_REQUIRES = {"data": {"output_bins": 1}, "model": {}, "augment": {}}
MINIMAL_REQUIRES_YAML = "  requires:\n    data:\n      output_bins: 1\n    model: {}\n    augment: {}\n"
# Targets in a module that does not exist: importing or instantiating any recipe fails.
MISSING_MODULE = "lab_missing_module"
METRIC_RECIPES = {"train_metrics": [{"_target_": f"{MISSING_MODULE}.Metric"}], "val_metrics": []}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _lab(root: Path, name: str) -> Path:
    """Create a config directory whose ``lab_task`` loss records *name*."""
    directory = root / name
    _write(directory / "loss" / "lab_loss.yaml", f"_target_: {MISSING_MODULE}.Loss\nsource: {name}\n")
    _write(
        directory / "task" / "lab_task.yaml",
        "# @package _global_\n"
        "defaults:\n  - /loss: lab_loss\n  - /metrics: scalar_regression\n"
        "  - /callbacks@callbacks.visualize_tracks: visualize_tracks\n  - _self_\n"
        f"callbacks:\n  lab:\n    _target_: {MISSING_MODULE}.Callback\n    seed: ${{seed}}\n"
        f"lab_setting: 1\ntask:\n  name: lab_task\n  target_array: target__{name}\n  weighting: 2\n",
    )
    return directory


@pytest.fixture(autouse=True)
def isolated_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config_context, "_default_context", _ConfigContext())


@pytest.fixture
def labs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    return _lab(tmp_path, "lab_a"), _lab(tmp_path, "lab_b")


def test_named_task_composes_task_owned_components_lazily() -> None:
    task = Task("peak_regression")
    config = task.preview()["config"]

    assert task.loss == {"_target_": "regrex.losses.CosineMSELogLoss", "max_weight": 1.0, "multiplier": 1000.0}
    assert [entry["_target_"] for entry in task.metrics["val_metrics"]][:2] == [
        "regrex.training.metrics.MaskedMeanAbsoluteError",
        "regrex.training.metrics.MaskedMeanSquaredError",
    ]
    assert list(config["callbacks"]) == ["correlation_heatmap", "visualize_tracks"]
    assert config["callbacks"]["visualize_tracks"]["seed"] == "${seed}"
    assert task.target_array == "target"
    assert task.requires == PEAK_REQUIRES
    assert task.preview()["requires"] == PEAK_REQUIRES
    assert task.preview()["exportable"] is True
    assert repr(task) == "Task('peak_regression')"


def test_bundled_presets_declare_requirements_and_missing_ones_stay_explicit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tasks = Task.list()
    assert [repr(task) for task in tasks] == [f"Task({name!r})" for name in BUNDLED_TASKS]
    for task in tasks:
        assert task.preview()["requires"] == task.requires
        assert set(task.requires) == {"data", "model", "augment"}
    assert Task("peak_regression").requires == PEAK_REQUIRES

    inline = Task(loss="mse", metrics="scalar_regression")
    assert inline.preview()["requires"] is None
    assert "task" not in inline.preview()["config"]
    with caplog.at_level(logging.ERROR), pytest.raises(LookupError, match="no declared requirements") as error:
        _ = inline.requires
    assert str(error.value) in caplog.messages


def test_filtered_discovery_fails_before_discovery_or_data_access(caplog: pytest.LogCaptureFixture) -> None:
    class Untouchable:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"Task.list read {name}")

    for filters in ({"model": Untouchable()}, {"data": Untouchable()}):
        caplog.clear()
        # An invalid config_dirs would fail capture; the filter must fail first.
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(NotImplementedError, match="filtering is not implemented") as error,
        ):
            Task.list(config_dirs=None, **filters)  # type: ignore[arg-type]
        assert str(error.value) in caplog.messages


def test_recipes_are_never_imported_or_instantiated(labs: tuple[Path, Path], tmp_path: Path) -> None:
    lab_a, _ = labs
    task = Task("lab_task", config_dirs=[lab_a], metrics=METRIC_RECIPES)
    inline = Task(loss={"_target_": f"{MISSING_MODULE}.Loss"}, metrics=METRIC_RECIPES, config_dirs=[lab_a])

    for declaration in (task, inline, *Task.list(config_dirs=[lab_a])):
        declaration.preview()
        Task.from_yaml(declaration.to_yaml(tmp_path / "task.yaml")).preview()
    assert MISSING_MODULE not in sys.modules


def test_inline_tasks_accept_named_components_and_recipe_mappings() -> None:
    task = Task(
        loss="mse",
        metrics=METRIC_RECIPES,
        callbacks={"tracks": "visualize_tracks", "custom": {"_target_": f"{MISSING_MODULE}.Callback"}},
        target_array="target__norm",
    )
    config = task.preview()["config"]

    assert task.loss == {"_target_": "torch.nn.MSELoss", "reduction": "mean"}
    assert task.metrics == METRIC_RECIPES
    assert config["callbacks"]["tracks"]["_target_"] == "regrex.training.callbacks.VisualizeTracksCallback"
    assert list(config["callbacks"]) == ["tracks", "custom"]
    assert config["task"] == {"target_array": "target__norm"}
    assert task.preview()["requires"] is None
    assert repr(task) == "Task(<inline>)"


def test_caller_overrides_replace_components_and_keep_unnamed_callbacks() -> None:
    loss_recipe = {"_target_": f"{MISSING_MODULE}.Loss", "alpha": 0.5}
    task = Task(
        "peak_regression",
        loss=loss_recipe,
        metrics="classification_multiclass",
        callbacks={"visualize_tracks": None, "extra": {"_target_": f"{MISSING_MODULE}.Callback"}},
        target_array="target__norm",
    )
    config = task.preview()["config"]

    assert task.loss == loss_recipe
    assert task.metrics == Task("sequence_classification").metrics
    assert list(config["callbacks"]) == ["correlation_heatmap", "visualize_tracks", "extra"]
    assert config["callbacks"]["visualize_tracks"] is None
    assert task.target_array == "target__norm"
    assert task.requires == PEAK_REQUIRES


@pytest.mark.parametrize("config", ["peak_regression", "mpra_regression"])
@pytest.mark.parametrize("key", ["loss", "metrics", "callbacks", "name", "target_array", "requires"])
def test_explicit_null_is_rejected_rather_than_treated_as_omission(
    config: str, key: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(TypeError, match=f"{key!r} cannot be None") as error:
        Task(config, **{key: None})
    assert str(error.value) in caplog.messages


def test_explicit_requirements_are_preserved_without_invention() -> None:
    declared = MINIMAL_REQUIRES
    assert Task("mpra_regression", requires=declared).requires == declared
    assert Task("peak_regression", requires=declared).requires == declared
    unconstrained = {"data": {}, "model": {}, "augment": {}}
    assert Task(loss="mse", metrics="scalar_regression", requires=unconstrained).preview()["requires"] == unconstrained


def test_unknown_parameters_fail_with_suggestions_but_external_keys_are_accepted(labs: tuple[Path, Path]) -> None:
    with pytest.raises(TypeError, match=r"Did you mean 'target_array' for 'target_arary'"):
        Task("peak_regression", target_arary="target")
    with pytest.raises(TypeError, match="Unknown Task parameter"):
        Task("peak_regression", weighting=3)
    with pytest.raises(TypeError, match="Unknown Task parameter.*'hydra'"):
        Task("peak_regression", hydra={"searchpath": []})

    task = Task("lab_task", config_dirs=[labs[0]], weighting=3, lab_setting=None)
    config = task.preview()["config"]
    assert config["task"]["weighting"] == 3
    assert config["lab_setting"] is None


@pytest.mark.parametrize(
    ("config", "error", "match"),
    [
        (Path("peak_regression"), TypeError, "config option name"),
        ("exported.yaml", ValueError, "Task.from_yaml"),
        ("peak_regression loss=mse", ValueError, "config option name"),
        ("missing_task", MissingConfigException, "missing_task"),
    ],
)
def test_task_config_must_name_a_task_option(config: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        Task(config)  # type: ignore[arg-type]


def test_inline_tasks_require_loss_and_metrics() -> None:
    with pytest.raises(ValueError, match="no loss recipe"):
        Task(metrics="scalar_regression")
    with pytest.raises(ValueError, match="no metrics recipe"):
        Task(loss="mse")
    with pytest.raises(TypeError, match="task.target_array must be a non-empty string"):
        Task(loss="mse", metrics="scalar_regression", target_array="")
    with pytest.raises(LookupError, match="selects no target array"):
        _ = Task(loss="mse", metrics="scalar_regression").target_array


def test_inputs_and_returned_views_cannot_change_a_declaration() -> None:
    metrics = {"train_metrics": [{"_target_": f"{MISSING_MODULE}.Metric"}], "val_metrics": []}
    requires = {"data": {"output_bins": 1}, "model": {}, "augment": {}}
    task = Task(loss="mse", metrics=metrics, requires=requires)
    metrics["train_metrics"].append({"_target_": "added"})
    requires["data"]["output_bins"] = 2

    task.metrics["train_metrics"].clear()
    task.loss["reduction"] = "sum"
    task.requires["data"]["output_bins"] = 3
    task.preview()["config"]["task"]["requires"] = {}

    assert task.metrics == METRIC_RECIPES
    assert task.loss == {"_target_": "torch.nn.MSELoss", "reduction": "mean"}
    assert task.requires == MINIMAL_REQUIRES


def test_live_loss_keeps_identity_and_blocks_export(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    loss = torch.nn.MSELoss()
    task = Task("peak_regression", loss=loss)
    preview = task.preview()

    assert task.loss is loss
    assert preview["config"]["loss"] is loss
    assert preview["exportable"] is False
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match="not exportable") as error:
        task.to_yaml(tmp_path / "task.yaml")
    assert str(error.value) in caplog.messages
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "params",
    [
        {"metrics": torch.nn.Identity()},
        {"metrics": [torch.nn.Identity()]},
        {"metrics": {"train_metrics": [torch.nn.Identity()], "val_metrics": []}},
        {"metrics": {"val_metrics": [{"_target_": "Metric", "inner": torch.nn.Identity()}]}},
        {"metrics": OmegaConf.create(METRIC_RECIPES), "loss": {"_target_": "Loss", "weight": torch.nn.Identity()}},
        {"metrics": "scalar_regression", "callbacks": {"live": torch.nn.Identity()}},
        {"metrics": "scalar_regression", "requires": {"model": torch.nn.Identity()}},
    ],
)
def test_live_objects_are_rejected_outside_the_top_level_loss(params: dict[str, object]) -> None:
    with pytest.raises(TypeError, match="live Identity object"):
        Task(**{"loss": "mse", **params})


def test_capture_is_not_rebound_by_globals_cwd_or_caller_containers(
    labs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab_a, lab_b = labs
    config_dirs: list[str | Path] = [Path("lab_a")]
    regrex.set_config_dirs([lab_a])
    named = Task("lab_task", config_dirs=config_dirs)
    omitted = Task("lab_task")
    inline = Task(loss="lab_loss", metrics="scalar_regression", config_dirs=config_dirs)

    config_dirs[0] = lab_b
    regrex.set_config_dirs([lab_b])
    monkeypatch.chdir(lab_b)

    for task in (named, omitted, inline):
        assert task.loss["source"] == "lab_a"
        replayed = Task.from_yaml(task.to_yaml(tmp_path / "task.yaml"))
        assert replayed.preview() == task.preview()
        assert OmegaConf.load(tmp_path / "task.yaml").hydra.searchpath == [f"file://{lab_a}"]
    assert Task("lab_task").loss["source"] == "lab_b"


def test_discovery_agrees_with_captured_directories(labs: tuple[Path, Path]) -> None:
    lab_a, _ = labs
    _write(lab_a / "task" / "peak_regression.yaml", "# @package _global_\ntask:\n  name: shadow\n")
    regrex.set_config_dirs([lab_a])

    assert [repr(task) for task in Task.list(config_dirs=[])] == [f"Task({name!r})" for name in BUNDLED_TASKS]
    assert "Task('lab_task')" in [repr(task) for task in Task.list()]
    with pytest.raises(MissingConfigException):
        Task("lab_task", config_dirs=[])
    # A packaged config wins a same-named collision, as in T10.
    assert Task("peak_regression").requires == PEAK_REQUIRES


def test_discovery_does_not_skip_malformed_task_configs(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    _write(
        lab / "task" / "broken.yaml",
        "# @package _global_\ndefaults:\n  - /loss: mse\n  - /metrics: scalar_regression\n  - _self_\n"
        "task:\n  name: broken\n  requires: null\n",
    )
    with pytest.raises(TypeError, match="task.requires must be a mapping"):
        Task.list(config_dirs=[lab])


def test_nested_external_tasks_are_declared_and_discovered(tmp_path: Path) -> None:
    """Regression: ``Task("lab/custom")`` composed, but ``Task.list()`` skipped subgroup configs."""
    lab = tmp_path / "lab"
    defaults = "# @package _global_\ndefaults:\n  - /loss: mse\n  - /metrics: scalar_regression\n  - _self_\n"
    _write(
        lab / "task" / "lab" / "custom.yaml",
        defaults + "task:\n  name: custom\n  target_array: target\n" + MINIMAL_REQUIRES_YAML,
    )
    task = Task("lab/custom", config_dirs=[lab])
    assert task.requires == MINIMAL_REQUIRES

    listed = Task.list(config_dirs=[lab])
    assert len(listed) == len(BUNDLED_TASKS) + 1
    [nested] = [candidate for candidate in listed if repr(candidate) == "Task('custom')"]
    assert nested.preview() == task.preview()

    # A deeper nested config that cannot be declared fails discovery explicitly.
    _write(lab / "task" / "lab" / "deeper" / "broken.yaml", defaults + "task:\n  name: broken\n  requires: null\n")
    with pytest.raises(TypeError, match="task.requires must be a mapping"):
        Task.list(config_dirs=[lab])


def test_structural_interpolations_resolve_within_the_task_config(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    _write(
        lab / "task" / "alias.yaml",
        "# @package _global_\ndefaults:\n  - /loss@library.loss: mse\n  - /metrics@library.metrics: scalar_regression\n"
        "  - /callbacks@library.tracks: visualize_tracks\n  - _self_\n"
        "requirements:\n  data:\n    output_bins: 1\n  model: {}\n  augment: {}\n"
        "loss: ${library.loss}\nmetrics: ${library.metrics}\ncallbacks:\n  tracks: ${library.tracks}\n"
        "task:\n  name: alias\n  requires: ${requirements}\n",
    )
    task = Task("alias", config_dirs=[lab])
    assert [repr(listed) for listed in Task.list(config_dirs=[lab])][0] == "Task('alias')"
    replayed = Task.from_yaml(task.to_yaml(tmp_path / "alias.yaml"))

    for declaration in (task, replayed):
        config = declaration.preview()["config"]
        assert config["task"]["requires"] == "${requirements}"
        assert config["callbacks"]["tracks"] == "${library.tracks}"
        assert declaration.requires == declaration.preview()["requires"] == MINIMAL_REQUIRES
        assert declaration.loss == {"_target_": "torch.nn.MSELoss", "reduction": "mean"}
        assert declaration.metrics == Task("peak_regression").metrics

    _write(
        lab / "task" / "dangling.yaml",
        "# @package _global_\ndefaults:\n  - alias\n  - _self_\ntask:\n  requires: ${runner.requirements}\n",
    )
    with pytest.raises(ValueError, match="task.requires must resolve within the task config"):
        Task("dangling", config_dirs=[lab])
    _write(
        lab / "task" / "null_ref.yaml",
        "# @package _global_\ndefaults:\n  - alias\n  - _self_\nnothing: null\ntask:\n  requires: ${nothing}\n",
    )
    with pytest.raises(TypeError, match="task.requires must be a mapping"):
        Task("null_ref", config_dirs=[lab])


def test_callback_overrides_merge_onto_a_referenced_callbacks_component(tmp_path: Path) -> None:
    lab = tmp_path / "lab"
    _write(
        lab / "task" / "callback_ref.yaml",
        "# @package _global_\ndefaults:\n  - /loss: mse\n  - /metrics: scalar_regression\n"
        "  - /callbacks@library.callbacks.tracks: visualize_tracks\n  - _self_\n"
        "callbacks: ${library.callbacks}\ntask:\n  name: callback_ref\n",
    )
    extra = {"_target_": f"{MISSING_MODULE}.Callback"}
    assert Task("callback_ref", config_dirs=[lab]).preview()["config"]["callbacks"] == "${library.callbacks}"

    merged = Task("callback_ref", config_dirs=[lab], callbacks={"extra": extra})
    callbacks = merged.preview()["config"]["callbacks"]
    assert list(callbacks) == ["tracks", "extra"]
    assert callbacks["tracks"]["seed"] == "${seed}"
    assert Task.from_yaml(merged.to_yaml(tmp_path / "merged.yaml")).preview() == merged.preview()
    disabled = Task("callback_ref", config_dirs=[lab], callbacks={"tracks": None})
    assert disabled.preview()["config"]["callbacks"] == {"tracks": None}

    library = {"callbacks": {"replacement": {"_target_": f"{MISSING_MODULE}.Callback", "seed": "${seed}"}}}
    overrides = {"tracks": None, "extra": extra}
    callbacks_first = Task("callback_ref", config_dirs=[lab], callbacks=overrides, library=library)
    library_first = Task("callback_ref", config_dirs=[lab], library=library, callbacks=overrides)

    assert callbacks_first.preview() == library_first.preview()
    assert callbacks_first.preview()["config"]["callbacks"] == {
        **library["callbacks"],
        "tracks": None,
        "extra": extra,
    }
    assert Task.from_yaml(callbacks_first.to_yaml(tmp_path / "overridden.yaml")).preview() == callbacks_first.preview()

    _write(
        lab / "task" / "callback_dangling.yaml",
        "# @package _global_\ndefaults:\n  - callback_ref\n  - _self_\ncallbacks: ${runner.callbacks}\n",
    )
    with pytest.raises(ValueError, match="callbacks must resolve within the task config"):
        Task("callback_dangling", config_dirs=[lab], callbacks={"extra": extra})


def test_task_config_cannot_add_a_second_search_path(labs: tuple[Path, Path]) -> None:
    lab_a, lab_b = labs
    _write(lab_b / "loss" / "lab_b_only.yaml", "_target_: torch.nn.L1Loss\n")
    _write(
        lab_a / "task" / "sneaky.yaml",
        "# @package _global_\ndefaults:\n  - /loss: lab_b_only\n  - /metrics: scalar_regression\n  - _self_\n"
        f"hydra:\n  searchpath: ['file://{lab_b}']\n",
    )
    with pytest.raises(MissingConfigException, match="lab_b_only"):
        Task("sneaky", config_dirs=[lab_a])


def test_yaml_round_trip_preserves_config_recipes_and_context(labs: tuple[Path, Path], tmp_path: Path) -> None:
    lab_a, lab_b = labs
    task = Task("lab_task", config_dirs=[lab_a, lab_b], callbacks={"visualize_tracks": None})
    path = task.to_yaml(tmp_path / "task.yaml")
    replayed = Task.from_yaml(str(path))

    assert path == tmp_path / "task.yaml"
    assert replayed.preview() == task.preview()
    assert replayed.preview()["config"]["callbacks"]["lab"]["seed"] == "${seed}"
    assert replayed.preview()["config"]["task"]["weighting"] == 2
    assert replayed.target_array == "target__lab_a"
    assert replayed.to_yaml(tmp_path / "again.yaml").read_text() == path.read_text()

    inline = Task(loss="mse", metrics=METRIC_RECIPES, config_dirs=[])
    assert Task.from_yaml(inline.to_yaml(tmp_path / "inline.yaml")).preview() == inline.preview()


def test_replay_uses_the_t10_searchpath_parser(labs: tuple[Path, Path], tmp_path: Path) -> None:
    lab_a, _ = labs
    path = Task("lab_task", config_dirs=[lab_a]).to_yaml(tmp_path / "task.yaml")
    shutil.rmtree(lab_a)
    with pytest.raises(NotADirectoryError):
        Task.from_yaml(path)

    exported = OmegaConf.to_container(OmegaConf.load(path))
    for hydra, error in (
        (None, ValueError),
        ({"searchpath": [], "run": {"dir": "out"}}, ValueError),
        ({"searchpath": ["file://lab_b"]}, ValueError),
        ({"searchpath": "file:///lab"}, TypeError),
    ):
        exported["hydra"] = hydra
        OmegaConf.save(OmegaConf.create(exported), path)
        with pytest.raises(error):
            Task.from_yaml(path)


def test_declarations_have_no_side_effects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    tasks = [Task("peak_regression"), Task(loss="mse", metrics="scalar_regression"), *Task.list()]
    for task in tasks:
        task.preview()
    assert not list(tmp_path.iterdir())
    assert Path(os.getcwd()) == tmp_path
    assert not GlobalHydra.instance().is_initialized()
    with pytest.raises(FileNotFoundError):
        tasks[0].to_yaml(tmp_path / "missing" / "task.yaml")
    assert not list(tmp_path.iterdir())
