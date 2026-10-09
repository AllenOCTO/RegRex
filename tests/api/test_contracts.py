"""Public contracts, not tests of a working data/composition/training runtime."""

from __future__ import annotations

import inspect
import logging
import math
import pickle
import subprocess
import sys
from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, asdict, fields, replace
from pathlib import Path
from types import ModuleType

import pytest
import torch

import regrex
from regrex import (
    Data,
    Model,
    TargetMetadata,
    Task,
    TrainingExperiment,
    TrainingResult,
    TrainingStageResult,
)

PUBLIC_EXPORTS = (
    "Data",
    "TargetMetadata",
    "Model",
    "Task",
    "TrainingExperiment",
    "TrainingResult",
    "TrainingStageResult",
    "set_config_dirs",
)
LEGACY_MODULES = ("evaluation", "generating", "hub", "models", "training", "utils")
MODULE_EXPORTS = (*LEGACY_MODULES, "experiments")


def test_plain_root_import_is_dependency_light() -> None:
    script = """
import importlib.abc
import sys

class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "torch", "numpy", "pandas", "xarray", "hydra", "omegaconf",
            "lightning", "pytorch_lightning", "torchmetrics", "wandb",
            "enformer_pytorch", "borzoi_pytorch", "alphagenome_pytorch",
        }:
            raise AssertionError(f"Runtime dependency imported: {fullname}")

sys.meta_path.insert(0, BlockRuntime())
import regrex
assert "regrex.api" not in sys.modules
assert not any(name.startswith(("regrex.api.", "regrex._config")) for name in sys.modules)
for name in ("evaluation", "experiments", "generating", "hub", "models", "training", "utils"):
    assert "regrex." + name not in sys.modules
    assert name in dir(regrex)
"""
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False)
    assert completed.returncode == 0, completed.stderr


def test_public_exports_and_dir() -> None:
    import regrex.api

    assert set(regrex.__all__) == set(PUBLIC_EXPORTS + MODULE_EXPORTS)
    assert set(regrex.api.__all__) == set(PUBLIC_EXPORTS)
    listed = dir(regrex)
    assert set(regrex.__all__) <= set(listed)
    assert "__version__" in listed
    assert all(name in regrex.__all__ or name.startswith("__") for name in listed), listed
    for name in PUBLIC_EXPORTS:
        assert getattr(regrex, name) is getattr(regrex.api, name)


@pytest.mark.parametrize("name", MODULE_EXPORTS)
def test_legacy_module_exports_resolve_and_cache(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType(f"regrex.{name}")
    calls = []

    def import_module(relative_name: str, package: str) -> ModuleType:
        calls.append((relative_name, package))
        return module

    monkeypatch.setitem(regrex.__dict__, name, None)
    monkeypatch.delitem(regrex.__dict__, name)
    monkeypatch.setattr(regrex, "import_module", import_module)
    assert getattr(regrex, name) is module
    assert getattr(regrex, name) is module
    assert calls == [(f".{name}", "regrex")]


@pytest.mark.parametrize("name", PUBLIC_EXPORTS)
def test_api_exports_resolve_lazily_and_cache(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    api = ModuleType("regrex.api")
    exported = type(name, (), {})
    setattr(api, name, exported)
    calls = []

    def import_module(relative_name: str, package: str) -> ModuleType:
        calls.append((relative_name, package))
        return api

    # Record the original entry (or its absence) so the fake cached below is undone afterwards.
    monkeypatch.setitem(regrex.__dict__, name, None)
    monkeypatch.delitem(regrex.__dict__, name)
    monkeypatch.setattr(regrex, "import_module", import_module)
    assert getattr(regrex, name) is exported
    assert getattr(regrex, name) is exported
    assert calls == [(".api", "regrex")]


@pytest.mark.parametrize("name", ("models", "Data"))
def test_lazy_exports_do_not_hide_missing_dependencies(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_dependency(relative_name: str, package: str) -> ModuleType:
        raise ModuleNotFoundError("required_dependency", name="required_dependency")

    monkeypatch.setattr(regrex, "import_module", missing_dependency)
    with pytest.raises(ModuleNotFoundError, match="required_dependency"):
        regrex.__getattr__(name)
    with pytest.raises(AttributeError, match="unknown_export"):
        regrex.__getattr__("unknown_export")


@pytest.mark.parametrize(
    ("constructor", "names", "positional"),
    [
        (Data, ("path", "config", "config_dirs", "config_params"), ("path",)),
        (
            Model,
            ("config", "data", "checkpoint", "checkpoint_source", "head", "config_dirs", "config_params"),
            ("config",),
        ),
        (Task, ("config", "config_dirs", "config_params"), ("config",)),
    ],
)
def test_component_constructor_signatures(
    constructor: type, names: tuple[str, ...], positional: tuple[str, ...]
) -> None:
    parameters = inspect.signature(constructor).parameters
    assert tuple(parameters) == names
    for name, parameter in parameters.items():
        expected = inspect.Parameter.KEYWORD_ONLY
        if name in positional:
            expected = inspect.Parameter.POSITIONAL_OR_KEYWORD
        elif name == "config_params":
            expected = inspect.Parameter.VAR_KEYWORD
        assert parameter.kind is expected
        assert parameter.annotation is not inspect.Parameter.empty
        if name == "config_dirs":
            assert parameter.default is inspect.signature(TrainingExperiment).parameters["config"].default
        elif name == "checkpoint_source":
            assert parameter.default == "auto"
        elif name != "config_params":
            assert parameter.default is (inspect.Parameter.empty if constructor is Model and name == "config" else None)


def test_training_signature_requires_task_and_preserves_omission() -> None:
    signature = inspect.signature(TrainingExperiment)
    parameters = signature.parameters
    assert tuple(parameters) == (
        "model",
        "data",
        "task",
        "config",
        "config_dirs",
        "split",
        "max_epochs",
        "batch_size",
        "learning_rate",
        "num_workers",
        "augment",
        "seed",
        "name",
        "output_dir",
        "resume",
        "overrides",
    )
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())
    assert all(p.annotation is not inspect.Parameter.empty for p in parameters.values())
    for name in ("model", "data", "task"):
        assert parameters[name].default is inspect.Parameter.empty
    assert parameters["model"].annotation == "Model"
    assert parameters["data"].annotation == "Data"
    assert parameters["task"].annotation == "Task | str"
    assert parameters["resume"].annotation == "Literal['auto'] | Literal[False] | str | Path"
    assert parameters["resume"].default == "auto"
    assert parameters["overrides"].default == ()
    omitted = parameters["config"].default
    assert omitted is not None
    assert repr(omitted) == "<omitted>"
    for name in tuple(parameters)[3:-2]:
        assert parameters[name].default is omitted

    omitted_binding = signature.bind(model=object(), data=object(), task="example")
    null_binding = signature.bind(model=object(), data=object(), task="example", split=None, seed=None)
    omitted_binding.apply_defaults()
    null_binding.apply_defaults()
    assert omitted_binding.arguments["split"] is omitted
    assert omitted_binding.arguments["seed"] is omitted
    assert null_binding.arguments["split"] is None
    assert null_binding.arguments["seed"] is None
    with pytest.raises(TypeError, match="task"):
        TrainingExperiment(model=object.__new__(Model), data=object.__new__(Data))


@pytest.mark.parametrize("transform", (copy, deepcopy, lambda value: pickle.loads(pickle.dumps(value))))
def test_omission_survives_copy_and_pickle(transform: Callable[[object], object]) -> None:
    omitted = inspect.signature(TrainingExperiment).parameters["max_epochs"].default
    assert transform(omitted) is omitted
    assert transform({"max_epochs": omitted, "seed": None}) == {"max_epochs": omitted, "seed": None}


def test_omission_is_falsey_but_distinct_from_none() -> None:
    omitted = inspect.signature(TrainingExperiment).parameters["max_epochs"].default
    assert not omitted
    assert omitted is not None


def test_config_directory_setter_signature() -> None:
    signature = inspect.signature(regrex.set_config_dirs)
    assert tuple(signature.parameters) == ("config_dirs",)
    parameter = signature.parameters["config_dirs"]
    assert parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameter.default is inspect.Parameter.empty
    assert parameter.annotation == "Sequence[str | Path]"
    assert signature.return_annotation == "None"


@pytest.mark.parametrize(
    ("owner", "method"),
    [
        (Data, None),
        (Model, None),
        (Task, None),
        (TrainingExperiment, None),
        (Task, "list"),
    ],
)
def test_config_directory_overrides_preserve_omission_and_explicit_order(owner: type, method: str | None) -> None:
    signature = inspect.signature(owner if method is None else getattr(owner, method))
    parameter = signature.parameters["config_dirs"]
    omitted = inspect.signature(TrainingExperiment).parameters["config"].default
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is omitted
    assert parameter.annotation == "Sequence[str | Path] | _Omitted"
    binding = signature.bind_partial()
    binding.apply_defaults()
    assert binding.arguments["config_dirs"] is omitted
    for directories in ([], ["lab/z", Path("lab/a")]):
        binding = signature.bind_partial(config_dirs=directories)
        binding.apply_defaults()
        assert binding.arguments["config_dirs"] is directories


def test_task_yaml_factory_signature() -> None:
    signature = inspect.signature(Task.from_yaml)
    assert tuple(signature.parameters) == ("path",)
    assert signature.parameters["path"].annotation == "str | Path"
    assert signature.parameters["path"].default is inspect.Parameter.empty
    assert signature.return_annotation == "Task"


def test_task_metrics_are_declared_as_configs_only() -> None:
    assert inspect.signature(Task.metrics.fget).return_annotation == "str | Mapping[str, object]"


@pytest.mark.parametrize("name", ("training_config", "provenance"))
def test_model_checkpoint_metadata_properties_are_nullable(name: str) -> None:
    attribute = getattr(Model, name)
    assert isinstance(attribute, property)
    assert attribute.fset is None
    assert inspect.signature(attribute.fget).return_annotation == "Mapping[str, object] | None"
    assert inspect.signature(Model.config.fget).return_annotation == "Mapping[str, object]"


def test_data_method_signatures() -> None:
    arrays = inspect.signature(Data.from_arrays).parameters
    assert tuple(arrays) == (
        "seq",
        "targets",
        "tracks",
        "sequences",
        "species",
        "target_metadata",
        "duplicate_sequence_policy",
        "sequence_roles",
        "track_roles",
    )
    # Sequences and species are always required; targets and everything that describes them are optional.
    required = {name for name, p in arrays.items() if p.default is inspect.Parameter.empty}
    assert required == {"seq", "sequences", "species"}
    for name in ("targets", "tracks", "target_metadata"):
        assert arrays[name].default is None
    assert arrays["seq"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert arrays["targets"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert arrays["tracks"].kind is inspect.Parameter.KEYWORD_ONLY
    assert arrays["sequences"].kind is inspect.Parameter.KEYWORD_ONLY
    assert arrays["species"].kind is inspect.Parameter.KEYWORD_ONLY
    assert arrays["target_metadata"].kind is inspect.Parameter.KEYWORD_ONLY
    assert arrays["duplicate_sequence_policy"].kind is inspect.Parameter.KEYWORD_ONLY
    assert arrays["duplicate_sequence_policy"].annotation == "Literal['auto', 'allow', 'reject']"
    assert arrays["duplicate_sequence_policy"].default == "auto"
    for name, role in (("sequence_roles", "split"), ("track_roles", "strand")):
        assert arrays[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert arrays[name].annotation == f"Mapping[str, Literal['{role}']] | _Omitted"
        assert repr(arrays[name].default) == "<omitted>"
    selection = inspect.signature(Data.select).parameters
    assert tuple(selection) == ("self", "species", "tracks", "sequences")
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None for p in tuple(selection.values())[1:])
    seq = inspect.signature(Data.seq).parameters
    assert tuple(seq) == ("self", "ids", "as_str")
    assert seq["ids"].default is None
    assert seq["as_str"].default is False
    target = inspect.signature(Data.target).parameters
    assert tuple(target) == ("self", "tracks", "sequences", "array")
    assert target["tracks"].default is target["sequences"].default is None
    assert target["array"].default == "target"
    preview = inspect.signature(Data.preview)
    assert tuple(preview.parameters) == ("self",)
    assert preview.return_annotation == "Mapping[str, object]"
    description = inspect.signature(Data.describe)
    assert tuple(description.parameters) == ("self", "num_workers")
    assert description.parameters["num_workers"].kind is inspect.Parameter.KEYWORD_ONLY
    assert description.parameters["num_workers"].default == 0
    assert description.return_annotation == "pd.DataFrame"


def test_target_metadata_requires_kind_and_allows_categorical_class_order() -> None:
    assert TargetMetadata.__required_keys__ == frozenset({"kind"})
    assert TargetMetadata.__optional_keys__ == frozenset({"class_order"})


def test_load_model_signatures_preserve_default_selection() -> None:
    for result_type in (TrainingStageResult, TrainingResult):
        signature = inspect.signature(result_type.load_model)
        assert tuple(signature.parameters) == ("self", "checkpoint")
        assert signature.parameters["checkpoint"].default == "best"
        assert signature.parameters["checkpoint"].annotation == "Literal['best', 'last'] | str | Path"


@pytest.mark.parametrize(
    ("method", "names", "returns"),
    [
        (
            Data.from_arrays,
            (
                "seq",
                "targets",
                "tracks",
                "sequences",
                "species",
                "target_metadata",
                "duplicate_sequence_policy",
                "sequence_roles",
                "track_roles",
            ),
            "Data",
        ),
        (Data.select, ("self", "species", "tracks", "sequences"), "Data"),
        (Data.isel, ("self", "tracks", "sequences"), "Data"),
        (Data.load, ("self",), "Data"),
        (Data.to_zarr, ("self", "path"), "Data"),
        (Model.from_checkpoint, ("path", "checkpoint_source"), "Model"),
        (Model.from_module, ("module",), "Model"),
        (Task.list, ("model", "data", "config_dirs"), "list[Task]"),
        (Task.preview, ("self",), "Mapping[str, object]"),
        (Task.to_yaml, ("self", "path"), "Path"),
        (TrainingExperiment.from_yaml, ("path",), "TrainingExperiment"),
        (TrainingExperiment.preview, ("self",), "Mapping[str, object]"),
        (TrainingExperiment.to_yaml, ("self", "path"), "Path"),
        (TrainingExperiment.run, ("self",), "TrainingResult"),
        (TrainingStageResult.load_model, ("self", "checkpoint"), "Model"),
        (TrainingResult.load_model, ("self", "checkpoint"), "Model"),
    ],
)
def test_method_names_and_return_contracts(method: Callable[..., object], names: tuple[str, ...], returns: str) -> None:
    signature = inspect.signature(method)
    assert tuple(signature.parameters) == names
    assert signature.return_annotation == returns
    assert all(
        p.annotation is not inspect.Parameter.empty for name, p in signature.parameters.items() if name != "self"
    )


def test_experiments_namespace_exports_only_implemented_recipes() -> None:
    import regrex.experiments as rexp

    assert rexp.__all__ == ["InferenceTask", "TrainingTask"]
    assert regrex.experiments is rexp
    for name in ("Training", "Inference", "UnfreezeStage", "Task"):
        assert not hasattr(rexp, name)
    assert issubclass(rexp.TrainingTask, Task)
    signature = inspect.signature(rexp.InferenceTask)
    assert list(signature.parameters) == ["config", "config_dirs", "options"]
    assert signature.parameters["config"].default is inspect.Parameter.empty
    for recipe in (rexp.TrainingTask, rexp.InferenceTask):
        assert not hasattr(recipe, "run")
        parameters = inspect.signature(recipe.list).parameters
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())
        assert parameters["model"].default is parameters["data"].default is None


def test_task_discovery_and_forbidden_surfaces() -> None:
    parameters = inspect.signature(Task.list).parameters
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())
    assert parameters["model"].default is parameters["data"].default is None
    for name in ("compatible", "describe", "registry", "register"):
        assert not hasattr(Task, name)
    for name in ("build", "fit", "train", "__getattr__"):
        assert not hasattr(Model, name)
    assert inspect.signature(Model.from_module).parameters["module"].annotation == "BaseModel"


def test_unsupported_operations_are_logged_and_do_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "never-created" / "output.yaml"
    # Bypass failing constructors solely to check the unsupported method contracts.
    data = object.__new__(Data)
    model = object.__new__(Model)
    experiment = object.__new__(TrainingExperiment)
    stage = TrainingStageResult(metrics={}, config={}, provenance={}, artifacts={}, best_checkpoint=path)
    result = TrainingResult(
        model=model,
        metrics={},
        stages={"final": stage},
        config={},
        provenance={},
        artifacts={},
        best_checkpoint=path,
    )
    operations = (
        lambda: TrainingExperiment(model=model, data=data, task="example"),
        lambda: TrainingExperiment.from_yaml(path),
        lambda: data.load(),
        lambda: data.to_zarr(path),
        lambda: data.to_xarray(),
        lambda: data.describe(),
        lambda: experiment.preview(),
        lambda: experiment.to_yaml(path),
        lambda: experiment.output_dir,
        lambda: experiment.run(),
        lambda: stage.load_model(),
        lambda: result.load_model(),
    )
    for operation in operations:
        caplog.clear()
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(NotImplementedError, match="contract-only scaffolding") as error,
        ):
            operation()
        assert str(error.value) in caplog.messages
    assert not list(tmp_path.iterdir())


def test_result_records_preserve_supplied_state_and_shallow_snapshots(tmp_path: Path) -> None:
    model = object.__new__(Model)
    metrics = {"val__loss": 0.25}
    config = {"trainer": {"max_epochs": 2}, "data": {"num_workers": 0}, "seed": 7}
    provenance = {"state": "final", "device": "cpu"}
    artifacts = {"config": tmp_path / "resolved.yaml"}
    best = tmp_path / "best.ckpt"
    last = tmp_path / "last.ckpt"
    stage = TrainingStageResult(
        metrics=metrics,
        config=config,
        provenance=provenance,
        artifacts=artifacts,
        best_checkpoint=best,
        last_checkpoint=last,
    )
    stages = {"probe": stage}
    result = TrainingResult(
        model=model,
        metrics=metrics,
        stages=stages,
        config=config,
        provenance=provenance,
        artifacts=artifacts,
        best_checkpoint=best,
        last_checkpoint=last,
    )
    assert result.model is model
    assert result.stages["probe"] is stage
    assert result.best_checkpoint == stage.best_checkpoint == best
    assert result.last_checkpoint == stage.last_checkpoint == last
    assert result.best_checkpoint != result.last_checkpoint
    assert result.config == config
    assert result.provenance == provenance
    assert result.artifacts == artifacts
    assert next(field for field in fields(TrainingResult) if field.name == "model").type == "Model"

    metrics["val__loss"] = 100.0
    config["seed"] = 99
    provenance["device"] = "changed"
    artifacts.clear()
    stages.clear()
    for record in (stage, result):
        assert record.metrics["val__loss"] == 0.25
        assert record.config["seed"] == 7
        assert record.provenance["device"] == "cpu"
        assert record.artifacts == {"config": tmp_path / "resolved.yaml"}
        assert record.config["trainer"] is config["trainer"]
        with pytest.raises(FrozenInstanceError):
            record.best_checkpoint = last
        with pytest.raises(TypeError):
            record.metrics["val__loss"] = 1.0
    assert result.stages == {"probe": stage}
    assert not list(tmp_path.iterdir())


def test_stage_checkpoints_can_be_absent() -> None:
    stage = TrainingStageResult(metrics={}, config={}, provenance={}, artifacts={})
    assert stage.best_checkpoint is None
    assert stage.last_checkpoint is None
    assert stage.artifacts == {}


@pytest.fixture
def training_result(tmp_path: Path) -> TrainingResult:
    probe = TrainingStageResult(
        metrics={"val__loss": 0.5},
        config={"stage": "probe"},
        provenance={"stage": "probe"},
        artifacts={"checkpoint": tmp_path / "probe.ckpt"},
        best_checkpoint=tmp_path / "probe.ckpt",
    )
    final = TrainingStageResult(
        metrics={"val__loss": 0.25},
        config={"stage": "final"},
        provenance={"stage": "final"},
        artifacts={"checkpoint": tmp_path / "final.ckpt"},
        best_checkpoint=tmp_path / "final.ckpt",
        last_checkpoint=tmp_path / "last.ckpt",
    )
    return TrainingResult(
        model=object.__new__(Model),
        metrics=final.metrics,
        stages={"z_probe": probe, "a_final": final},
        config={"stages": ["probe", "final"], "seed": 7},
        provenance={"completed_stages": ["probe", "final"]},
        artifacts={"probe": probe.best_checkpoint, "final": final.best_checkpoint},
        best_checkpoint=final.best_checkpoint,
        last_checkpoint=final.last_checkpoint,
    )


def test_training_result_preserves_named_stage_order_and_whole_execution(training_result: TrainingResult) -> None:
    result = training_result
    assert tuple(result.stages) == ("z_probe", "a_final")
    final = result.stages["a_final"]
    assert result.metrics == final.metrics
    assert result.best_checkpoint == final.best_checkpoint
    assert result.last_checkpoint == final.last_checkpoint
    assert result.config == {"stages": ["probe", "final"], "seed": 7}
    assert result.provenance == {"completed_stages": ["probe", "final"]}
    assert result.artifacts == {
        "probe": result.stages["z_probe"].best_checkpoint,
        "final": final.best_checkpoint,
    }


def test_training_result_requires_best_checkpoint(training_result: TrainingResult) -> None:
    parameters = inspect.signature(TrainingResult).parameters
    assert parameters["best_checkpoint"].default is inspect.Parameter.empty
    assert parameters["best_checkpoint"].annotation == "Path"
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters.values())
    with pytest.raises(TypeError, match="best_checkpoint"):
        TrainingResult(
            model=training_result.model,
            metrics=training_result.metrics,
            stages=training_result.stages,
            config={},
            provenance={},
            artifacts={},
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"stages": {}}, "at least one"),
        ({"best_checkpoint": None}, "best_checkpoint"),
        ({"best_checkpoint": Path("other.ckpt")}, "best_checkpoint"),
        ({"last_checkpoint": None}, "last_checkpoint"),
        ({"last_checkpoint": Path("other.ckpt")}, "last_checkpoint"),
        ({"metrics": {}}, "metrics"),
        ({"metrics": {"val__loss": 1.0}}, "metrics"),
    ],
)
def test_training_result_rejects_inconsistent_outputs(
    training_result: TrainingResult,
    changes: dict[str, object],
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match=message) as error:
        replace(training_result, **changes)
    assert str(error.value) in caplog.messages


def test_training_result_rejects_final_stage_without_best(training_result: TrainingResult) -> None:
    final = replace(training_result.stages["a_final"], best_checkpoint=None)
    with pytest.raises(ValueError, match="best_checkpoint"):
        replace(training_result, stages={"a_final": final})


def test_training_result_accepts_absent_final_last_checkpoint(training_result: TrainingResult) -> None:
    final = replace(training_result.stages["a_final"], last_checkpoint=None)
    result = replace(training_result, stages={"a_final": final}, last_checkpoint=None)
    assert result.last_checkpoint is None


def test_training_result_compares_tensor_metrics_without_ambiguous_truth(training_result: TrainingResult) -> None:
    metrics = torch.tensor([0.25, 0.5])
    final = replace(training_result.stages["a_final"], metrics={"val__loss": metrics})
    result = replace(training_result, stages={"a_final": final}, metrics={"val__loss": metrics.clone()})
    torch.testing.assert_close(result.metrics["val__loss"], metrics)
    for different in (torch.tensor([0.25, 1.0]), torch.tensor([0.25]), 0.25):
        with pytest.raises(ValueError, match="metrics"):
            replace(result, metrics={"val__loss": different})


@pytest.mark.parametrize(
    ("final_metric", "overall_metric", "matches"),
    [
        (float("nan"), float("nan"), True),
        (float("nan"), 0.5, False),
        (0.5, float("nan"), False),
        (0.5, math.nextafter(0.5, math.inf), False),
        (torch.tensor(float("nan")), torch.tensor(float("nan")), True),
        (
            torch.tensor([float("nan"), 0.5, math.inf, -math.inf]),
            torch.tensor([float("nan"), 0.5, math.inf, -math.inf]),
            True,
        ),
        (torch.tensor([float("nan"), 0.5]), torch.tensor([0.5, float("nan")]), False),
        (
            torch.tensor([float("nan"), 0.5], dtype=torch.float64),
            torch.tensor([float("nan"), math.nextafter(0.5, math.inf)], dtype=torch.float64),
            False,
        ),
        (torch.tensor([float("nan")]), torch.tensor([[float("nan")]]), False),
        (torch.tensor([float("nan"), math.inf]), torch.tensor([float("nan"), -math.inf]), False),
        (torch.tensor([float("nan"), 0.5]), torch.tensor([0.5, 0.5]), False),
        (float("nan"), torch.tensor(float("nan")), False),
    ],
)
def test_training_result_nan_metric_consistency(
    training_result: TrainingResult,
    final_metric: float | torch.Tensor,
    overall_metric: float | torch.Tensor,
    matches: bool,
) -> None:
    final = replace(training_result.stages["a_final"], metrics={"val__corr": final_metric})
    if matches:
        result = replace(training_result, stages={"a_final": final}, metrics={"val__corr": overall_metric})
        assert result.metrics["val__corr"] is overall_metric
    else:
        with pytest.raises(ValueError, match="metrics"):
            replace(training_result, stages={"a_final": final}, metrics={"val__corr": overall_metric})


@pytest.mark.parametrize("record_type", (TrainingStageResult, TrainingResult))
def test_result_records_use_identity_equality_with_tensor_metrics(
    record_type: type[TrainingStageResult] | type[TrainingResult], training_result: TrainingResult
) -> None:
    metrics = torch.tensor([0.25, 0.5])
    stage = replace(training_result.stages["a_final"], metrics={"val__loss": metrics})
    result = replace(training_result, stages={"a_final": stage}, metrics=stage.metrics)
    record = result if record_type is TrainingResult else stage
    cloned = replace(record, metrics={"val__loss": metrics.clone()})
    copied = deepcopy(record)
    if isinstance(record, TrainingResult):
        # Keep model identity equal so it cannot hide comparisons of tensor metrics.
        copied = replace(copied, model=record.model)

    assert record == record
    assert not (record != record)
    for other in (cloned, copied):
        torch.testing.assert_close(other.metrics["val__loss"], metrics)
        assert other.metrics["val__loss"] is not metrics
        assert not (record == other)
        assert record != other


@pytest.mark.parametrize("record_type", (TrainingStageResult, TrainingResult))
def test_result_records_are_explicitly_unhashable(
    record_type: type[TrainingStageResult] | type[TrainingResult], training_result: TrainingResult
) -> None:
    record = training_result if record_type is TrainingResult else training_result.stages["a_final"]
    assert record_type.__hash__ is None
    with pytest.raises(TypeError, match="unhashable"):
        hash(record)


@pytest.mark.parametrize("transform", (deepcopy, lambda value: pickle.loads(pickle.dumps(value))))
def test_result_records_round_trip_with_read_only_mappings(
    training_result: TrainingResult, transform: Callable[[object], object]
) -> None:
    for record in (training_result, training_result.stages["a_final"]):
        restored = transform(record)
        assert restored is not record
        assert type(restored) is type(record)
        for field in fields(record):
            value = getattr(record, field.name)
            restored_value = getattr(restored, field.name)
            if isinstance(value, Mapping):
                if field.name == "stages":
                    assert tuple(restored_value) == tuple(value)
                    for name, stage in value.items():
                        restored_stage = restored_value[name]
                        assert restored_stage is not stage
                        for stage_field in fields(stage):
                            assert getattr(restored_stage, stage_field.name) == getattr(stage, stage_field.name)
                else:
                    assert restored_value == value
                assert restored_value is not value
                with pytest.raises(TypeError):
                    restored_value["new"] = object()
        assert restored.best_checkpoint == record.best_checkpoint
        with pytest.raises(FrozenInstanceError):
            restored.best_checkpoint = Path("other.ckpt")
    restored = transform(training_result)
    restored.config["stages"].append("extra")
    assert training_result.config["stages"] == ["probe", "final"]
    assert restored.stages["a_final"].metrics == training_result.metrics


def test_result_records_support_asdict(training_result: TrainingResult) -> None:
    for record in (training_result, training_result.stages["a_final"]):
        converted = asdict(record)
        assert isinstance(converted, dict)
        assert set(converted) == {field.name for field in fields(record)}
        assert converted["metrics"] == record.metrics
        assert converted["config"] == record.config
        assert converted["best_checkpoint"] == record.best_checkpoint
    converted = asdict(training_result)
    converted["config"]["stages"].append("extra")
    assert training_result.config["stages"] == ["probe", "final"]
    assert tuple(converted["stages"]) == ("z_probe", "a_final")
