"""Typed recipes: family separation, construction, normalization, YAML replay and filtered discovery."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import hydra.utils
import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from hydra.errors import MissingConfigException

import regrex.models._model_declaration as model_declaration
from regrex import Data, Model, Task
from regrex._config import _ConfigContext
from regrex.api import _config_context
from regrex.data.annotation_access import add_annotation_variable
from regrex.data.target_storage import publish_target_metadata
from regrex.experiments import InferenceTask, TrainingTask
from regrex.experiments._recipes import _as_recipe
from tests.data.store_helpers import make_sequence_only_store, make_store

TRAINING = [
    "mpra_regression",
    "peak_regression",
    "peak_regression_poisson",
    "profile_regression",
    "profile_regression_multinomial",
    "sequence_classification",
]
INFERENCE = ["dilated_cnn_embeddings", "predict"]
INFERENCE_REPRS = [f"InferenceTask({name!r})" for name in INFERENCE]
INTERPRETATION = [
    "contributions",
    "embeddings",
    "genomic_region",
    "marginalization",
    "saturation_mutagenesis",
    "seqlets",
]
DILATED_CNN_TARGETS = ["regrex.models.dilated_cnn.create_dilated_cnn", "regrex.models.dilated_cnn.DilatedCNN"]


@pytest.fixture(autouse=True)
def isolated_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config_context, "_default_context", _ConfigContext())


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def lab(tmp_path: Path) -> Path:
    """External presets: an inference runner reuse, an interpretation method and a capability claim."""
    directory = tmp_path / "lab"
    _write(directory / "method" / "lab" / "fast_embed.yaml", "# @package method\nname: dilated_cnn_embeddings\n")
    _write(directory / "method" / "lab_contrib.yaml", "# @package method\nname: contributions\nn_sequences: 2\n")
    return directory


# ---------------------------------------------------------------------------
# Construction and family separation
# ---------------------------------------------------------------------------
def test_training_task_is_the_task_declaration() -> None:
    task = TrainingTask("peak_regression")
    assert isinstance(task, Task)
    assert task.preview() == Task("peak_regression").preview()
    assert repr(task) == "TrainingTask('peak_regression')"
    assert repr(Task("peak_regression")) == "Task('peak_regression')"
    assert [repr(t) for t in TrainingTask.list()] == [f"TrainingTask({name!r})" for name in TRAINING]
    assert repr(TrainingTask(loss="mse", metrics="scalar_regression")) == "TrainingTask(<inline>)"


def test_training_task_keeps_task_override_and_ownership_rules(tmp_path: Path) -> None:
    callbacks = {"visualize_tracks": None, "extra": {"_target_": "lab.Callback"}}
    forward = TrainingTask("peak_regression", callbacks=callbacks, loss="poisson", target_array="target__norm")
    backward = TrainingTask("peak_regression", target_array="target__norm", loss="poisson", callbacks=callbacks)
    assert forward.preview() == backward.preview()
    config = forward.preview()["config"]
    assert list(config["callbacks"]) == ["correlation_heatmap", "visualize_tracks", "extra"]  # type: ignore[index]
    assert config["callbacks"]["visualize_tracks"] is None  # type: ignore[index]
    with pytest.raises(TypeError, match="'callbacks' cannot be None"):
        TrainingTask("peak_regression", callbacks=None)

    loss = torch.nn.PoissonNLLLoss()
    borrowed = TrainingTask("peak_regression", loss=loss)
    assert borrowed.loss is loss
    assert borrowed.preview()["exportable"] is False
    with pytest.raises(ValueError, match="not exportable"):
        borrowed.to_yaml(tmp_path / "borrowed.yaml")
    captured = TrainingTask("peak_regression", config_dirs=[])
    assert captured._context == Task("peak_regression", config_dirs=[])._context


def test_inference_recipes_declare_their_contract() -> None:
    predict = InferenceTask("predict")
    assert predict.requires == {"data": {}, "model": {}}
    assert predict.preview() == {
        "config": {
            "method": {
                "name": "predict",
                "recipe": {"family": "inference", "output": "predictions", "requires": {"data": {}, "model": {}}},
            }
        },
        "requires": {"data": {}, "model": {}},
        "exportable": True,
    }
    embeddings = InferenceTask("dilated_cnn_embeddings", pooling="mean")
    method = embeddings.preview()["config"]["method"]  # type: ignore[index]
    assert method["pooling"] == "mean"
    assert method["recipe"]["representation"] == "pre_head"
    assert method["recipe"]["pooling"] == ["mean"]
    assert "layer" not in method
    assert embeddings.requires == {"data": {}, "model": {"target": DILATED_CNN_TARGETS}}
    assert embeddings.preview() == InferenceTask("dilated_cnn_embeddings").preview()
    assert repr(embeddings) == "InferenceTask('dilated_cnn_embeddings')"


def test_embedding_execution_checks_stay_pending() -> None:
    checks = {o.check: o.reason for o in InferenceTask("dilated_cnn_embeddings")._obligations()}
    assert set(checks) == {
        "inputs.model_geometry",
        "embeddings.representation",
        "embeddings.pooling",
        "embeddings.rows",
    }
    assert "before the output head" in checks["embeddings.representation"]
    assert "content-mask" in checks["embeddings.pooling"]
    assert {o.check for o in InferenceTask("predict")._obligations()} == {"inputs.model_geometry"}


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: InferenceTask("dilated_cnn_embeddings", pooling="max"), ValueError, "unsupported pooling 'max'"),
        (lambda: InferenceTask("dilated_cnn_embeddings", pooling=None), ValueError, "unsupported pooling None"),
        (lambda: InferenceTask("dilated_cnn_embeddings", layer="model.transformer"), TypeError, "Unknown option"),
        (lambda: InferenceTask("dilated_cnn_embeddings", poolng="mean"), TypeError, "Did you mean 'pooling'"),
        (lambda: InferenceTask("dilated_cnn_embeddings", recipe={}), TypeError, "Unknown option"),
        (lambda: InferenceTask("predict", pooling="mean"), TypeError, "valid options are \\[\\]"),
        (lambda: InferenceTask("predict", name="dilated_cnn_embeddings"), TypeError, "Unknown option"),
        (lambda: TrainingTask("peak_regression", pooling="mean"), TypeError, "Unknown Task parameter"),
        (lambda: InferenceTask("peak_regression"), TypeError, "is a task/ preset, not a method/ preset"),
        (lambda: TrainingTask("predict"), TypeError, "is a method/ preset, not a task/ preset"),
        (lambda: Task("dilated_cnn_embeddings"), TypeError, "is a method/ preset"),
        (lambda: InferenceTask("contributions"), TypeError, "not an inference recipe"),
        (lambda: InferenceTask("embeddings"), TypeError, "not an inference recipe"),
        (lambda: InferenceTask("missing_recipe"), MissingConfigException, "missing_recipe"),
        (lambda: InferenceTask(Path("predict")), TypeError, "config option name"),  # type: ignore[arg-type]
    ],
)
def test_wrong_family_options_and_values_fail(
    make: object, error: type[Exception], match: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(error, match=match):
        make()  # type: ignore[operator]
    assert caplog.messages


def test_normalization_has_one_constructor_path() -> None:
    assert _as_recipe("predict", InferenceTask).preview() == InferenceTask("predict").preview()
    assert _as_recipe("peak_regression", TrainingTask).preview() == TrainingTask("peak_regression").preview()
    assert isinstance(_as_recipe("peak_regression", TrainingTask), TrainingTask)
    declared = [TrainingTask("mpra_regression"), Task("mpra_regression"), InferenceTask("predict")]
    assert _as_recipe(declared[0], TrainingTask) is declared[0]
    assert _as_recipe(declared[1], TrainingTask) is declared[1]
    assert _as_recipe(declared[2], InferenceTask) is declared[2]
    with pytest.raises(TypeError, match="is an inference recipe; this operation needs a TrainingTask"):
        _as_recipe(declared[2], TrainingTask)
    with pytest.raises(TypeError, match="is a training recipe; this operation needs a InferenceTask"):
        _as_recipe(declared[1], InferenceTask)
    with pytest.raises(TypeError, match="is a method/ preset"):
        _as_recipe("predict", TrainingTask)
    with pytest.raises(TypeError, match="task must be a InferenceTask or a preset name"):
        _as_recipe({"name": "predict"}, InferenceTask)


# ---------------------------------------------------------------------------
# Discovery separation and external presets
# ---------------------------------------------------------------------------
def test_discovery_separates_families_on_external_paths(lab: Path) -> None:
    assert [repr(r) for r in InferenceTask.list()] == [f"InferenceTask({name!r})" for name in INFERENCE]
    listed = InferenceTask.list(config_dirs=[lab])
    assert [r.preview()["config"]["method"]["name"] for r in listed] == [  # type: ignore[index]
        "dilated_cnn_embeddings",
        "dilated_cnn_embeddings",  # lab/fast_embed
        "predict",
    ]
    reused = InferenceTask("lab/fast_embed", config_dirs=[lab])
    # The canonical preset supplies the omitted option and capability metadata.
    assert reused.preview() == InferenceTask("dilated_cnn_embeddings").preview()
    assert not any("contributions" in repr(r) for r in listed)
    assert all(repr(t).startswith("TrainingTask(") for t in TrainingTask.list(config_dirs=[lab]))
    with pytest.raises(TypeError, match="not an inference recipe"):
        InferenceTask("lab_contrib", config_dirs=[lab])


@pytest.mark.parametrize(
    ("text", "error", "match"),
    [
        ("name: contributions\nrecipe:\n  family: inference\n", TypeError, "only a bundled inference preset"),
        ("name: lab_runner\nrecipe:\n  family: inference\n", TypeError, "only a bundled inference preset"),
        ("name: predict\nrecipe:\n  family: inference\n  output: embeddings\n", ValueError, "fixed by the bundled"),
        ("name: predict\nbatch_size: 4\n", ValueError, "unknown keys \\['batch_size'\\]"),
        ("name: dilated_cnn_embeddings\npooling: max\n", ValueError, "unsupported pooling 'max'"),
    ],
)
def test_external_presets_cannot_claim_or_change_capability(
    tmp_path: Path, text: str, error: type[Exception], match: str
) -> None:
    _write(tmp_path / "method" / "claim.yaml", "# @package method\n" + text)
    with pytest.raises(error, match=match):
        InferenceTask("claim", config_dirs=[tmp_path])
    # Discovery does not skip a preset that claims or reuses an inference capability.
    with pytest.raises(error, match=match):
        InferenceTask.list(config_dirs=[tmp_path])


def test_interpretation_presets_have_no_recipe_metadata() -> None:
    root = Path(__file__).resolve().parents[2] / "conf" / "method"
    assert sorted(p.stem for p in root.glob("*.yaml")) == sorted(INFERENCE + INTERPRETATION)
    for name in INTERPRETATION:
        assert "recipe:" not in (root / f"{name}.yaml").read_text()


# ---------------------------------------------------------------------------
# YAML replay
# ---------------------------------------------------------------------------
def test_yaml_round_trip_and_cross_family_loading(lab: Path, tmp_path: Path) -> None:
    inference = InferenceTask("lab/fast_embed", config_dirs=[lab])
    path = inference.to_yaml(tmp_path / "embed.yaml")
    replayed = InferenceTask.from_yaml(path)
    assert replayed.preview() == inference.preview()
    assert replayed._context == inference._context
    training = TrainingTask("peak_regression", loss="poisson")
    task_path = training.to_yaml(tmp_path / "task.yaml")
    assert TrainingTask.from_yaml(task_path).preview() == training.preview()
    assert isinstance(TrainingTask.from_yaml(task_path), TrainingTask)

    with pytest.raises(TypeError, match="holds an inference recipe; load it with InferenceTask.from_yaml"):
        Task.from_yaml(path)
    with pytest.raises(TypeError, match="holds a training task; load it with TrainingTask.from_yaml"):
        InferenceTask.from_yaml(task_path)
    tampered = tmp_path / "tampered.yaml"
    tampered.write_text(path.read_text().replace("pooling: mean", "pooling: max", 1))
    with pytest.raises(ValueError, match="unsupported pooling 'max'"):
        InferenceTask.from_yaml(tampered)
    tampered.write_text("hydra:\n  searchpath: []\nmethod:\n  name: contributions\n")
    with pytest.raises(TypeError, match="not an inference recipe"):
        InferenceTask.from_yaml(tampered)


# ---------------------------------------------------------------------------
# Filtered discovery from metadata only
# ---------------------------------------------------------------------------
def _store(tmp_path: Path, *, kind: str | None, output_bins: int, strand: list[str] | None = None) -> str:
    store = str(tmp_path / "data.zarr")
    make_store(store, output_bins=output_bins, track_ids=("t0", "t1"))
    if kind is not None:
        publish_target_metadata(store, "human", {"target": {"kind": kind}})
    if strand is not None:
        add_annotation_variable(store, "human", "tracks", "strand", strand, description="strand", role="strand")
    return store


@pytest.fixture
def no_values_or_builds(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a switch that makes stored value reads, sequence annotations, builds or weight loads fail."""
    original = zarr.Array.__getitem__

    def guarded(self: zarr.Array, selection: object) -> object:
        if self.name.rsplit("/", 1)[-1] in {"seq", "target", "id"}:
            raise AssertionError(f"discovery read {self.name}")
        return original(self, selection)

    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("discovery built or loaded a component")

    def arm() -> None:
        monkeypatch.setattr(zarr.Array, "__getitem__", guarded)
        monkeypatch.setattr(Data, "sequences", property(forbidden))
        monkeypatch.setattr(model_declaration, "_materialize", forbidden)
        monkeypatch.setattr(hydra.utils, "instantiate", forbidden)
        monkeypatch.setattr(torch, "load", forbidden)

    return arm


def test_filtered_training_discovery(
    tmp_path: Path, no_values_or_builds: Callable[[], None], caplog: pytest.LogCaptureFixture
) -> None:
    scalar = Model("dilated_cnn")
    profile = Model("enformer")
    counts_profile = Data(_store(tmp_path, kind="counts", output_bins=4))
    undeclared = Data(_store(tmp_path / "u", kind=None, output_bins=1))
    no_values_or_builds()
    assert [repr(t) for t in TrainingTask.list(model=scalar)] == [
        "TrainingTask('mpra_regression')",
        "TrainingTask('peak_regression')",
        "TrainingTask('peak_regression_poisson')",
        "TrainingTask('sequence_classification')",
    ]
    assert [repr(t) for t in TrainingTask.list(model=profile)] == [
        "TrainingTask('profile_regression')",
        "TrainingTask('profile_regression_multinomial')",
    ]
    assert [repr(t) for t in TrainingTask.list(data=counts_profile, model=profile)] == [
        "TrainingTask('profile_regression')",
        "TrainingTask('profile_regression_multinomial')",
    ]
    assert TrainingTask.list(data=counts_profile, model=scalar) == []

    caplog.clear()
    with caplog.at_level(logging.INFO):
        kept = Task.list(data=undeclared)
    assert kept == []
    report = next(m for m in caplog.messages if m.startswith("Task('peak_regression'): excluded"))
    assert "UNKNOWN (undeclared) requires.data.target_kind [human]" in report
    assert "publish_target_metadata" in report


def test_filtered_inference_discovery_needs_no_targets(tmp_path: Path, no_values_or_builds: Callable[[], None]) -> None:
    data = Data(_store(tmp_path, kind=None, output_bins=1))
    dilated_cnn, enformer = Model("dilated_cnn"), Model("enformer")
    no_values_or_builds()
    assert [repr(r) for r in InferenceTask.list(data=data)] == [
        "InferenceTask('dilated_cnn_embeddings')",
        "InferenceTask('predict')",
    ]
    assert [repr(r) for r in InferenceTask.list(model=dilated_cnn, data=data)] == [
        "InferenceTask('dilated_cnn_embeddings')",
        "InferenceTask('predict')",
    ]
    assert [repr(r) for r in InferenceTask.list(model=enformer)] == ["InferenceTask('predict')"]


def test_sequence_only_discovery_lists_inference_and_excludes_training(
    tmp_path: Path, no_values_or_builds: Callable[[], None], caplog: pytest.LogCaptureFixture
) -> None:
    """Data without measured targets keeps inference recipes; supervised ones are excluded, not crashed."""
    seq = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int8)
    sequences = pd.DataFrame({"id": ["s0", "s1"]})
    stored = Data(make_sequence_only_store(tmp_path / "seq.zarr", seq=seq, sequences=sequences))
    memory = Data.from_arrays(seq, sequences=sequences, species="human")
    no_values_or_builds()
    for data in (stored, memory):
        assert [repr(r) for r in InferenceTask.list(data=data)] == INFERENCE_REPRS
        caplog.clear()
        with caplog.at_level(logging.INFO):
            assert TrainingTask.list(data=data) == []
        report = next(m for m in caplog.messages if m.startswith("TrainingTask('peak_regression'): excluded"))
        assert "FAIL task.target_array [human]" in report
        assert "sequence-only" in report
        # Strand is not applicable without tracks, so it is never reported as undeclared.
        assert "reverse_complement" not in report


def test_mixed_species_discovery_fails_only_the_sequence_only_species(
    tmp_path: Path, no_values_or_builds: Callable[[], None], caplog: pytest.LogCaptureFixture
) -> None:
    path = _store(tmp_path, kind="counts", output_bins=4)
    make_sequence_only_store(path, species="mouse")
    mixed, profile = Data(path), Model("enformer")
    no_values_or_builds()
    assert [repr(r) for r in InferenceTask.list(data=mixed)] == INFERENCE_REPRS
    with caplog.at_level(logging.INFO):
        assert TrainingTask.list(data=mixed, model=profile) == []
    report = next(m for m in caplog.messages if m.startswith("TrainingTask('profile_regression'): excluded"))
    assert "FAIL task.target_array [mouse]" in report
    assert "[human]" not in report
    # The supervised species alone keeps its recipes; the absent axis still raises on access.
    assert [repr(t) for t in TrainingTask.list(data=mixed.select(species="human"), model=profile)] == [
        "TrainingTask('profile_regression')",
        "TrainingTask('profile_regression_multinomial')",
    ]
    with pytest.raises(ValueError, match=r"\[mouse\] is sequence-only"):
        _ = mixed.select(species="mouse").tracks


def test_borrowed_live_module_is_identified_by_its_class(no_values_or_builds: Callable[[], None]) -> None:
    """A borrowed module has no config ``_target_``; its class identifies the architecture."""
    from tests.api.test_model import _tiny_cnn

    borrowed = Model.from_module(_tiny_cnn(["t0"]))
    no_values_or_builds()
    assert [repr(r) for r in InferenceTask.list(model=borrowed)] == [
        "InferenceTask('dilated_cnn_embeddings')",
        "InferenceTask('predict')",
    ]


def test_filters_reject_other_objects_before_discovery() -> None:
    with pytest.raises(TypeError, match="model must be a regrex.Model"):
        TrainingTask.list(model="dilated_cnn")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="data must be a regrex.Data"):
        InferenceTask.list(data=pd.DataFrame())  # type: ignore[arg-type]


def test_class_order_uses_selected_track_ids(tmp_path: Path, no_values_or_builds: Callable[[], None]) -> None:
    store = str(tmp_path / "classes.zarr")
    make_store(store, output_bins=1, track_ids=("low", "mid", "high"))
    publish_target_metadata(store, "human", {"target": {"kind": "categorical", "class_order": ["low", "mid", "high"]}})
    add_annotation_variable(store, "human", "tracks", "strand", [".", ".", "."], description="strand", role="strand")
    data = Data(store)
    reordered, subset = data.select(tracks=["high", "low", "mid"]), data.select(tracks=["low", "high"])
    no_values_or_builds()
    assert [repr(t) for t in Task.list(data=data)] == ["Task('sequence_classification')"]
    assert Task.list(data=reordered) == []
    assert Task.list(data=subset) == []


def test_root_exposes_the_experiments_namespace() -> None:
    import regrex

    assert regrex.experiments.InferenceTask is InferenceTask
    assert "experiments" in regrex.__all__
