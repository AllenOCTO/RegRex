"""Public categorical ``Training.run`` on persisted Data: runtime class-order and mask checks.

Each run is a tiny CPU DilatedCNN. Classes are one-hot target tracks in an explicitly
non-alphabetical ``class_order``; both execution obligations of ``class_axis: tracks`` are
checked against stored data, with valid controls beside every refusal.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import zarr

import regrex as rr
import regrex.experiments as rexp
from regrex.data.storage.annotation_access import add_split, publish_frame
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.utils.sequence_encoding import N_INDEX
from tests.data.store_helpers import make_store, publish_annotations
from tests.experiments.test_training_run import FAMILIES, _changed, _config_dir, _data, _initial, _state
from tests.experiments.test_training_run import _training as _regression_training

CLASSES = ("enh_c", "enh_a", "enh_b")  # not alphabetical: a sorted or inferred order would differ
LABELS = np.array([0, 1, 2, 2, 1, 0, 0, 2, 1, 2, 0, 1])  # 8 train then 4 val rows; each class in both
FOLD = ["train"] * 8 + ["val"] * 4
FAMILY = FAMILIES["dilated_cnn"]
LENGTH = FAMILY.input_length
OVERRIDES = (
    "~logger",
    "trainer.accelerator=cpu",
    "trainer.devices=1",
    "trainer.precision=32",
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    "data.pin_memory=false",
    "matmul_precision=null",
)


def _sequences(**columns: object) -> pd.DataFrame:
    n = len(LABELS)
    frame = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "chromosome": [f"chr{i + 1}" for i in range(n)],
            "start": np.arange(n, dtype=np.int64) * 1000,
            "end": np.arange(n, dtype=np.int64) * 1000 + LENGTH,
        }
    )
    for name, values in columns.items():
        frame[name] = np.asarray(values, dtype=np.int64)
    return frame


def _store(root: Path, name: str, sequences: pd.DataFrame | None = None, *, n_rows: tuple[int, ...] = ()) -> str:
    """A categorical store: one-hot ``(N, 1, 3)`` targets over class tracks, in ``CLASSES`` order."""
    sequences = _sequences() if sequences is None else sequences
    store = make_store(
        root / f"{name}.zarr",
        input_length=LENGTH,
        output_bins=1,
        track_ids=CLASSES,
        sequences=sequences,
        annotations=False,
    )
    group = zarr.open_group(store)["human"]
    group["target"][:] = np.eye(len(CLASSES), dtype=np.float32)[LABELS][:, None, :]
    for row in n_rows:  # real N bases, not fill: written before the annotation records seq hashes
        group["seq"][row] = N_INDEX
    publish_annotations(store, "human", sequences, CLASSES)
    add_split(store, "human", "fold_0", FOLD, description="Synthetic fold.")
    publish_target_metadata(store, "human", {"target": {"kind": "categorical", "class_order": list(CLASSES)}})
    return store


def _open(store: str) -> rr.Data:
    return rr.Data(store).select(species="human").split("fold_0")


def _training(model: rr.Model, data: rr.Data, conf: Path, out: Path, **kwargs) -> rexp.Training:
    defaults = {"max_epochs": 1, "learning_rate": 1e-2, "overrides": OVERRIDES, "batch_size": 4}
    return rexp.Training(
        model=model,
        data=data,
        task="sequence_classification",
        num_workers=0,
        augment=[],
        output_dir=out,
        config_dirs=[conf],
        **{**defaults, **kwargs},
    )


def _logits_config(conf: Path) -> None:
    """``model/tiny_logits.yaml``: the tiny DilatedCNN emitting raw logits itself (no head)."""
    config = yaml.safe_load((conf / "model" / "tiny_dilated_cnn.yaml").read_text())
    (conf / "model" / "tiny_logits.yaml").write_text(yaml.safe_dump({**config, "output_activation": None}))


def _assert_classifier(result, data: rr.Data) -> torch.Tensor:
    """Class identity in order, an equal independent best reload, and the run's validation loss
    and balanced accuracy recomputed from the fixture's own labels on the validation rows."""
    module = result.model.module
    assert list(module.target_names) == list(CLASSES)
    reloaded = result.load_model("best").module
    assert list(reloaded.target_names) == list(CLASSES)
    val_rows = [row for row, split in enumerate(FOLD) if split == "val"]
    seq = torch.as_tensor(data.seq()[val_rows])
    labels = torch.as_tensor(LABELS[val_rows])
    module.eval()
    with torch.no_grad():
        logits = module(seq)
        assert logits.shape == (len(val_rows), 1, len(CLASSES)) and logits.std() > 0
        torch.testing.assert_close(reloaded.eval()(seq), logits)
    # One epoch: the restored best checkpoint is the state the validation epoch scored, so the
    # logged loss must be the cross-entropy of these logits against the original class indices.
    scores = logits[:, 0, :]
    expected_loss = torch.nn.functional.cross_entropy(scores, labels)
    assert torch.isfinite(expected_loss)
    torch.testing.assert_close(
        torch.as_tensor(result.metrics["val__loss"], dtype=expected_loss.dtype), expected_loss, rtol=1e-4, atol=1e-5
    )
    predicted = scores.argmax(dim=-1)
    recall = torch.stack([(predicted[labels == c] == c).float().mean() for c in labels.unique()])
    torch.testing.assert_close(
        torch.as_tensor(result.metrics["val__balanced_acc"], dtype=torch.float32), recall.mean(), rtol=1e-5, atol=1e-6
    )
    return logits


@dataclass(frozen=True)
class Setup:
    root: Path
    conf: Path
    store: str
    data: rr.Data
    regression_checkpoint: Path  # a two-track regression DilatedCNN, the backbone for new heads


@pytest.fixture(scope="module")
def setup(tmp_path_factory) -> Iterator[Setup]:
    root = tmp_path_factory.mktemp("classification")
    conf = _config_dir(root, "dilated_cnn", FAMILY)
    _logits_config(conf)
    regression = _data(root, FAMILY, ("r_b", "r_a"), "regression")
    pretrained = _regression_training(
        rr.Model("tiny_dilated_cnn", config_dirs=[conf]), regression, FAMILY, conf, root / "regression"
    ).run()
    store = _store(root, "classes")
    yield Setup(root, conf, store, _open(store), pretrained.best_checkpoint)
    shutil.rmtree(root)


def _head_model(setup: Setup) -> rr.Model:
    return rr.Model(
        "tiny_dilated_cnn",
        checkpoint=setup.regression_checkpoint,
        checkpoint_source="local",
        head="dilated_cnn_logits",
        config_dirs=[setup.conf],
    )


# ---------------------------------------------------------------------------
# Supported categorical training
# ---------------------------------------------------------------------------
def test_native_logits_architecture_trains_and_reloads(setup, tmp_path):
    model = rr.Model("tiny_logits", config_dirs=[setup.conf])
    training = _training(model, setup.data, setup.conf, tmp_path / "run")
    pending = {entry["check"] for entry in training.preview()["compatibility"]["pending"]}
    assert {"targets.one_hot", "targets.class_order_labels", "target_mask.valid_scalar_bins"} <= pending
    initial = _initial(training)
    result = training.run()
    assert _changed(initial, _state(model.module))
    _assert_classifier(result, setup.data)


def test_checkpoint_logits_head_trains_only_the_head_by_default(setup, tmp_path):
    model = _head_model(setup)
    training = _training(model, setup.data, setup.conf, tmp_path / "head")
    initial = _initial(training)
    result = training.run()
    module = model.module
    head = tuple(module.freezing_structure["head"])
    changed = _changed(initial, _state(module))
    assert changed and all(name.startswith(head) for name in changed)
    pretrained = rr.Model.from_checkpoint(setup.regression_checkpoint, checkpoint_source="local").module.state_dict()
    for name, value in module.base_model.state_dict().items():
        if not name.startswith(tuple(prefix.removeprefix("base_model.") for prefix in head)):
            torch.testing.assert_close(value, pretrained[name], rtol=0, atol=0, msg=name)
    _assert_classifier(result, setup.data)


def test_checkpoint_logits_head_full_update_trains_the_backbone(setup, tmp_path):
    model = _head_model(setup)
    training = _training(model, setup.data, setup.conf, tmp_path / "full", freezing=None)
    initial = _initial(training)
    result = training.run()
    head = tuple(model.module.freezing_structure["head"])
    changed = _changed(initial, _state(model.module))
    assert any(name.startswith(head) for name in changed)
    assert any(not name.startswith(head) for name in changed)  # backbone parameters update too
    _assert_classifier(result, setup.data)


@pytest.mark.parametrize("start", ["native_logits", "checkpoint_head"])
def test_exported_yaml_replays_in_a_fresh_cli_process(setup, tmp_path, start):
    """``python -m regrex.train`` on the exported YAML ends with the API run's exact weights."""
    model = rr.Model("tiny_logits", config_dirs=[setup.conf]) if start == "native_logits" else _head_model(setup)
    overrides = (*OVERRIDES, "~scheduler")  # a constant learning rate on both paths
    training = _training(model, setup.data, setup.conf, tmp_path / "api", max_epochs=2, overrides=overrides)
    exported = training.to_yaml(tmp_path / "replay.yaml")
    api = training.run()
    out = tmp_path / "cli"
    command = [
        sys.executable,
        "-m",
        "regrex.train",
        f"--config-dir={exported.parent}",
        f"--config-name={exported.stem}",
        f"hydra.run.dir={out}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    cli = torch.load(out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    last = torch.load(api.last_checkpoint, map_location="cpu", weights_only=False)
    assert cli["global_step"] == last["global_step"] > 0
    assert cli["state_dict"].keys() == last["state_dict"].keys()
    for name, value in last["state_dict"].items():
        torch.testing.assert_close(cli["state_dict"][name], value, rtol=0, atol=0, msg=name)
    assert list(rr.Model.from_checkpoint(out / "checkpoints" / "last.ckpt").module.target_names) == list(CLASSES)


# ---------------------------------------------------------------------------
# Class order and one-hot values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("declared", "error"),
    [
        ({"kind": "categorical", "class_order": sorted(CLASSES)}, r"class_order \['enh_a', 'enh_b', 'enh_c'\] differs"),
        ({"kind": "binary"}, r"requires.data.target_kind: 'target' is binary"),
    ],
)
def test_run_checks_the_loaded_class_order_before_any_batch(setup, tmp_path, declared, error):
    """Metadata republished after construction: preview passed, the stored declaration no longer does."""
    store = _store(tmp_path, "changed")
    training = _training(rr.Model("tiny_logits", config_dirs=[setup.conf]), _open(store), setup.conf, tmp_path / "run")
    assert training.preview()["compatibility"]["status"] == "pending"
    publish_target_metadata(store, "human", {"target": declared}, replace=True)
    initial = _initial(training)
    with pytest.raises(ValueError, match=error):
        training.run()
    for name, value in initial.items():  # no batch updated the built weights
        torch.testing.assert_close(training._composition.model.state.module().state_dict()[name], value, msg=name)
    assert not list((tmp_path / "run").rglob("*.ckpt"))


def test_run_rejects_a_store_consistently_reordered_after_composition(setup, tmp_path):
    """Target columns, track IDs and class_order all permuted after construction: every stored record
    agrees with the others, but the model built from the captured names would label other classes."""
    store = _store(tmp_path, "reordered")
    training = _training(rr.Model("tiny_logits", config_dirs=[setup.conf]), _open(store), setup.conf, tmp_path / "run")
    assert training.preview()["compatibility"]["status"] == "pending"
    reordered = sorted(CLASSES)
    group = zarr.open_group(store)["human"]
    group["target"][:] = group["target"][:][:, :, [CLASSES.index(name) for name in reordered]]
    publish_frame(
        store,
        "human",
        "tracks",
        pd.DataFrame({"track_id": reordered}),
        description="Reordered tracks.",
        produced_by="tests",
        relabel_tracks=True,
    )
    publish_target_metadata(store, "human", {"target": {"kind": "categorical", "class_order": reordered}}, replace=True)
    initial = _initial(training)
    with pytest.raises(ValueError, match=r"binding\.target_names"):
        training.run()
    for name, value in initial.items():  # no batch updated the built weights
        torch.testing.assert_close(training._composition.model.state.module().state_dict()[name], value, msg=name)
    assert not list((tmp_path / "run").rglob("*.ckpt"))


@pytest.mark.parametrize(
    ("row", "values", "error"),
    [
        (2, [0.0, 0.0, 0.0], "targets.one_hot"),  # a training row with no class
        (9, [1.0, 1.0, 0.0], "targets.one_hot"),  # a validation row with two classes
        (2, [0.5, 0.5, 0.0], "targets.one_hot"),  # a soft label
        (9, [float("nan"), 1.0, 0.0], "targets.finite"),
    ],
)
def test_preview_is_offline_metadata_only_and_run_rejects_malformed_targets(
    setup, tmp_path, monkeypatch, row, values, error
):
    store = _store(tmp_path, "values")
    zarr.open_group(store)["human"]["target"][row, 0, :] = values

    def offline(*_args, **_kwargs):
        raise AssertionError("preview must not use the network")

    with monkeypatch.context() as patched:
        patched.setattr(socket.socket, "connect", offline)
        training = _training(
            rr.Model("tiny_logits", config_dirs=[setup.conf]), _open(store), setup.conf, tmp_path / "run"
        )
        preview = training.preview()
    # Values are not scanned and no weights are built before execution.
    assert preview["compatibility"]["status"] == "pending" and not preview["components"]["model"]["live"]
    with pytest.raises(ValueError, match=error):
        training.run()


# ---------------------------------------------------------------------------
# Scalar target bins under the loss's effective mask
# ---------------------------------------------------------------------------
_ZERO = np.zeros(len(LABELS), dtype=np.int64)


def _only(row: int, value: int) -> np.ndarray:
    values = _ZERO.copy()
    values[row] = value
    return values


def _record_loss_calls(monkeypatch) -> list[str]:
    """Record the split ("train"/"val") of every call to the task's real loss, in order."""
    calls: list[str] = []
    forward = torch.nn.CrossEntropyLoss.forward

    def recording(self, *args, **kwargs):
        calls.append("train" if self.training else "val")  # the loss is a child of the Lightning module
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.CrossEntropyLoss, "forward", recording)
    return calls


@pytest.mark.parametrize(
    ("sequences", "n_rows", "invalid", "error"),
    [
        # Explicit target_mask: the only bin of a validation row lies outside its measurement.
        (
            _sequences(left_pad=_ZERO, right_pad=_ZERO, tgt_n_left_invalid=_only(9, 1), tgt_n_right_invalid=_ZERO),
            (),
            "val",
            r"target_mask.valid_scalar_bins: 1 target bin\(s\) are invalid in its target_mask\.",
        ),
        # content_mask fallback: a training window that is all chromosome-end fill.
        (
            _sequences(left_pad=_only(2, LENGTH), right_pad=_ZERO),
            (),
            "train",
            r"in its content_mask \(no target_mask\)",
        ),
        # Valid controls: centred content with fill on both sides; N bases are content, not fill.
        (_sequences(left_pad=_only(2, LENGTH // 4), right_pad=_only(2, LENGTH // 4)), (), None, None),
        (_sequences(left_pad=_ZERO, right_pad=_ZERO), (2, 9), None, None),
        (
            _sequences(left_pad=_ZERO, right_pad=_ZERO, tgt_n_left_invalid=_ZERO, tgt_n_right_invalid=_ZERO),
            (2,),
            None,
            None,
        ),
    ],
    ids=["target_mask_invalid", "content_mask_invalid", "partial_fill", "n_content", "target_mask_valid"],
)
def test_run_requires_every_scalar_target_bin_to_be_supervised(
    setup, tmp_path, monkeypatch, sequences, n_rows, invalid, error
):
    """An invalid bin stops the run before its split's loss (so before any metric or optimizer step).

    Each split is one batch (training drops partial batches, so its size is the batch size), so the
    invalid row is in the first batch its split yields; the real loss records which split called it.
    """
    loss_calls = _record_loss_calls(monkeypatch)
    data = _open(_store(tmp_path, "masks", sequences, n_rows=n_rows))
    training = _training(
        rr.Model("tiny_logits", config_dirs=[setup.conf]),
        data,
        setup.conf,
        tmp_path / "run",
        batch_size=FOLD.count("train"),
    )
    if error is None:
        assert np.isfinite(training.run().metrics["val__loss"])
        assert {"train", "val"} <= set(loss_calls)  # the instrumentation sees both splits' real losses
    else:
        with pytest.raises(ValueError, match=error):
            training.run()
        assert invalid not in loss_calls, f"the {invalid} loss ran before the rejection: {loss_calls}"
        assert not list((tmp_path / "run").rglob("*.ckpt"))


# ---------------------------------------------------------------------------
# Fail-closed boundaries
# ---------------------------------------------------------------------------
def test_requirements_the_runner_cannot_check_still_stop_classification(setup, tmp_path):
    rows = setup.data.select(sequences=[f"s{i}" for i in range(len(LABELS))])
    training = _training(rr.Model("tiny_logits", config_dirs=[setup.conf]), rows, setup.conf, tmp_path / "run")
    with pytest.raises(NotImplementedError, match="loader.selection"):
        training.run()
    assert not (tmp_path / "run").exists()


def test_scratch_architecture_with_a_head_is_refused_before_anything_changes(setup, tmp_path):
    model = rr.Model("tiny_logits", config_dirs=[setup.conf], head="dilated_cnn_logits")
    training = _training(model, setup.data, setup.conf, tmp_path / "run")
    assert training.preview()["compatibility"]["status"] == "pending"
    with pytest.raises(NotImplementedError, match=r"untrained architecture.*output_activation: null.*checkpoint="):
        training.run()
    assert not training.preview()["components"]["model"]["live"]  # the Model was never built
    assert not (tmp_path / "run").exists()
