"""Prepared tables train through the public API: MPRA, peak regression and categorical stores.

Each case prepares a synthetic table into a persistent store, reopens it in a fresh process,
trains a tiny DilatedCNN with ``Training.run`` on the declared split, and reloads the selected
best checkpoint. Signed regression uses a DilatedCNN whose ``output_activation`` is ``null`` (an
unconstrained output) with the MSE ``mpra_regression`` task; classification attaches the
``dilated_cnn_logits`` head to the peak run's checkpoint, the documented head-replacement route.
These runs prove the store/loader/training contract on CPU, not assay quality.
"""

from __future__ import annotations

import dataclasses
import json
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

import regrex as rr
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.mpra_preparation import prepare_mpra_store
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter
from regrex.data.preparation.table_export import prepare_table_store
from regrex.data.preparation.table_preparation import AnnotationColumn, CategoricalTarget, ContinuousTargets
from regrex.training.run_metadata import RUN_METADATA_KEY
from tests.data.mpra_fixtures import write_lentimpra_table
from tests.experiments.test_training_run import (
    FAMILIES,
    OVERRIDES,
    Family,
    _assert_reloads,
    _changed,
    _config_dir,
    _initial,
    _state,
    _training,
)

# Every case prepares a store, launches training in a fresh process and reloads a checkpoint.
pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECIES = "Homo_sapiens"
CLASSES = ("high", "low", "mid")
PEAK_TRACKS = ("signal_b", "signal_a")
LENGTH = 128  # the tiny DilatedCNN's input length for the peak and categorical cases
# The scalar tasks compose no profile-plotting callbacks, so those null overrides do not apply.
SCALAR_OVERRIDES = [override for override in OVERRIDES if not override.startswith("callbacks.")]

REOPEN = """
import json, sys
import regrex
data = regrex.Data(sys.argv[1]).split(sys.argv[2])
print(json.dumps({
    "ids": data.sequences["id"].tolist(),
    "split": data.sequences[sys.argv[2]].tolist(),
    "tracks": data.tracks["track_id"].tolist(),
    "target": [[float(v) for v in row] for row in data.target()[:, 0, :]],
    "metadata": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in data.target_metadata.items()},
    "config": dict(data.config),
    "seq_tail": data.seq(as_str=True)[-1],
}))
"""


def _random_sequences(n: int, length: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out: list[str] = []
    while len(out) < n:
        candidate = "".join(rng.choice(list("ACGT"), length))
        if candidate not in out:
            out.append(candidate)
    return out


def _reopen_in_fresh_process(store: Path, split: str) -> dict:
    completed = subprocess.run(
        [sys.executable, "-c", REOPEN, str(store), split], check=True, capture_output=True, text=True, cwd=REPO_ROOT
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _assert_masks(config: dict, length: int, n_tracks: int) -> None:
    datamodule = ZarrDataModule(**config, batch_size=4, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    batch = next(iter(datamodule.val_dataloader()))
    rows = int(batch["seq"].shape[0])  # the split may hold fewer than batch_size rows
    assert 1 <= rows <= 4 and batch["seq"].shape == (rows, length) and batch["target"].shape == (rows, 1, n_tracks)
    assert batch["content_mask"].shape == (rows, length) and bool(batch["content_mask"].all())
    assert batch["target_mask"].shape == (rows, 1) and bool(batch["target_mask"].all())


def _train_in_cli(exported: Path, out: Path) -> dict:
    """Run ``python -m regrex.train`` on an exported run YAML in another process; return its last checkpoint."""
    searchpath = [*yaml.safe_load(exported.read_text())["hydra"]["searchpath"], f"file://{REPO_ROOT / 'conf'}"]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "regrex.train",
            "--config-dir",
            str(exported.parent),
            "--config-name",
            exported.stem,
            f"hydra.searchpath=[{','.join(searchpath)}]",
            f"hydra.run.dir={out}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return torch.load(out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)


def _linear_config_dir(root: Path, family: Family) -> Path:
    """The tiny DilatedCNN config with ``output_activation: null``, so outputs are unconstrained."""
    conf = _config_dir(root, "dilated_cnn", family)
    path = conf / "model" / "tiny_dilated_cnn.yaml"
    config = yaml.safe_load(path.read_text())
    config["output_activation"] = None
    path.write_text(yaml.safe_dump(config))
    return conf


def _run_regression(root: Path, data: rr.Data, *, length: int, tracks: tuple[str, ...], export: Path | None = None):
    """Train the unconstrained tiny DilatedCNN with MSE once; return (result, predictions, training)."""
    family = dataclasses.replace(FAMILIES["dilated_cnn"], task="mpra_regression", input_length=length)
    conf = _linear_config_dir(root, family)
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    overrides = [*SCALAR_OVERRIDES, "~scheduler"] if export is not None else SCALAR_OVERRIDES
    training = _training(model, data, family, conf, root / "run", learning_rate=1e-2, overrides=overrides)
    if export is not None:
        export.parent.mkdir(parents=True, exist_ok=True)
        training.to_yaml(export)  # before the run: the export describes the run's inputs
    initial = _initial(training)
    result = training.run()
    assert result.model is model and model.module.output_activation is None
    changed = _changed(initial, _state(model.module))
    assert changed and changed <= set(initial)  # the optimizer updated weights
    predictions = _assert_reloads(result, data, tracks, family)
    return result, predictions, training


def test_mpra_store_trains_and_reloads(tmp_path: Path) -> None:
    table = write_lentimpra_table(tmp_path / "HepG2_train.csv", n_train=8, n_val=4, n_test=2)
    report = prepare_mpra_store(tmp_path / "HepG2_train.csv", tmp_path / "HepG2.zarr", species=SPECIES)
    fresh = _reopen_in_fresh_process(report.store_path, "split")

    assert fresh["ids"] == [f"{report.source_sha256[:12]}-{i:02d}" for i in range(len(table))]
    assert fresh["split"] == table["split"].tolist() and fresh["tracks"] == ["mean_value"]
    np.testing.assert_allclose(np.array(fresh["target"])[:, 0], table["mean_value"].to_numpy().astype(np.float32))
    assert fresh["seq_tail"] == table["seq"].iloc[-1]
    assert fresh["config"]["split_config"] == {"method": "annotation", "column": "split"}

    data = rr.Data(report.store_path).split("split")
    _assert_masks(dict(data.config), 281, 1)
    assert (torch.as_tensor(data.target()) < 0).any()  # signed activities, trained with MSE on an unconstrained output
    _, predictions, _ = _run_regression(tmp_path, data, length=281, tracks=("mean_value",))
    assert predictions.shape == (4, 1, 1)


@dataclass(frozen=True)
class PeakRun:
    table: pd.DataFrame
    store: Path
    conf: Path
    result: object
    exported: Path


@pytest.fixture(scope="module")
def peak_run(tmp_path_factory) -> Iterator[PeakRun]:
    """One peak-regression preparation and training run; its checkpoint also starts the classification case."""
    root = tmp_path_factory.mktemp("peaks")
    n = 14
    rng = np.random.default_rng(5)
    table = pd.DataFrame(
        {
            "peak_id": [f"peak_{i:03d}" for i in range(n)],
            "chromosome": ["chr1"] * n,
            "start": [2000 * i for i in range(n)],
            "end": [2000 * i + LENGTH for i in range(n)],
            "dna": _random_sequences(n, LENGTH, 5),
            "signal_b": np.round(rng.normal(0, 1, n), 3),
            "signal_a": np.round(rng.normal(4, 1, n), 3),
            "partition": ["train"] * 8 + ["val"] * 4 + ["test"] * 2,
        }
    )
    table.to_csv(root / "peaks.tsv", sep="\t", index=False)
    report = prepare_table_store(
        root / "peaks.tsv",
        root / "peaks.zarr",
        species=SPECIES,
        sequence_column="dna",
        sequence_length=LENGTH,
        target=ContinuousTargets(list(PEAK_TRACKS)),
        splitter=ColumnSplitter("partition", strict=True),
        duplicate_sequence_policy="auto",
        id_column="peak_id",
        annotations={
            "chromosome": AnnotationColumn(),
            "start": AnnotationColumn("int"),
            "end": AnnotationColumn("int"),
        },
    )
    data = rr.Data(report.store_path).split("partition")
    exported = root / "exported" / "peaks_run.yaml"
    result, predictions, _ = _run_regression(root, data, length=LENGTH, tracks=PEAK_TRACKS, export=exported)
    assert predictions.shape == (4, 1, 2) and list(result.model.module.target_names) == list(PEAK_TRACKS)
    yield PeakRun(table, report.store_path, root / "conf", result, exported)


def test_peak_regression_store_keeps_identity_through_a_fresh_process(peak_run: PeakRun) -> None:
    table = peak_run.table
    fresh = _reopen_in_fresh_process(peak_run.store, "partition")
    assert fresh["ids"] == table["peak_id"].tolist() and fresh["tracks"] == list(PEAK_TRACKS)
    expected = np.stack([table["signal_b"], table["signal_a"]], axis=1).astype(np.float32)
    np.testing.assert_allclose(np.array(fresh["target"]), expected)
    assert fresh["split"] == table["partition"].tolist()

    data = rr.Data(peak_run.store).split("partition")
    _assert_masks(dict(data.config), LENGTH, 2)
    seqs = data.seq(as_str=True)
    assert seqs[3] == table["dna"].iloc[3] and seqs[3][17] == table["dna"].iloc[3][17]


def test_peak_regression_export_replays_in_another_process(peak_run: PeakRun, tmp_path: Path) -> None:
    replayed = _train_in_cli(peak_run.exported, tmp_path / "replay")
    api_last = torch.load(peak_run.result.last_checkpoint, map_location="cpu", weights_only=False)
    assert replayed["global_step"] == api_last["global_step"] > 0
    assert replayed["state_dict"].keys() == api_last["state_dict"].keys()
    for name, value in api_last["state_dict"].items():
        torch.testing.assert_close(replayed["state_dict"][name], value, rtol=0, atol=0, msg=name)
    assert (
        replayed[RUN_METADATA_KEY]["provenance"]["data"]["digest"]
        == api_last[RUN_METADATA_KEY]["provenance"]["data"]["digest"]
    )
    assert replayed[RUN_METADATA_KEY]["training_config"]["data"]["split_config"] == {
        "method": "annotation",
        "column": "partition",
    }


def test_categorical_store_trains_with_the_logits_head_and_reloads(peak_run: PeakRun, tmp_path: Path) -> None:
    labels = [CLASSES[i % 3] for i in range(15)]
    table = pd.DataFrame({"enhancer": _random_sequences(15, LENGTH, 9), "strength": labels})
    table.to_csv(tmp_path / "enhancers.csv", index=False)
    report = prepare_table_store(
        tmp_path / "enhancers.csv",
        tmp_path / "enhancers.zarr",
        species=SPECIES,
        sequence_column="enhancer",
        sequence_length=LENGTH,
        target=CategoricalTarget("strength", CLASSES),
        splitter=KFoldSplitter(n_splits=5, fold=0),
        duplicate_sequence_policy="reject",
        seed=11,
    )
    fresh = _reopen_in_fresh_process(report.store_path, "split")
    assert fresh["tracks"] == list(CLASSES)
    assert fresh["metadata"] == {
        "target": {"kind": "categorical", "class_order": list(CLASSES), "output_bins": 1, "num_tracks": 3}
    }
    one_hot = np.array(fresh["target"])
    assert one_hot.shape == (15, 3) and (one_hot.sum(1) == 1).all()
    assert [CLASSES[i] for i in one_hot.argmax(1)] == labels
    assert sorted(set(fresh["split"])) == ["train", "val"] and fresh["split"].count("val") == 3

    data = rr.Data(report.store_path).split("split")
    _assert_masks(dict(data.config), LENGTH, 3)
    family = dataclasses.replace(FAMILIES["dilated_cnn"], task="sequence_classification", input_length=LENGTH)
    start = torch.load(peak_run.result.best_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model = rr.Model(
        "tiny_dilated_cnn",
        checkpoint=str(peak_run.result.best_checkpoint),
        head="dilated_cnn_logits",
        config_dirs=[peak_run.conf],
    )
    training = _training(
        model,
        data,
        family,
        peak_run.conf,
        tmp_path / "classify",
        learning_rate=1e-2,
        overrides=[*SCALAR_OVERRIDES, "~scheduler"],
        freezing=None,  # full finetune: the backbone trains too, not only the new head
    )
    exported = tmp_path / "exported" / "classify.yaml"
    exported.parent.mkdir()
    training.to_yaml(exported)
    result = training.run()
    assert np.isfinite(result.metrics["val__loss"])
    assert list(result.model.module.target_names) == list(CLASSES)
    api_last = torch.load(result.last_checkpoint, map_location="cpu", weights_only=False)

    # The exported YAML replays the same run on the core CLI path, to the same weights.
    trained = _train_in_cli(exported, tmp_path / "cli")
    assert trained["global_step"] == api_last["global_step"] > 0
    assert trained["state_dict"].keys() == api_last["state_dict"].keys()
    for name, value in api_last["state_dict"].items():
        torch.testing.assert_close(trained["state_dict"][name], value, rtol=0, atol=0, msg=name)
    best = next((tmp_path / "cli" / "checkpoints").glob("epoch=*-val__loss=*.ckpt"))
    assert np.isfinite(float(best.stem.split("val__loss=")[1]))  # the selected checkpoint's validation loss
    # The head wraps the loaded backbone as ``model.base_model.<name>``; its layers must have trained.
    after = trained["state_dict"]
    shared = {
        f"model.base_model.{name.removeprefix('model.')}": value
        for name, value in start.items()
        if f"model.base_model.{name.removeprefix('model.')}" in after and "output_linear" not in name
    }
    assert len(shared) >= 4 and any(not torch.equal(after[name], value) for name, value in shared.items())
    assert trained[RUN_METADATA_KEY]["training_config"]["data"]["split_config"] == {
        "method": "annotation",
        "column": "split",
    }

    module = rr.Model.from_checkpoint(tmp_path / "cli" / "checkpoints" / "last.ckpt", checkpoint_source="local").module
    assert list(module.target_names) == list(CLASSES) and (module.input_length, module.output_bins) == (LENGTH, 1)
    module.eval()
    with torch.no_grad():
        predictions = module(torch.as_tensor(data.seq()[:4]))
    assert predictions.shape == (4, 1, 3) and bool(torch.isfinite(predictions).all())
    assert bool((predictions < 0).any())  # logits, not softplus activations


def test_configured_export_with_padding_trains_through_the_stored_loader(tmp_path: Path) -> None:
    """A datamodule's configured export (short rows padded, long rows cropped) reopens, masks its fill and trains."""
    n = 14
    rng = np.random.default_rng(9)
    lengths = [LENGTH - 20, LENGTH, LENGTH + 16, LENGTH - 1] * 4
    table = pd.DataFrame(
        {
            "construct_id": [f"c{i:02d}" for i in range(n)],
            "dna": ["".join(rng.choice(list("ACGT"), lengths[i])) for i in range(n)],
            "activity": np.round(rng.normal(0, 1, n), 3),
            "partition": ["train"] * 8 + ["Val"] * 4 + ["test"] * 2,  # tolerant split values
        }
    )
    table.to_csv(tmp_path / "constructs.tsv", sep="\t", index=False)
    dm = SequenceRegressionDataModule(
        tmp_path / "constructs.tsv", "dna", ["activity"], LENGTH, ColumnSplitter("partition"), species=SPECIES, seed=1
    )
    report = dm.to_store(
        tmp_path / "constructs.zarr",
        preparation="configured",
        duplicate_sequence_policy="allow",
        id_column="construct_id",
    )
    assert report.n_rows == n and report.padded_rows == 7 and report.cropped_rows == 3

    fresh = _reopen_in_fresh_process(report.store_path, "partition")
    assert (
        fresh["ids"] == table["construct_id"].tolist() and fresh["split"] == ["train"] * 8 + ["val"] * 4 + ["test"] * 2
    )
    assert fresh["seq_tail"] == table["dna"].iloc[-1]  # the last row is exactly LENGTH bp

    data = rr.Data(report.store_path).split("partition")
    datamodule = ZarrDataModule(**dict(data.config), batch_size=4, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    batch = next(iter(datamodule.val_dataloader()))  # rows 8..11 with source lengths 108, 128, 144, 127
    assert batch["content_mask"].shape == (4, LENGTH) and batch["target_mask"].shape == (4, 1)
    assert batch["content_mask"].sum(dim=1).tolist() == [LENGTH - 20, LENGTH, LENGTH, LENGTH - 1]
    assert not bool(batch["content_mask"][0, :10].any()) and bool(batch["content_mask"][0, 10:118].all())
    assert bool(batch["target_mask"].all())

    _, predictions, _ = _run_regression(tmp_path, data, length=LENGTH, tracks=("activity",))
    assert predictions.shape == (4, 1, 1)
