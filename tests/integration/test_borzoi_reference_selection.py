"""Borzoi reference selection through the training CLI on a synthetic two-species store.

``regrex/train.py`` runs a reduced-width Borzoi with ``model.weight_init=reference`` and
``training=borzoi_reference`` (epoch limits shortened). The witnesses check that
``val__weighted_r_r2`` is logged every validation epoch as the sum of the species scores, that the
best checkpoint is the epoch with the highest statistic, that the stop epoch follows baskerville's
rule for the shortened limits, and that the run resolved the preset. The two-GPU variant runs the
packaged ``trainer=ddp`` setup on NCCL and records the BatchNorm classes each rank trained with.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import lightning as L
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import OmegaConf

from regrex.data.storage.annotation_access import add_annotation_variable
from regrex.data.storage.target_storage import publish_target_metadata
from tests.data.store_helpers import make_store

REPO_ROOT = Path(__file__).resolve().parents[2]
SPECIES = {"human": ("h0", "h1", "h2"), "mouse": ("m0", "m1")}
# Shortened baskerville limits: train_epochs_min 3, train_epochs_max 6, patience 1 (Lightning 2).
MIN_EPOCHS, MAX_EPOCHS, BASKERVILLE_PATIENCE = 3, 6, 1
PROBE_DIR_ENV = "REGREX_T81_PROBE_DIR"
_TIMEOUT = 1800


class BatchNormProbe(L.Callback):
    """Record, per rank, the world size and the BatchNorm classes the trained module holds."""

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        classes: dict[str, int] = {}
        for module in pl_module.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                classes[type(module).__name__] = classes.get(type(module).__name__, 0) + 1
        record = {
            "global_rank": trainer.global_rank,
            "world_size": trainer.world_size,
            "strategy": type(trainer.strategy).__name__,
            "device": str(pl_module.device),
            "batchnorm_classes": classes,
        }
        out = Path(os.environ[PROBE_DIR_ENV])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"rank{trainer.global_rank}.json").write_text(json.dumps(record))


def _store(root: Path) -> Path:
    store = root / "toy.zarr"
    for seed, (name, tracks) in enumerate(SPECIES.items()):
        make_store(store, species=name, n_sequences=12, input_length=8192, output_bins=7, track_ids=tracks, seed=seed)
        publish_target_metadata(store, name, {"target": {"kind": "continuous"}})
        add_annotation_variable(
            store, name, "tracks", "strand", ["."] * len(tracks), description="Unstranded.", role="strand"
        )
    return store


def _csv_logger_conf(root: Path) -> Path:
    conf = root / "conf"
    (conf / "logger").mkdir(parents=True)
    (conf / "logger" / "csv.yaml").write_text(
        f"_target_: lightning.pytorch.loggers.CSVLogger\nsave_dir: {root / 'csv'}\nname: t81\n"
    )
    return conf


def _train(root: Path, *extra: str) -> Path:
    run_dir = root / "run"
    command = [
        sys.executable,
        "regrex/train.py",
        "model=borzoi",
        "model.weight_init=reference",
        "model.input_length=8192",
        "model.output_bins=7",
        "model.dim=64",
        "model.depth=1",
        "model.heads=2",
        "data=demo/multi_species",
        "datamodule=demo/multi_species",
        f"data.zarr_root={_store(root)}",
        f"data.species=[{','.join(SPECIES)}]",
        "data.split_config.method=chromosome",
        "+data.split_config.train_chroms=[chr1,chr2,chr3,chr4,chr5,chr6,chr7,chr8]",
        "+data.split_config.val_chroms=[chr9,chr10]",
        "+data.split_config.test_chroms=[chr11,chr12]",
        "data.num_workers=0",
        "data.batch_size=2",
        "training=borzoi_reference",
        f"trainer.min_epochs={MIN_EPOCHS}",
        f"trainer.max_epochs={MAX_EPOCHS}",
        f"callbacks.early_stopping.patience={BASKERVILLE_PATIENCE + 1}",
        "~callbacks.correlation_heatmap",
        "~callbacks.visualize_tracks",
        f"hydra.searchpath=[file://{_csv_logger_conf(root)}]",
        "logger=csv",
        f"hydra.run.dir={run_dir}",
        "name=t81_selection",
        *extra,
    ]
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        PROBE_DIR_ENV: str(root / "probe"),
    }
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        pytest.fail(f"training did not finish within {_TIMEOUT}s:\n{output[-4000:]}")
    assert process.returncode == 0, output[-6000:]
    return run_dir


def _validation_rows(root: Path) -> list[dict[str, str]]:
    (metrics,) = (root / "csv").rglob("metrics.csv")
    with metrics.open() as handle:
        return [row for row in csv.DictReader(handle) if row.get("val__weighted_r_r2")]


def _baskerville(stats: list[float]) -> tuple[int, int]:
    """Baskerville's loop for the shortened limits: (best epoch, epochs run)."""
    best, best_ei, unimproved, ran = -math.inf, -1, 0, 0
    for ei in range(MAX_EPOCHS):
        if ei >= MIN_EPOCHS and unimproved > BASKERVILLE_PATIENCE:
            break
        ran = ei + 1
        if stats[ei] > best or best_ei < 0:
            best, best_ei, unimproved = stats[ei], ei, 0
        else:
            unimproved += 1
    return best_ei, ran


def _assert_selection(root: Path, run_dir: Path) -> None:
    rows = _validation_rows(root)
    assert [int(row["epoch"]) for row in rows] == list(range(len(rows)))  # one statistic per validation epoch
    for row in rows:
        species_scores = [float(row[f"val__weighted_r_r2__{sp}"]) for sp in SPECIES]
        for sp in SPECIES:
            assert row[f"val__track_r__{sp}"] != "" and row[f"val__track_r2__{sp}"] != ""
        assert float(row["val__weighted_r_r2"]) == pytest.approx(sum(species_scores), rel=1e-5, abs=1e-6)
        assert row["val__mae__human"] != ""  # existing metrics are preserved

    stats = [float(row["val__weighted_r_r2"]) for row in rows]
    best_epoch, ran = _baskerville(stats + [-math.inf] * (MAX_EPOCHS - len(stats)))
    assert len(rows) == ran, (stats, ran)

    last = torch.load(run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    (checkpoint_state,) = [v for k, v in last["callbacks"].items() if k.startswith("FiniteScoreModelCheckpoint")]
    match = re.search(r"epoch=(\d+)", Path(checkpoint_state["best_model_path"]).name)
    assert match and int(match.group(1)) == best_epoch, (checkpoint_state["best_model_path"], stats)
    assert float(checkpoint_state["best_model_score"]) == pytest.approx(max(stats), rel=1e-6)

    resolved = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    assert resolved.callbacks.early_stopping._target_ == "regrex.training.callbacks.MinEpochsEarlyStopping"
    assert resolved.callbacks.early_stopping.monitor == resolved.callbacks.model_checkpoint.monitor
    assert resolved.callbacks.model_checkpoint.monitor == "val__weighted_r_r2"
    assert resolved.callbacks.model_checkpoint.mode == "max"
    assert resolved.trainer.sync_batchnorm is True and resolved.model.weight_init == "reference"


@pytest.mark.slow
def test_cli_run_selects_on_weighted_r_r2(tmp_path):
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = "bf16-mixed" if accelerator == "gpu" else "32-true"
    run_dir = _train(
        tmp_path,
        f"trainer.accelerator={accelerator}",
        "trainer.devices=1",
        f"trainer.precision={precision}",
        "+callbacks.batchnorm_probe._target_=tests.integration.test_borzoi_reference_selection.BatchNormProbe",
    )
    _assert_selection(tmp_path, run_dir)
    probe = json.loads((tmp_path / "probe" / "rank0.json").read_text())
    # One device: Lightning applies no layer sync, so BatchNorm stays BatchNorm.
    assert probe["world_size"] == 1 and "SyncBatchNorm" not in probe["batchnorm_classes"]
    assert probe["batchnorm_classes"].get("BatchNorm1d", 0) > 0


@pytest.mark.slow
@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="NCCL and two CUDA devices are required"
)
def test_two_gpu_ddp_run_uses_synchronised_batch_norm(tmp_path):
    run_dir = _train(
        tmp_path,
        "trainer=ddp",
        "trainer.accelerator=gpu",
        "trainer.devices=2",
        "+callbacks.batchnorm_probe._target_=tests.integration.test_borzoi_reference_selection.BatchNormProbe",
    )
    _assert_selection(tmp_path, run_dir)
    probes = [json.loads((tmp_path / "probe" / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert sorted(p["global_rank"] for p in probes) == [0, 1]
    for probe in probes:
        assert (probe["world_size"], probe["strategy"]) == (2, "DDPStrategy")
        assert probe["device"].startswith("cuda")
        assert probe["batchnorm_classes"].get("SyncBatchNorm", 0) > 0
        assert "BatchNorm1d" not in probe["batchnorm_classes"]
