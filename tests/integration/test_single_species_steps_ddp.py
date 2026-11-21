"""Two-process CPU/Gloo DDP witness for ``species_batching="single"`` training."""

import csv
import json
from datetime import timedelta
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch
import torch.distributed as dist
import zarr
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.models.base import BaseModel, ModelConstraints
from regrex.models.lightning_module import BaseLightningModule
from tests.data.store_helpers import make_store

pytestmark = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="CPU Gloo distributed support is required"
)

INPUT_LENGTH = 8
OUTPUT_BINS = 2
TRACKS = {"human": ["h0", "h1"], "mouse": ["m0"]}
TRAIN_ROWS = {"human": 7, "mouse": 3}
SPLIT = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": ["chr3"]}


class _TwoHeadModel(BaseModel):
    """Shared scale plus one parameterised head per species, so a single-species step leaves a head unused."""

    constraints = ModelConstraints("profile", bin_size=4)

    def __init__(self, trunk: float = 0.5) -> None:
        super().__init__()
        self.trunk = torch.nn.Parameter(torch.tensor(trunk))
        self.heads = torch.nn.ParameterDict({sp: torch.nn.Parameter(torch.zeros(len(n))) for sp, n in TRACKS.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        signal = self.trunk * x.float().mean(dim=1).view(-1, 1, 1)
        return {sp: (signal + head).expand(-1, OUTPUT_BINS, -1) for sp, head in self.heads.items()}

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        raise NotImplementedError

    @property
    def target_names(self) -> dict[str, list[str]]:
        return TRACKS

    @property
    def input_length(self) -> int:
        return INPUT_LENGTH

    @property
    def bin_size(self) -> int:
        return 4

    @property
    def output_bins(self) -> int:
        return OUTPUT_BINS


class _RecordingModule(BaseLightningModule):
    """Record each rank's per-step species, rows and loss to ``record_dir``."""

    def __init__(self, record_dir: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.record_dir = record_dir
        self.records: list[dict] = []

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = super().training_step(batch, batch_idx)
        species = ",".join(batch)  # one name in single mode, every species in paired mode
        species_batch = next(iter(batch.values()))
        self.records.append(
            {
                "epoch": self.current_epoch,
                "step": self.global_step,
                "species": species,
                "rows": [int(i) for i in species_batch["index"]],
                "loss": float(loss.detach()),
            }
        )
        return loss

    def on_train_end(self) -> None:
        heads = {sp: head.detach().tolist() for sp, head in self.model.heads.items()}
        path = Path(self.record_dir) / f"rank{self.global_rank}.json"
        path.write_text(json.dumps({"steps": self.records, "heads": heads}))


def _store(tmp_path: Path, train_rows: dict[str, int], human_targets: list[float] | None = None) -> str:
    """Two-species store; ``human_targets`` sets each human training row's (constant) target value."""
    store = tmp_path / "dataset.zarr"
    for seed, (species, n_train) in enumerate(train_rows.items()):
        chroms = ["chr1"] * n_train + ["chr2", "chr2", "chr3"]
        sequences = pd.DataFrame(
            {
                "id": [f"{species}_{i}" for i in range(len(chroms))],
                "chromosome": chroms,
                "start": [1000 * i for i in range(len(chroms))],
                "end": [1000 * i + INPUT_LENGTH for i in range(len(chroms))],
            }
        )
        make_store(
            store,
            species=species,
            input_length=INPUT_LENGTH,
            output_bins=OUTPUT_BINS,
            track_ids=TRACKS[species],
            sequences=sequences,
            seed=seed,
        )
    if human_targets is not None:
        target = zarr.open_group(str(store), mode="a")["human"]["target"]
        values = np.asarray(target[:])
        values[: len(human_targets)] = np.asarray(human_targets, dtype=np.float32)[:, None, None]
        target[:] = values
        mouse = zarr.open_group(str(store), mode="a")["mouse"]["target"]
        mouse[:] = np.zeros(mouse.shape, dtype=np.float32)
    return str(store)


def _fit(
    tmp_path: Path,
    *,
    find_unused_parameters: bool = True,
    epochs: int = 2,
    devices: int = 2,
    species_batching: str = "single",
    logger: bool | CSVLogger = False,
    static_graph: bool = False,
    train_rows: dict[str, int] = TRAIN_ROWS,
    human_targets: list[float] | None = None,
    trunk: float = 0.5,
    learning_rate: float = 0.1,
    gradient_clip_val: float | None = 0.2,
    batch_size: int = 2,
) -> Path:
    record_dir = tmp_path / "records"
    record_dir.mkdir()
    datamodule = ZarrDataModule(
        zarr_root=_store(tmp_path, train_rows, human_targets),
        mode="multi-species",
        species=list(TRACKS),
        split_config=SPLIT,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        seed=3,
        species_batching=species_batching,
    )
    module = _RecordingModule(
        str(record_dir),
        mode="multi-species",
        species=list(TRACKS),
        target_names=TRACKS,
        model_config={},
        optimizer_config={"_target_": "torch.optim.SGD", "lr": learning_rate},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=learning_rate,
        train_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        val_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        network=_TwoHeadModel(trunk),
        loss_fn=torch.nn.MSELoss(),
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=devices,
        strategy=DDPStrategy(
            start_method="spawn",
            timeout=timedelta(seconds=60),
            find_unused_parameters=find_unused_parameters,
            static_graph=static_graph,
        )
        if devices > 1
        else "auto",
        max_epochs=epochs,
        gradient_clip_val=gradient_clip_val,
        num_sanity_val_steps=0,
        logger=logger,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=datamodule)
    return record_dir


def test_two_rank_ddp_trains_one_species_per_step_on_disjoint_rows(tmp_path):
    record_dir = _fit(tmp_path, find_unused_parameters=True)
    rank0, rank1 = (json.loads((record_dir / f"rank{r}.json").read_text())["steps"] for r in (0, 1))
    for step0, step1 in zip(rank0, rank1, strict=True):  # evidence table, shown with ``pytest -s``
        print(
            f"step {step0['step']}: rank0 {step0['species']} {step0['rows']} | rank1 {step1['species']} {step1['rows']}"
        )

    # 7 and 3 rows at 2 per rank on 2 ranks: ceil(7/4) + ceil(3/4) = 3 optimizer steps per epoch.
    assert [r["step"] for r in rank0] == [r["step"] for r in rank1] == [0, 1, 2, 3, 4, 5]
    for step0, step1 in zip(rank0, rank1, strict=True):
        assert step0["species"] == step1["species"]
        assert not set(step0["rows"]) & set(step1["rows"])
    for epoch in (0, 1):
        for species, n_rows in TRAIN_ROWS.items():
            rows = [
                i for rec in rank0 + rank1 if rec["epoch"] == epoch and rec["species"] == species for i in rec["rows"]
            ]
            assert sorted(rows) == list(range(n_rows)), (epoch, species)


@pytest.mark.parametrize(
    ("find_unused_parameters", "static_graph"), [(False, False), (True, True)], ids=["no-find-unused", "static-graph"]
)
def test_ddp_that_cannot_skip_changing_heads_fails_before_training(tmp_path, find_unused_parameters, static_graph):
    # Match the datamodule's pre-training check, not DDP's own mid-step errors.
    with pytest.raises(Exception, match="species_batching='single' leaves the other species' heads"):
        _fit(tmp_path, find_unused_parameters=find_unused_parameters, static_graph=static_graph, epochs=1)


@pytest.mark.parametrize("devices", [1, 2])
def test_uneven_rank_batches_give_the_one_process_update_and_step_loss(tmp_path, devices):
    """Three human rows split 2:1 over two ranks update and log like one process holding all three.

    One global batch of three rows: batch 4 on one process, batch 2 per rank on two. Zero
    predictions, MSE over two tracks, targets 0, 0 and 3: the global supervised mean has loss
    mean(t**2) = 3 and each head's gradient is -2 * mean(t) / 2 = -1, so one SGD step with lr 1
    sets each human head to 1. An equal average over ranks would give 1.5 or 0.75 instead,
    depending on which row lands alone.
    """
    record_dir = _fit(
        tmp_path,
        devices=devices,
        batch_size=4 // devices,
        epochs=1,
        train_rows={"human": 3, "mouse": 2},
        human_targets=[0.0, 0.0, 3.0],
        trunk=0.0,
        learning_rate=1.0,
        gradient_clip_val=None,
        logger=CSVLogger(tmp_path, name="csv"),
    )
    record = json.loads((record_dir / "rank0.json").read_text())
    (human_step,) = [step["step"] for step in record["steps"] if step["species"] == "human"]
    if devices == 2:
        rank1 = json.loads((record_dir / "rank1.json").read_text())["steps"]
        sizes = sorted(len(rec["rows"]) for rec in record["steps"] + rank1 if rec["species"] == "human")
        assert sizes == [1, 2]  # the uneven split this test is about

    assert record["heads"]["human"] == pytest.approx([1.0, 1.0])
    rows = list(csv.DictReader((tmp_path / "csv" / "version_0" / "metrics.csv").open()))
    (logged,) = [r["train__loss_step"] for r in rows if r.get("train__loss_step") and int(r["step"]) == human_step]
    assert float(logged) == pytest.approx(3.0)


@pytest.mark.parametrize(("species_batching", "per_species_step_columns"), [("single", False), ("paired", True)])
def test_one_species_steps_log_per_species_values_per_epoch_only(tmp_path, species_batching, per_species_step_columns):
    """Lightning re-emits a key's last step value on later steps, so one-species steps log per-species values per epoch."""
    _fit(tmp_path, devices=1, epochs=1, species_batching=species_batching, logger=CSVLogger(tmp_path, name="csv"))
    header = (tmp_path / "csv" / "version_0" / "metrics.csv").read_text().splitlines()[0].split(",")

    assert "train__loss_step" in header
    for species in TRACKS:
        for key in (f"train__loss__{species}", f"train__mae__{species}"):
            # Epoch-only keys carry no suffix; keys logged on step and epoch get _step and _epoch.
            expected = {f"{key}_step", f"{key}_epoch"} if per_species_step_columns else {key}
            assert expected <= set(header), (key, header)
            assert (f"{key}_step" in header) is per_species_step_columns
