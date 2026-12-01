"""Two-process CPU/Gloo DDP witness for ``species_batching="single"`` training."""

import csv
import json
from collections.abc import Callable, Iterable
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
from regrex.losses.cosinemselog import CosineMSELogLoss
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

    def __init__(self, trunk: float = 0.5, species: tuple[str, ...] = tuple(TRACKS)) -> None:
        super().__init__()
        self.trunk = torch.nn.Parameter(torch.tensor(trunk))
        self.tracks = {sp: TRACKS[sp] for sp in species}
        self.heads = torch.nn.ParameterDict({sp: torch.nn.Parameter(torch.zeros(len(TRACKS[sp]))) for sp in species})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        signal = self.trunk * x.float().mean(dim=1).view(-1, 1, 1)
        return {sp: (signal + head).expand(-1, OUTPUT_BINS, -1) for sp, head in self.heads.items()}

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        raise NotImplementedError

    @property
    def target_names(self) -> dict[str, list[str]]:
        return self.tracks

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
    species: tuple[str, ...] = tuple(TRACKS),
    loss_fn: torch.nn.Module | None = None,
    wrap_train_loader: Callable[[Iterable], Iterable] | None = None,
) -> Path:
    record_dir = tmp_path / "records"
    record_dir.mkdir()
    datamodule = ZarrDataModule(
        zarr_root=_store(tmp_path, train_rows, human_targets),
        mode="multi-species",
        species=list(species),
        split_config=SPLIT,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        seed=3,
        species_batching=species_batching,
    )
    if wrap_train_loader is not None:
        build_loader = datamodule.train_dataloader
        datamodule.train_dataloader = lambda: wrap_train_loader(build_loader())  # type: ignore[method-assign]
    module = _RecordingModule(
        str(record_dir),
        mode="multi-species",
        species=list(species),
        target_names={sp: TRACKS[sp] for sp in species},
        model_config={},
        optimizer_config={"_target_": "torch.optim.SGD", "lr": learning_rate},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=learning_rate,
        train_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        val_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        network=_TwoHeadModel(trunk, species),
        loss_fn=torch.nn.MSELoss() if loss_fn is None else loss_fn,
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


def _human_epoch_loss(rows: list[dict]) -> float:
    """The logged per-species epoch loss; epoch-only keys carry no suffix (see the logging test)."""
    values = [float(r[k]) for r in rows for k in ("train__loss__human", "train__loss__human_epoch") if r.get(k)]
    (value,) = values
    return value


@pytest.mark.parametrize("species", [("human", "mouse"), ("human",)], ids=["two-species", "one-species"])
@pytest.mark.parametrize("devices", [1, 2])
def test_uneven_rank_batches_give_the_one_process_update_and_step_loss(tmp_path, devices, species):
    """Three human rows split 2:1 over two ranks update and log like one process holding all three.

    One global batch of three rows: batch 4 on one process, batch 2 per rank on two. Zero
    predictions, MSE over two tracks, targets 0, 0 and 3: the global supervised mean has loss
    mean(t**2) = 3 and each head's gradient is -2 * mean(t) / 2 = -1, so one SGD step with lr 1
    sets each human head to 1. An equal average over ranks would give 1.5 or 0.75 instead,
    depending on which row lands alone. Weighting follows the configured single mode, so it also
    applies when ``species`` lists only human.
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
        species=species,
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
    assert _human_epoch_loss(rows) == pytest.approx(3.0)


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


@pytest.mark.parametrize("devices", [1, 2])
def test_uneven_rank_batches_with_a_sum_loss_give_the_one_process_update_and_step_loss(tmp_path, devices):
    """The shipped ``loss=l1`` is sum-reduced: ranks must add up to the one-process sum, not average.

    Same three human rows (targets 0, 0, 3; zero predictions; SGD lr 1) as the mean case above. L1
    summed over 3 rows x 2 bins x 2 tracks is 3 * 4 = 12. Each head's gradient is sign(0 - 3) summed
    over row 3's two bins = -2 (torch's sign(0) = 0 for the zero-target rows), so each head becomes 2.
    Mean weighting of the 2:1 split would log 4 + 4/3 and move the heads less.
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
        species=("human",),
        loss_fn=torch.nn.L1Loss(reduction="sum"),
    )
    record = json.loads((record_dir / "rank0.json").read_text())
    (human_step,) = [step["step"] for step in record["steps"] if step["species"] == "human"]

    assert record["heads"]["human"] == pytest.approx([2.0, 2.0])
    rows = list(csv.DictReader((tmp_path / "csv" / "version_0" / "metrics.csv").open()))
    (logged,) = [r["train__loss_step"] for r in rows if r.get("train__loss_step") and int(r["step"]) == human_step]
    assert float(logged) == pytest.approx(12.0)
    assert _human_epoch_loss(rows) == pytest.approx(12.0)  # local rank sums would give 6.667 on two ranks


@pytest.mark.parametrize(
    ("loss_fn", "match"),
    [(CosineMSELogLoss(max_weight=3.0), "max_weight != 1"), (torch.nn.L1Loss(reduction="none"), "reduction='none'")],
    ids=["dynamic-cosine-weight", "no-reduction"],
)
def test_ddp_single_species_steps_reject_losses_they_cannot_split(tmp_path, loss_fn, match):
    # max_weight != 1 weights the cosine term by the batch's MSE; reduction='none' is neither a mean nor a sum.
    with pytest.raises(Exception, match=match):
        _fit(tmp_path, epochs=1, loss_fn=loss_fn)


class _DropMouseFromSecondBatch:
    """A paired loader whose second batch lacks mouse, as when one species runs out first."""

    def __init__(self, loader: Iterable) -> None:
        self.loader = loader

    def __iter__(self):
        for i, batch in enumerate(self.loader):
            yield {"human": batch["human"]} if i == 1 else batch

    def __len__(self) -> int:
        return len(self.loader)  # type: ignore[arg-type]


def test_paired_logging_keeps_its_arguments_when_a_batch_lacks_a_species(tmp_path):
    """Regression: per-species on_step was decided per batch, so a full batch after a partial one raised."""
    _fit(
        tmp_path,
        devices=1,
        epochs=1,
        species_batching="paired",
        logger=CSVLogger(tmp_path, name="csv"),
        train_rows={"human": 6, "mouse": 6},
        wrap_train_loader=_DropMouseFromSecondBatch,
    )
    header = (tmp_path / "csv" / "version_0" / "metrics.csv").read_text().splitlines()[0].split(",")
    assert {"train__loss__human_step", "train__loss__mouse_step"} <= set(header)
