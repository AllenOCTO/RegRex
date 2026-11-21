"""Two-process CPU/Gloo DDP witness for ``species_batching="single"`` training."""

import json
from datetime import timedelta
from pathlib import Path

import lightning as L
import pandas as pd
import pytest
import torch
import torch.distributed as dist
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

    def __init__(self) -> None:
        super().__init__()
        self.trunk = torch.nn.Parameter(torch.tensor(0.5))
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
        path = Path(self.record_dir) / f"rank{self.global_rank}.json"
        path.write_text(json.dumps(self.records))


def _store(tmp_path: Path) -> str:
    store = tmp_path / "dataset.zarr"
    for seed, (species, n_train) in enumerate(TRAIN_ROWS.items()):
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
    return str(store)


def _fit(
    tmp_path: Path,
    *,
    find_unused_parameters: bool = True,
    epochs: int = 2,
    devices: int = 2,
    species_batching: str = "single",
    logger: bool | CSVLogger = False,
) -> Path:
    record_dir = tmp_path / "records"
    record_dir.mkdir()
    datamodule = ZarrDataModule(
        zarr_root=_store(tmp_path),
        mode="multi-species",
        species=list(TRACKS),
        split_config=SPLIT,
        batch_size=2,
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
        optimizer_config={"_target_": "torch.optim.SGD", "lr": 0.1},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=0.1,
        train_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        val_metrics_config=[{"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"}],
        network=_TwoHeadModel(),
        loss_fn=torch.nn.MSELoss(),
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=devices,
        strategy=DDPStrategy(
            start_method="spawn", timeout=timedelta(seconds=60), find_unused_parameters=find_unused_parameters
        )
        if devices > 1
        else "auto",
        max_epochs=epochs,
        gradient_clip_val=0.2,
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
    rank0, rank1 = (json.loads((record_dir / f"rank{r}.json").read_text()) for r in (0, 1))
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


def test_ddp_without_find_unused_parameters_fails_clearly(tmp_path):
    # Match the datamodule's pre-training check, not DDP's own mid-step unused-parameter error.
    with pytest.raises(Exception, match="species_batching='single' leaves the other species' heads"):
        _fit(tmp_path, find_unused_parameters=False, epochs=1)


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
