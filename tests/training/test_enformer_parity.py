"""Parity recipes compose and preserve both heads during a fresh phase-2 run."""

from pathlib import Path
from types import SimpleNamespace

import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

from regrex.data.storage.annotation_access import add_split
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.models.enformer import load_enformer_from_lightning_checkpoint
from regrex.train import fit
from regrex.training.checkpoint_utils import load_checkpoint_hparams
from scripts.compare_enformer_parity import build_dataloader
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"
TRACKS = {"human": ["h1", "h0"], "mouse": ["m0"]}


def _compose(name: str, overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name=name, overrides=overrides or [], return_hydra_config=True)


@pytest.mark.parametrize(
    ("name", "species", "steps", "rate"),
    [
        ("config_train_enformer_parity", ["human", "mouse"], 80250, 5e-4),
        ("config_finetune_enformer_parity", ["human"], 30000, 1e-4),
    ],
)
def test_parity_recipes_use_current_training_contracts(name, species, steps, rate):
    cfg = _compose(name)
    assert cfg.hydra.runtime.choices.training == "default"
    assert cfg.data._target_ == "regrex.data.loading.lightning_datamodule.ZarrDataModule"
    assert cfg.data.split_config == {"method": "annotation", "column": "split"}
    assert cfg.data.species == species
    assert cfg.task.name == "profile_regression"
    assert cfg.optimizer._target_ == "torch.optim.Adam"
    assert cfg.learning_rate == rate and cfg.trainer.max_steps == steps
    assert cfg.model.use_checkpointing
    assert cfg.callbacks.early_stopping is None


def _tiny_run(name: str, store: Path, output: Path, monkeypatch, extra: list[str] | None = None):
    cfg = _compose(
        name,
        [
            f"data.zarr_root={store}",
            "data.batch_size=1",
            "data.num_workers=0",
            "data.augmentations=[]",
            "data.pin_memory=false",
            "model.input_length=2048",
            "model.output_bins=7",
            "model.dim=48",
            "model.dim_divisible_by=8",
            "model.depth=1",
            "model.heads=2",
            "model.attn_dim_key=8",
            "trainer.accelerator=cpu",
            "trainer.devices=1",
            "trainer.strategy=auto",
            "trainer.precision=32",
            "trainer.sync_batchnorm=false",
            "trainer.max_epochs=1",
            "trainer.max_steps=1",
            "trainer.enable_progress_bar=false",
            "trainer.enable_model_summary=false",
            "+trainer.limit_train_batches=1",
            "+trainer.limit_val_batches=1",
            "+trainer.num_sanity_val_steps=0",
            "callbacks.learning_rate_monitor=null",
            "matmul_precision=null",
            *(extra or []),
        ],
    )
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(output)
        cfg.logger = None
    monkeypatch.setattr(HydraConfig.instance(), "cfg", cfg)
    return cfg


class CheckWarmStart(L.Callback):
    def __init__(self, expected: dict[str, torch.Tensor]) -> None:
        self.expected = expected
        self.checked = False

    def on_fit_start(self, trainer, pl_module) -> None:
        assert trainer.global_step == 0
        assert not trainer.optimizers[0].state
        assert pl_module.model.target_names == TRACKS
        for key, value in pl_module.model.state_dict().items():
            torch.testing.assert_close(value, self.expected[key])
        self.checked = True


def test_phase2_warm_start_preserves_heads_and_resets_optimizer(tmp_path, monkeypatch):
    store = tmp_path / "data.zarr"
    for seed, (species, tracks) in enumerate(TRACKS.items()):
        make_store(store, species=species, input_length=2048, output_bins=7, track_ids=tracks, seed=seed)
        add_split(store, species, "split", ["train", "train", "val", "val"], description="Test partitions.")
        publish_target_metadata(store, species, {"target": {"kind": "continuous"}})
    first_dir = tmp_path / "phase1"
    first = fit(_tiny_run("config_train_enformer_parity", store, first_dir, monkeypatch), run_dir=first_dir)
    first_path = Path(first.trainer.checkpoint_callback.last_model_path)
    assert first.trainer.global_step == 1 and first.trainer.optimizers[0].state
    expected = {key: value.detach().clone() for key, value in first.module.model.state_dict().items()}
    check = CheckWarmStart(expected)

    second_dir = tmp_path / "phase2"
    second_cfg = _tiny_run(
        "config_finetune_enformer_parity",
        store,
        second_dir,
        monkeypatch,
        [f"warm_start_from={first_path}", "learning_rate=0"],
    )
    second = fit(second_cfg, run_dir=second_dir, callbacks=[check])
    assert check.checked and second.trainer.global_step == 1
    second_path = Path(second.trainer.checkpoint_callback.last_model_path)
    assert load_checkpoint_hparams(second_path)["model_species"] == ["human", "mouse"]
    reloaded = load_enformer_from_lightning_checkpoint(second_path, map_location="cpu")
    assert reloaded.target_names == TRACKS
    inputs = torch.zeros(1, 2048, dtype=torch.long)
    with torch.inference_mode():
        expected_output = second.module.model.eval()(inputs)
        actual = reloaded.eval()(inputs)
    for species in TRACKS:
        torch.testing.assert_close(actual[species], expected_output[species])


def test_warm_start_rejects_relabelled_training_targets(tmp_path, monkeypatch):
    store = tmp_path / "data.zarr"
    make_store(store, input_length=2048, output_bins=7, track_ids=TRACKS["human"])
    add_split(store, "human", "split", ["train", "train", "val", "val"], description="Test partitions.")
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    checkpoint = tmp_path / "source.ckpt"
    torch.save(
        {"hyper_parameters": {"species": ["human", "mouse"], "target_names": {**TRACKS, "human": ["h0", "h1"]}}},
        checkpoint,
    )
    output = tmp_path / "phase2"
    cfg = _tiny_run(
        "config_finetune_enformer_parity", store, output, monkeypatch, [f"warm_start_from={checkpoint}"]
    )
    with pytest.raises(ValueError, match="ordered targets"):
        fit(cfg, run_dir=output)


@pytest.mark.parametrize("partition", ["val", "test"])
def test_comparison_loader_uses_registered_split(tmp_path, partition):
    store = tmp_path / "data.zarr"
    make_store(store, n_sequences=6, input_length=2048, output_bins=7)
    add_split(
        store, "human", "split", ["train", "train", "val", "val", "test", "test"], description="Test partitions."
    )
    args = SimpleNamespace(
        zarr=store, species="human", split_column="split", split=partition, batch_size=1, num_workers=0
    )
    loader = build_dataloader(args)
    assert len(loader.dataset) == 2
    batch = next(iter(loader))
    assert batch["seq"].shape == (1, 2048)
    assert batch["target"].shape == (1, 7, 2)
