"""Enformer warm starts preserve both heads while starting fresh training state."""

import shutil
from pathlib import Path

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
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"
TRACKS = {"human": ["h1", "h0"], "mouse": ["m0"]}


def _tiny_run(
    store: Path,
    output: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    species: list[str],
    extra: list[str] | None = None,
) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(
            config_name="config_train",
            return_hydra_config=True,
            overrides=[
                "data=enformer_barnyard",
                "datamodule=published",
                f"data.species=[{','.join(species)}]",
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
                "model.use_checkpointing=true",
                "optimizer=adam",
                "trainer.accelerator=cpu",
                "trainer.devices=1",
                "trainer.strategy=auto",
                "trainer.precision=32",
                "trainer.max_epochs=1",
                "+trainer.max_steps=1",
                "trainer.enable_progress_bar=false",
                "trainer.enable_model_summary=false",
                "+trainer.limit_train_batches=1",
                "+trainer.limit_val_batches=1",
                "+trainer.num_sanity_val_steps=0",
                "callbacks.learning_rate_monitor=null",
                "callbacks.early_stopping=null",
                "callbacks.correlation_heatmap=null",
                "callbacks.visualize_tracks=null",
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

    def on_train_start(self, trainer, pl_module) -> None:
        assert trainer.global_step == 0
        assert not trainer.optimizers[0].state
        assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 0
        assert pl_module.model.target_names == TRACKS
        for key, value in pl_module.model.state_dict().items():
            torch.testing.assert_close(value, self.expected[key], rtol=0, atol=0)
        self.checked = True


@pytest.fixture
def phase1(tmp_path, monkeypatch):
    store = tmp_path / "data.zarr"
    for seed, (species, tracks) in enumerate(TRACKS.items()):
        make_store(store, species=species, input_length=2048, output_bins=7, track_ids=tracks, seed=seed)
        add_split(store, species, "split", ["train", "train", "val", "val"], description="Test partitions.")
        publish_target_metadata(store, species, {"target": {"kind": "continuous"}})
    first_dir = tmp_path / "phase1"
    first = fit(_tiny_run(store, first_dir, monkeypatch, species=["human", "mouse"]), run_dir=first_dir)
    first_path = Path(first.trainer.checkpoint_callback.last_model_path)
    assert first.trainer.global_step == 1 and first.trainer.optimizers[0].state
    expected = {key: value.detach().clone() for key, value in first.module.model.state_dict().items()}
    return store, first_path, expected


def test_phase2_warm_start_preserves_heads_and_resets_optimizer(phase1, tmp_path, monkeypatch):
    store, first_path, expected = phase1
    check = CheckWarmStart(expected)

    second_dir = tmp_path / "phase2"
    second_cfg = _tiny_run(
        store,
        second_dir,
        monkeypatch,
        species=["human"],
        extra=[
            f"+warm_start_from={first_path}",
            "learning_rate=0.001",
            "model.depth=2",
            "trainer.max_steps=2",
            "trainer.limit_train_batches=2",
        ],
    )
    second = fit(second_cfg, run_dir=second_dir, callbacks=[check])
    assert check.checked and second.trainer.global_step == 2
    assert second.trainer.lr_scheduler_configs[0].scheduler.last_epoch == 2
    assert {int(state["step"]) for state in second.trainer.optimizers[0].state.values()} == {2}
    parameters = dict(second.module.model.named_parameters())
    mouse = [name for name in parameters if ".mouse." in name]
    human = [name for name in parameters if ".human." in name]
    shared = [name for name in parameters if name not in mouse and name not in human]
    assert mouse and human and shared
    for name in mouse:
        torch.testing.assert_close(parameters[name], expected[name], rtol=0, atol=0)
    for names in (human, shared):
        assert any(not torch.equal(parameters[name], expected[name]) for name in names)
    second_path = Path(second.trainer.checkpoint_callback.last_model_path)
    hparams = torch.load(second_path, map_location="cpu", weights_only=False)["hyper_parameters"]
    assert hparams["species"] == ["human"]
    assert hparams["target_names"] == TRACKS
    assert hparams["model_config"]["depth"] == 1
    assert second.metadata.config["model"]["depth"] == 1
    assert second_cfg.model.depth == 2
    reloaded = load_enformer_from_lightning_checkpoint(second_path, map_location="cpu")
    assert reloaded.target_names == TRACKS
    inputs = torch.zeros(1, 2048, dtype=torch.long)
    with torch.inference_mode():
        expected_output = second.module.model.eval()(inputs)
        actual = reloaded.eval()(inputs)
    for species in TRACKS:
        torch.testing.assert_close(actual[species], expected_output[species])


@pytest.mark.parametrize("checkpoint_source", ["explicit", "run_dir", "callback_dir"])
@pytest.mark.parametrize("resume", [True, False])
def test_warm_start_conflicting_resume(phase1, tmp_path, monkeypatch, checkpoint_source, resume):
    store, source, expected = phase1
    output = tmp_path / "phase2"
    extra = [f"+warm_start_from={source}", "learning_rate=0.001"]
    if checkpoint_source == "explicit":
        extra.append(f"+resume_from_checkpoint={source}")
    else:
        directory = output / "checkpoints" if checkpoint_source == "run_dir" else tmp_path / "custom_checkpoints"
        directory.mkdir(parents=True)
        shutil.copy2(source, directory / "last.ckpt")
        if checkpoint_source == "callback_dir":
            extra.append(f"callbacks.model_checkpoint.dirpath={directory}")
    cfg = _tiny_run(store, output, monkeypatch, species=["human"], extra=extra)
    if resume:
        with pytest.raises(ValueError, match="warm_start_from.*full-state"):
            fit(cfg, run_dir=output)
    else:
        check = CheckWarmStart(expected)
        second = fit(cfg, run_dir=output, resume=False, callbacks=[check])
        assert check.checked and second.trainer.global_step == 1


def test_full_state_resume_without_warm_start(phase1, tmp_path, monkeypatch):
    store, source, _ = phase1
    output = tmp_path / "resumed"

    class CheckResume(L.Callback):
        checked = False

        def on_train_start(self, trainer, pl_module) -> None:
            assert trainer.global_step == 1
            assert trainer.optimizers[0].state
            assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 1
            self.checked = True

    check = CheckResume()
    cfg = _tiny_run(
        store,
        output,
        monkeypatch,
        species=["human", "mouse"],
        extra=[
            f"+resume_from_checkpoint={source}",
            "trainer.max_steps=2",
            "trainer.max_epochs=2",
            "trainer.limit_train_batches=2",
        ],
    )
    resumed = fit(cfg, run_dir=output, callbacks=[check])
    assert check.checked and resumed.trainer.global_step == 2


def test_warm_start_rejects_relabelled_training_targets(phase1, tmp_path, monkeypatch):
    store, source, _ = phase1
    checkpoint = tmp_path / "source.ckpt"
    saved = torch.load(source, map_location="cpu", weights_only=False)
    saved["hyper_parameters"]["target_names"]["human"] = ["h0", "h1"]
    torch.save(saved, checkpoint)
    output = tmp_path / "phase2"
    cfg = _tiny_run(store, output, monkeypatch, species=["human"], extra=[f"+warm_start_from={checkpoint}"])
    with pytest.raises(ValueError, match="ordered targets"):
        fit(cfg, run_dir=output)


@pytest.mark.parametrize("difference", ["missing", "unexpected"])
def test_warm_start_rejects_incompatible_model_weights(phase1, tmp_path, monkeypatch, difference):
    store, source, _ = phase1
    saved = torch.load(source, map_location="cpu", weights_only=False)
    if difference == "missing":
        key = next(key for key in saved["state_dict"] if key.startswith("model."))
        del saved["state_dict"][key]
        error = "Missing key"
    else:
        saved["state_dict"]["model.unexpected_weight"] = torch.zeros(1)
        error = "Unexpected key"
    checkpoint = tmp_path / "incompatible.ckpt"
    torch.save(saved, checkpoint)
    output = tmp_path / "phase2"
    cfg = _tiny_run(store, output, monkeypatch, species=["human"], extra=[f"+warm_start_from={checkpoint}"])
    with pytest.raises(RuntimeError, match=error):
        fit(cfg, run_dir=output)


def test_resume_of_warm_started_run_keeps_unused_species_heads(phase1, tmp_path, monkeypatch):
    store, first_path, expected = phase1
    second_dir = tmp_path / "phase2"
    extra = ["learning_rate=0.001", "trainer.max_epochs=3", "trainer.limit_train_batches=1"]
    stopped = fit(
        _tiny_run(
            store,
            second_dir,
            monkeypatch,
            species=["human"],
            extra=[f"+warm_start_from={first_path}", "trainer.max_steps=1", *extra],
        ),
        run_dir=second_dir,
    )
    assert stopped.trainer.global_step == 1
    stopped_path = Path(stopped.trainer.checkpoint_callback.last_model_path)

    resumed_dir = tmp_path / "phase2_resumed"
    cfg = _tiny_run(
        store,
        resumed_dir,
        monkeypatch,
        species=["human"],
        extra=[f"+resume_from_checkpoint={stopped_path}", "trainer.max_steps=3", *extra],
    )
    resumed = fit(cfg, run_dir=resumed_dir)
    assert resumed.trainer.global_step > stopped.trainer.global_step
    assert resumed.module.model.target_names == TRACKS
    parameters = dict(resumed.module.model.named_parameters())
    mouse = [name for name in parameters if ".mouse." in name]
    assert mouse
    for name in mouse:
        torch.testing.assert_close(parameters[name], expected[name], rtol=0, atol=0)


def test_resume_rejects_dropping_a_trained_species(phase1, tmp_path, monkeypatch):
    store, source, _ = phase1
    output = tmp_path / "resumed"
    cfg = _tiny_run(store, output, monkeypatch, species=["human"], extra=[f"+resume_from_checkpoint={source}"])
    with pytest.raises(ValueError, match="target"):
        fit(cfg, run_dir=output)
