"""Four-family training and finetuning acceptance cases on the core ``regrex/train.py`` path.

Each case composes a config from ``examples/training_acceptance/conf`` (the files the
guide's CLI commands use), writes a synthetic store with that config's geometry, and runs
``regrex.train.main`` in process. This uses real wrapper construction, ZarrDataModule
batches, the configured loss and optimizer, a Lightning fit with validation, and the
ModelCheckpoint callback. The selected checkpoint is reloaded through the shared loader
(:func:`regrex.models.load_model`) and compared with the trained model on the same
validation batch.

Enformer and Borzoi run reduced-width real wrappers. AlphaGenome has no size options, so
its cases build the full ~450M-parameter architecture with random weights and are marked
``slow`` and ``heavy``: they run only with ``--run-heavy`` (see ``tests/conftest.py``).
Nothing here downloads weights; the cases, their resources and the pretrained launches are
described in ``docs/contributing/training-acceptance.md``.
"""

import importlib.util
import os
import random
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

import regrex.train as train_module
from regrex._config import _config_path
from regrex.models import load_model
from regrex.models.alphagenome import AlphaGenomeWrapper
from regrex.models.base import BaseModel
from regrex.models.borzoi import BorzoiWrapper
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.enformer import EnformerWrapper
from regrex.models.head_adapters import (
    AlphaGenomeAdapter,
    BaseAdapter,
    BorzoiAdapter,
    DilatedCNNAdapter,
    EnformerAdapter,
)
from regrex.models.lightning_module import BaseLightningModule

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "training_acceptance"
_spec = importlib.util.spec_from_file_location("acceptance_make_store", EXAMPLES / "make_store.py")
assert _spec is not None and _spec.loader is not None
make_store = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_store)

FINETUNE_TRACKS = ("new_b", "new_a")  # a different count and order from the pretrained tracks


@dataclass(frozen=True)
class Family:
    """What each family's acceptance config must actually build."""

    wrapper: type[BaseModel]
    factory: str  # scratch ``model._target_``
    adapter: type[BaseAdapter]
    loss: str
    batch_norm: bool = True  # has torch BatchNorm, whose statistics update in train mode


FAMILIES = {
    "dilated_cnn": Family(
        DilatedCNN, "regrex.models.dilated_cnn.create_dilated_cnn", DilatedCNNAdapter, "torch.nn.PoissonNLLLoss"
    ),
    "enformer": Family(
        EnformerWrapper, "regrex.models.enformer.create_enformer", EnformerAdapter, "torch.nn.PoissonNLLLoss"
    ),
    "borzoi": Family(
        BorzoiWrapper, "regrex.models.borzoi.create_borzoi", BorzoiAdapter, "regrex.losses.PoissonMultinomial"
    ),
    "alphagenome": Family(
        AlphaGenomeWrapper,
        "regrex.models.alphagenome.create_alphagenome",
        AlphaGenomeAdapter,
        "torch.nn.PoissonNLLLoss",
        batch_norm=False,  # its RMSBatchNorm always normalizes with the stored running_var
    ),
}
_HEAVY = {"alphagenome": "full-width AlphaGenome (~450M parameters): ~38 GB RAM, ~10 GB of temporary checkpoints"}
FAMILY_PARAMS = [
    pytest.param(
        name,
        marks=([pytest.mark.slow] if name != "dilated_cnn" else [])
        + ([pytest.mark.heavy(_HEAVY[name])] if name in _HEAVY else []),
    )
    for name in FAMILIES
]


def _compose(config_name: str, overrides: list[str]) -> DictConfig:
    """Compose like ``regrex/train.py --config-dir examples/training_acceptance/conf``."""
    with initialize_config_dir(config_dir=str(EXAMPLES / "conf"), version_base=None):
        return compose(
            config_name,
            overrides=[f"hydra.searchpath=[file://{_config_path()}]", *overrides],
            return_hydra_config=True,
        )


@dataclass
class Run:
    """What one ``train.main`` run trained, saw and saved."""

    module: BaseLightningModule  # after one epoch, holds the selected checkpoint's weights
    initial: dict[str, torch.Tensor]  # model state at the start of training
    first_grads: dict[str, torch.Tensor]  # gradients of the first backward pass
    modes: dict[str, bool]  # module train flags during the first training batch
    metrics: dict[str, float]
    checkpoint: Path
    batch: dict[str, torch.Tensor]  # a validation batch from the run's datamodule config


class _Recording(BaseLightningModule):
    """BaseLightningModule that records what its real hooks did; ``runs`` is set per fit."""

    runs: list["_Recording"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.first_grads: dict[str, torch.Tensor] = {}
        self.modes: dict[str, bool] = {}
        self.runs.append(self)

    def on_train_start(self) -> None:
        # Snapshots live on the CPU, where every later comparison happens whatever device trained.
        self.initial = {name: value.detach().clone().cpu() for name, value in self.model.state_dict().items()}

    def on_train_batch_start(self, batch, batch_idx: int) -> None:
        if not self.modes:
            self.modes = {name: module.training for name, module in self.model.named_modules()}

    def on_after_backward(self) -> None:
        if not self.first_grads:
            self.first_grads = {
                name: p.grad.detach().clone().cpu() for name, p in self.model.named_parameters() if p.grad is not None
            }


@contextmanager
def _isolated() -> Iterator[None]:
    """Keep the run's seeding, environment and Hydra singleton from leaking into other tests."""
    saved_env = dict(os.environ)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    os.environ["HF_HUB_OFFLINE"] = "1"  # any attempted download fails instead of fetching
    try:
        with torch.random.fork_rng(devices=[]):  # CPU runs; CUDA generators are not used
            yield
    finally:
        HydraConfig.instance().cfg = None
        os.environ.clear()
        os.environ.update(saved_env)
        random.setstate(python_state)
        np.random.set_state(numpy_state)


# The example configs stay CPU-bound so that the guide's commands run anywhere; with a CUDA device
# (the nightly Beaker job) every fit adds the guide's GPU overrides and tests bf16 mixed precision.
_DEVICE_OVERRIDES = ["trainer.accelerator=gpu", "trainer.precision=bf16-mixed"] if torch.cuda.is_available() else []


def _fit(config_name: str, overrides: list[str], run_dir: Path) -> Run:
    """Run ``regrex.train.main`` on an acceptance config and return what it did."""
    cfg = _compose(config_name, [*overrides, *_DEVICE_OVERRIDES])
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(run_dir)
    runs: list[_Recording] = []
    with _isolated(), pytest.MonkeyPatch.context() as patch:
        patch.setattr(_Recording, "runs", runs, raising=False)
        patch.setattr(train_module, "BaseLightningModule", _Recording)
        HydraConfig.instance().set_config(cfg)
        train_module.main(cfg)
        datamodule = hydra.utils.instantiate(cfg.data)
        datamodule.setup(stage="train")
        batch = next(iter(datamodule.val_dataloader()))
    (module,) = runs
    (checkpoint,) = (run_dir / "checkpoints").glob("*.ckpt")
    metrics = {name: float(value) for name, value in module.trainer.callback_metrics.items()}
    # Comparisons with the CPU batch, snapshots and reloaded checkpoint happen on the CPU.
    return Run(module.eval().cpu(), module.initial, module.first_grads, module.modes, metrics, checkpoint, batch)


def _store(root: Path, family: str, track_ids: tuple[str, ...] = make_store.TRACK_IDS) -> str:
    return make_store.write_store(
        root / f"{'_'.join(track_ids)}.zarr", make_store.GEOMETRIES[family], track_ids=track_ids
    )


@dataclass(frozen=True)
class Scratch:
    """One family's scratch fit; its store and checkpoint start the finetuning cases."""

    family: str
    root: Path
    store: str
    run: Run


@pytest.fixture(scope="module", params=FAMILY_PARAMS)
def scratch(request, tmp_path_factory) -> Iterator[Scratch]:
    family = request.param
    root = tmp_path_factory.mktemp(family)
    store = _store(root, family)
    yield Scratch(family, root, store, _fit(f"acceptance_{family}", [f"data.zarr_root={store}"], root / "scratch"))
    shutil.rmtree(root)  # pytest keeps recent temporary directories; AlphaGenome checkpoints are GBs


def _assert_trained_and_reloads(run: Run, track_ids: tuple[str, ...], geometry: "make_store.Geometry") -> None:
    """Finite loss and gradients, honest geometry and identity, and an equal checkpoint reload."""
    assert np.isfinite(run.metrics["train__loss_epoch"]) and np.isfinite(run.metrics["val__loss"])
    assert run.first_grads and all(torch.isfinite(g).all() for g in run.first_grads.values())

    model, seq = run.module.model, run.batch["seq"]
    content_mask = run.batch["content_mask"]
    assert content_mask.shape == seq.shape and bool(content_mask.all())  # declared unpadded windows
    assert run.batch["target"].shape == (len(seq), geometry.output_bins, len(track_ids))  # no crop or pad
    assert list(model.target_names) == list(track_ids)
    assert (model.input_length, model.output_bins) == (geometry.input_length, geometry.output_bins)

    reloaded = load_model(str(run.checkpoint), checkpoint_source="local")
    assert type(reloaded) is type(model)
    assert list(reloaded.target_names) == list(track_ids)
    assert (reloaded.input_length, reloaded.output_bins) == (model.input_length, model.output_bins)
    with torch.no_grad():
        expected = model(seq)
        assert expected.shape == run.batch["target"].shape
        assert expected.std() > 0  # a dead, constant output would make the reload comparison vacuous
        torch.testing.assert_close(model(seq), expected)  # eval predictions are deterministic
        torch.testing.assert_close(reloaded(seq), expected)


def _changed(run: Run) -> set[str]:
    final = run.module.model.state_dict()
    return {name for name, value in run.initial.items() if not torch.equal(value, final[name])}


def _trainable(run: Run) -> set[str]:
    return {name for name, p in run.module.model.named_parameters() if p.requires_grad}


def _assert_modes_follow_trainability(run: Run) -> None:
    """During training, a module with parameters trains exactly when one of them is trainable."""
    for name, module in run.module.model.named_modules():
        flags = {p.requires_grad for p in module.parameters()}
        if flags:
            assert run.modes[name] is (True in flags), name


def test_scratch_fit_updates_validates_and_reloads(scratch):
    family, run = scratch.family, scratch.run
    case, model = FAMILIES[family], run.module.model
    assert type(model) is case.wrapper
    assert run.module.hparams["model_config"]["_target_"] == case.factory
    assert run.module.hparams["loss_fn_config"]["_target_"] == case.loss
    _assert_trained_and_reloads(run, make_store.TRACK_IDS, make_store.GEOMETRIES[family])

    params = {name for name, _ in model.named_parameters()}
    assert _trainable(run) == params and all(run.modes.values())
    nonzero = {name for name, grad in run.first_grads.items() if grad.abs().sum() > 0}
    assert nonzero and nonzero <= _changed(run)


def test_checkpoint_head_only_finetune_keeps_backbone_and_its_statistics(scratch):
    family, root, pretrained = scratch.family, scratch.root, scratch.run
    case = FAMILIES[family]
    run = _fit(
        f"acceptance_{family}_finetune",
        [
            f"data.zarr_root={_store(root, family, FINETUNE_TRACKS)}",
            f"finetuning.pretrained_model.name='{pretrained.checkpoint}'",
        ],
        root / "head_only",
    )
    model = run.module.model
    assert type(model) is case.adapter and type(model.base_model) is case.wrapper
    _assert_trained_and_reloads(run, FINETUNE_TRACKS, make_store.GEOMETRIES[family])

    head = tuple(model.freezing_structure["head"])
    trainable, changed = _trainable(run), _changed(run)
    assert trainable and all(name.startswith(head) for name in trainable)
    assert changed & dict(model.named_parameters()).keys() <= trainable
    assert {name for name, grad in run.first_grads.items() if grad.abs().sum() > 0} <= changed
    _assert_modes_follow_trainability(run)

    # Every pretrained parameter and buffer outside the replaced head, including
    # normalization statistics, still equals the checkpoint after training.
    base_head = tuple(path.removeprefix("base_model.") for path in head)
    start = load_model(str(pretrained.checkpoint), checkpoint_source="local").state_dict()
    kept = {name: value for name, value in model.base_model.state_dict().items() if not name.startswith(base_head)}
    assert kept and kept.keys() <= start.keys()
    for name, value in kept.items():
        torch.testing.assert_close(value, start[name], rtol=0, atol=0, msg=name)


def test_checkpoint_full_finetune_trains_the_loaded_model(scratch):
    family, pretrained = scratch.family, scratch.run
    run = _fit(
        f"acceptance_{family}_finetune",
        [
            f"data.zarr_root={scratch.store}",  # the pretrained tracks: no new head
            f"finetuning.pretrained_model.name='{pretrained.checkpoint}'",
            "finetuning.adapter=null",
            "~finetuning.freezing",
        ],
        scratch.root / "full",
    )
    model = run.module.model
    assert type(model) is FAMILIES[family].wrapper
    _assert_trained_and_reloads(run, make_store.TRACK_IDS, make_store.GEOMETRIES[family])

    start = load_model(str(pretrained.checkpoint), checkpoint_source="local").state_dict()
    for name, value in run.initial.items():
        torch.testing.assert_close(value, start[name], rtol=0, atol=0, msg=name)  # starts from the checkpoint
    assert _trainable(run) == {name for name, _ in model.named_parameters()}
    assert all(run.modes.values())  # the loaded model left eval mode
    nonzero = {name for name, grad in run.first_grads.items() if grad.abs().sum() > 0}
    assert nonzero and nonzero <= _changed(run)
    statistics = {f"{name}.running_mean" for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm1d)}
    assert bool(statistics) is FAMILIES[family].batch_norm
    assert statistics <= _changed(run)  # every BatchNorm updates its statistics in train mode


@pytest.mark.parametrize("family", list(FAMILIES))
def test_example_configs_match_the_store_geometry(family):
    """Every family's two configs compose, and their geometry matches ``make_store``."""
    geometry, case = make_store.GEOMETRIES[family], FAMILIES[family]
    scratch_cfg = _compose(f"acceptance_{family}", ["data.zarr_root=unused"])
    assert scratch_cfg.model._target_ == case.factory
    assert (scratch_cfg.model.input_length, scratch_cfg.model.output_bins) == (
        geometry.input_length,
        geometry.output_bins,
    )
    finetune_cfg = _compose(f"acceptance_{family}_finetune", ["data.zarr_root=unused"])
    assert finetune_cfg.finetuning.pretrained_model._target_ == "regrex.models.load_model"
    assert finetune_cfg.finetuning.pretrained_model.checkpoint_source == "local"
    assert finetune_cfg.finetuning.adapter._target_.endswith(case.adapter.__name__)
    for cfg in (scratch_cfg, finetune_cfg):
        assert cfg.loss._target_ == case.loss
        assert cfg.logger is None and cfg.trainer.accelerator == "cpu"
