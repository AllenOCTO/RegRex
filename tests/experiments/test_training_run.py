"""``Training.run``: four model families trained and finetuned through the public API.

Each family's model config is the packaged one at reduced width (written to a temporary
``model/`` directory), trained on a small synthetic store on the CPU. AlphaGenome has no size
options, so its cases build the full ~450M-parameter architecture and are ``slow`` and
``heavy``: they run only with ``--run-heavy`` (see ``tests/conftest.py``). The
oracle for "the run trained these weights" is the same declaration built under the run seed,
which reproduces the run's initial weights exactly.
"""

import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
import zarr
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import open_dict
from torch.utils.data import default_collate

import regrex as rr
import regrex.experiments as rexp
import regrex.train as train_module
from regrex._config import _config_path
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.storage.annotation_access import add_annotation_variable, add_split
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.models._model_state import _ModelState
from regrex.models.alphagenome import AlphaGenomeWrapper
from regrex.models.borzoi import BorzoiWrapper
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.enformer import EnformerWrapper
from regrex.models.head_adapters import AlphaGenomeAdapter, BorzoiAdapter, DilatedCNNAdapter, EnformerAdapter
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.batch_utils import process_single_batch
from regrex.training.run_metadata import RUN_METADATA_KEY, data_digest
from regrex.utils.global_state import preserved_global_state
from regrex.utils.sequence_utils import content_mask_for_padding
from tests.data.store_helpers import make_store
from tests.experiments.training_run_helpers import bounded_overrides, reduced_model_config, split_data

TRACKS = ("track_c", "track_a", "track_b")  # unsorted, to expose reordering
NEW_TRACKS = ("new_b", "new_a")
# Bounded runs: no W&B, no plotting callbacks. Without a CUDA device the fits stay on the CPU in
# fp32; with one (the nightly Beaker job) they keep the packaged trainer defaults, `accelerator:
# auto` and `precision: bf16-mixed`, so the GPU and mixed-precision paths are the ones tested.
_ON_GPU = torch.cuda.is_available()
OVERRIDES = bounded_overrides(cpu=not _ON_GPU)


@dataclass(frozen=True)
class Family:
    wrapper: type
    adapter: type
    task: str
    input_length: int
    output_bins: int
    width: dict  # packaged model config values replaced for a small CPU model
    learning_rate: float = 1e-3
    batch_norm: bool = True  # torch BatchNorm, whose statistics update in train mode
    n_train: int = 8  # one batch of 4 still steps, updates statistics and selects a checkpoint
    n_val: int = 4


FAMILIES = {
    "dilated_cnn": Family(
        DilatedCNN,
        DilatedCNNAdapter,
        "peak_regression_poisson",
        128,
        1,
        {"first_conv_filters": 8, "first_conv_filter_size": 5, "n_dil_layers": 2, "num_filters": 8},
    ),
    "enformer": Family(
        EnformerWrapper,
        EnformerAdapter,
        "profile_regression",
        2048,
        8,
        # target_length is the upstream crop; EnformerWrapper does not derive it from output_bins.
        {"dim": 48, "dim_divisible_by": 8, "depth": 1, "heads": 2, "attn_dim_key": 8, "target_length": 8},
    ),
    "borzoi": Family(
        BorzoiWrapper,
        BorzoiAdapter,
        "profile_regression_multinomial",
        8192,
        64,
        {"dim": 48, "depth": 1, "heads": 1, "attn_dim_key": 8, "attn_dim_value": 8},
        n_train=4,  # each 8192 bp window costs ~37 GFLOP forward through the fixed-width tower
        n_val=2,
    ),
    # From random weights, Adam at 1e-4 underflows the ATAC head's softplus to all-zero output.
    # Its RMSBatchNorm always normalizes with the stored running_var.
    "alphagenome": Family(AlphaGenomeWrapper, AlphaGenomeAdapter, "profile_regression", 2048, 16, {}, 1e-6, False),
}
_HEAVY = {"alphagenome": "full-width AlphaGenome (~450M parameters): tens of GB of RAM, GBs of temporary checkpoints"}
FAMILY_PARAMS = [
    pytest.param(
        name,
        marks=([pytest.mark.slow] if name != "dilated_cnn" else [])
        + ([pytest.mark.heavy(_HEAVY[name])] if name in _HEAVY else []),
    )
    for name in FAMILIES
]


def _data(root: Path, family: Family, tracks: tuple[str, ...], name: str) -> rr.Data:
    """The family's synthetic store: ``n_train`` training then ``n_val`` validation rows."""
    geometry = {"input_length": family.input_length, "output_bins": family.output_bins}
    return split_data(root, name, n_train=family.n_train, n_val=family.n_val, tracks=tracks, **geometry)[1]


def _config_dir(root: Path, name: str, family: Family) -> Path:
    """Write the packaged ``model/<name>.yaml`` at reduced width as ``model/tiny_<name>.yaml``."""
    geometry = {"input_length": family.input_length, "output_bins": family.output_bins}
    return reduced_model_config(root, name, {**family.width, **geometry})


def _training(model: rr.Model, data: rr.Data, family: Family, conf: Path, out: Path, **kwargs) -> rexp.Training:
    defaults = {"task": family.task, "max_epochs": 1, "learning_rate": family.learning_rate, "overrides": OVERRIDES}
    return rexp.Training(
        model=model,
        data=data,
        batch_size=4,
        num_workers=0,
        augment=[],
        output_dir=out,
        config_dirs=[conf],
        **{**defaults, **kwargs},
    )


@pytest.mark.parametrize("finetune", [False, True])
def test_track_selection_trains_selected_output_heads(tmp_path, finetune):
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    data = _data(tmp_path, family, TRACKS, "full")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    if finetune:
        initial = _training(model, data, family, conf, tmp_path / "initial").run()
        model = rr.Model(
            "tiny_dilated_cnn",
            checkpoint=initial.best_checkpoint,
            checkpoint_source="local",
            head="dilated_cnn",
            config_dirs=[conf],
        )
    selected_names = (TRACKS[2], TRACKS[0])
    selected = data.select(tracks=selected_names).isel(sequences=[*range(7, -1, -1), 11, 10, 9, 8])
    training = _training(model, selected, family, conf, tmp_path / "selected")
    result = training.run()
    _assert_reloads(result, selected, selected_names, family)
    module = instantiate(training._composition.run_config().data)
    module.setup("train")
    assert module.train_dataset.indices == list(range(7, -1, -1))
    assert module.val_dataset.indices == [11, 10, 9, 8]
    assert module.train_dataset.celltype_names == list(selected_names)


@pytest.mark.parametrize("names", [["unknown"], [TRACKS[0], TRACKS[0]]])
def test_bad_track_names_do_not_reach_training(tmp_path, names):
    family = FAMILIES["dilated_cnn"]
    data = _data(tmp_path, family, TRACKS, "full")
    with pytest.raises((KeyError, ValueError)):
        data.select(tracks=names)


def _initial(training: rexp.Training) -> dict[str, torch.Tensor]:
    """The weights the run starts from: its Data-bound declaration, built again under the run seed."""
    composition = training._composition
    return _state(_ModelState.declared(composition.model.declaration).materialize(seed=composition.seed))


def _assert_reloads(result, data: rr.Data, tracks: tuple[str, ...], family: Family) -> torch.Tensor:
    """The returned Model holds the best checkpoint, which reloads to the same predictions."""
    module = result.model.module
    assert list(module.target_names) == list(tracks)
    assert (module.input_length, module.output_bins) == (family.input_length, family.output_bins)
    assert np.isfinite(result.metrics["val__loss"]) and result.stages["train"].best_checkpoint == result.best_checkpoint
    reloaded = result.load_model("best").module
    seq = torch.as_tensor(data.seq()[:4])
    module.eval()
    with torch.no_grad():
        expected = module(seq)
        assert expected.shape == (4, family.output_bins, len(tracks)) and expected.std() > 0
        torch.testing.assert_close(reloaded.eval()(seq), expected)
    return expected


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Parameters and buffers by their first name (a state dict repeats aliased submodules)."""
    return {n: t.detach().clone() for n, t in [*module.named_parameters(), *module.named_buffers()]}


def _changed(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> set[str]:
    return {name for name, value in before.items() if not torch.equal(value, after[name])}


@dataclass(frozen=True)
class Scratch:
    name: str
    family: Family
    root: Path
    conf: Path
    data: rr.Data
    result: object


@pytest.fixture(scope="module", params=FAMILY_PARAMS)
def scratch(request, tmp_path_factory) -> Iterator[Scratch]:
    """One public-API scratch run per family; its best checkpoint starts the finetuning cases."""
    name = request.param
    family, root = FAMILIES[name], tmp_path_factory.mktemp(name)
    conf, data = _config_dir(root, name, family), _data(root, family, TRACKS, "scratch")
    model = rr.Model(f"tiny_{name}", config_dirs=[conf])
    training = _training(model, data, family, conf, root / "scratch")
    initial = _initial(training)
    rng = torch.get_rng_state()
    result = training.run()
    assert torch.equal(torch.get_rng_state(), rng)  # the caller's generator is untouched
    assert result.model is model and type(model.module) is family.wrapper
    changed = _changed(initial, _state(model.module))
    assert changed and changed <= set(initial)
    yield Scratch(name, family, root, conf, data, result)
    shutil.rmtree(root)  # pytest keeps recent temporary directories; AlphaGenome checkpoints are GBs


def test_scratch_run_trains_validates_and_restores_the_best_checkpoint(scratch):
    _assert_reloads(scratch.result, scratch.data, TRACKS, scratch.family)
    written = {path.name for path in (scratch.root / "scratch" / "checkpoints").glob("*.ckpt")}
    assert {path.name for path in scratch.result.artifacts.values()} == written


def test_checkpoint_head_only_finetune_keeps_the_backbone(scratch):
    name, family = scratch.name, scratch.family
    data = _data(scratch.root, family, NEW_TRACKS, "new_tracks")

    best = scratch.result.best_checkpoint
    model = rr.Model(f"tiny_{name}", checkpoint=best, checkpoint_source="local", head=name, config_dirs=[scratch.conf])
    training = _training(model, data, family, scratch.conf, scratch.root / "head_only")
    initial = _initial(training)
    result = training.run()
    module = model.module
    assert type(module) is family.adapter and type(module.base_model) is family.wrapper
    _assert_reloads(result, data, NEW_TRACKS, family)

    head = tuple(module.freezing_structure["head"])
    trainable = {n for n, p in module.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(head) for n in trainable)
    changed = _changed(initial, _state(module))
    assert changed and all(n.startswith(head) for n in changed)  # frozen weights and statistics stay
    pretrained = scratch.result.model.module.state_dict()
    for n, value in module.base_model.state_dict().items():
        if not n.startswith(tuple(p.removeprefix("base_model.") for p in head)):
            torch.testing.assert_close(value, pretrained[n], rtol=0, atol=0, msg=n)


def test_checkpoint_full_finetune_updates_the_whole_model(scratch):
    family = scratch.family
    model = rr.Model.from_checkpoint(scratch.result.best_checkpoint, checkpoint_source="local")
    start = _state(model.module)
    training = _training(model, scratch.data, family, scratch.conf, scratch.root / "full", freezing=None)
    result = training.run()
    assert type(model.module) is family.wrapper
    _assert_reloads(result, scratch.data, TRACKS, family)
    changed = _changed(start, _state(model.module))
    assert {n for n, _ in model.module.named_parameters()} & changed  # parameters update
    statistics = {f"{n}.running_mean" for n, m in model.module.named_modules() if isinstance(m, torch.nn.BatchNorm1d)}
    assert bool(statistics) is family.batch_norm and statistics <= changed  # BatchNorm trains in train mode


@pytest.mark.parametrize("scratch", ["dilated_cnn"], indirect=True)
def test_each_run_applies_its_own_freezing_to_a_live_model(scratch):
    """A loaded Model trains from its current, edited weights; a later full run unfreezes it again."""
    family, root = scratch.family, scratch.root
    model = rr.Model.from_checkpoint(scratch.result.best_checkpoint)
    with torch.no_grad():
        model.module.first_conv.weight.add_(1.0)  # an edit no checkpoint holds
    edited = model.module.first_conv.weight.detach().clone()
    head_only = _training(
        model, scratch.data, family, scratch.conf, root / "live_head", freezing={"unfreeze_groups": ["head"]}
    )
    _assert_reloads(head_only.run(), scratch.data, TRACKS, family)
    torch.testing.assert_close(model.module.first_conv.weight, edited, rtol=0, atol=0)

    start = _state(model.module)
    full = _training(model, scratch.data, family, scratch.conf, root / "live_full", freezing=None)
    _assert_reloads(full.run(), scratch.data, TRACKS, family)
    assert all(p.requires_grad for p in model.module.parameters())
    assert {"first_conv.weight", "first_bn.running_mean"} <= _changed(start, _state(model.module))
    with pytest.raises(FileExistsError, match="already holds checkpoints"):
        full.run()


@pytest.mark.parametrize("scratch", ["dilated_cnn"], indirect=True)
def test_borrowed_module_and_live_loss_train_in_place(scratch, caplog):
    """``Model.from_module`` and a task's live loss are the very objects the run uses."""
    family = scratch.family
    module = rr.Model.from_checkpoint(scratch.result.best_checkpoint).module
    start = _state(module)
    loss = _CountingPoisson()
    training = _training(
        rr.Model.from_module(module),
        scratch.data,
        family,
        scratch.conf,
        scratch.root / "borrowed",
        task=rexp.TrainingTask(family.task, loss=loss),
        config="finetune",
        freezing=None,
    )
    result = training.run()
    assert result.model.module is module and loss.calls > 0
    # A supplied module need not be pretrained, so the run reports training, not finetuning.
    assert "Training complete!" in caplog.text
    stale = ("Starting finetuning", "Finetuning complete!", "pretrained model is used")
    assert not [m for m in caplog.messages if any(s in m for s in stale)]
    assert _changed(start, _state(module))
    with pytest.raises(ValueError, match="borrowed module"):
        result.load_model("best")
    with pytest.raises(ValueError, match="borrows a live module"):  # still borrowed: nothing rebuilds it
        _ = result.model.config
    assert result.model.training_config is None and result.model.provenance is None


def test_result_model_is_backed_by_its_best_checkpoint(scratch):
    """The trained Model is described by the best checkpoint, so a continuation exports and replays from it."""
    result, family = scratch.result, scratch.family
    assert result.model.config["checkpoint"]["reference"] == str(result.best_checkpoint)
    assert result.provenance["model"]["origin"] == "declaration"  # what the run started from
    continued = _training(result.model, scratch.data, family, scratch.conf, scratch.root / "continued")
    preview = continued.preview()
    assert preview["exportable"], preview["blockers"]
    exported = yaml.safe_load(continued.to_yaml(scratch.root / "continued.yaml").read_text())
    pretrained = exported["finetuning"]["pretrained_model"]
    assert pretrained["name"] == str(result.best_checkpoint) and pretrained["checkpoint_source"] == "local"
    rebuilt = rr.Model.from_checkpoint(result.best_checkpoint, checkpoint_source="local").module.eval()
    seq = torch.as_tensor(scratch.data.seq()[:4])
    module, was_training = result.model.module, result.model.module.training
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(seq), module.eval()(seq))
    module.train(was_training)


def test_checkpoints_carry_the_run_config_and_provenance(scratch, tmp_path):
    """Every written checkpoint embeds the resolved run config and provenance; Models expose them."""
    result = scratch.result
    assert rr.Model(f"tiny_{scratch.name}", config_dirs=[scratch.conf]).training_config is None
    for path in result.artifacts.values():
        block = torch.load(path, map_location="cpu", weights_only=True)[RUN_METADATA_KEY]
        assert block["version"] == 1 and block["training_config"] == dict(result.config)
    saved, data = result.provenance, result.config["data"]
    assert saved["data"] == {"path": data["zarr_root"], "species": data["species"], "digest": data_digest(data)}
    assert saved["model"]["origin"] == "declaration" and saved["task"] == scratch.family.task
    assert result.model.training_config == dict(result.config)  # the trained Model holds its best checkpoint's
    assert dict(result.model.provenance) == {k: v for k, v in saved.items() if k != "selected_checkpoint"}
    with pytest.raises(TypeError):
        result.model.training_config["seed"] = 0  # read-only view
    result.model.training_config["data"]["species"] = "edited"  # a copy: nested edits do not reach the record
    result.model.provenance["data"]["digest"] = "edited"
    assert result.model.training_config["data"]["species"] == saved["data"]["species"]
    assert result.model.provenance["data"]["digest"] == saved["data"]["digest"]

    loaded = rr.Model.from_checkpoint(result.best_checkpoint, checkpoint_source="local")
    assert loaded.training_config == result.model.training_config
    assert loaded.provenance == result.model.provenance

    without = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    del without[RUN_METADATA_KEY]
    torch.save(without, tmp_path / "without.ckpt")  # a checkpoint written without the block still loads
    legacy = rr.Model.from_checkpoint(tmp_path / "without.ckpt", checkpoint_source="local")
    assert legacy.training_config is None and legacy.provenance is None


def test_run_starts_a_fresh_wandb_run(tmp_path):
    """A saved W&B run ID in ``output_dir`` is not continued: ``run()`` never resumes anything."""
    import regrex.train as train_module

    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    out = tmp_path / "run"
    out.mkdir()
    (out / "wandb_run_id.txt").write_text("stale_run_id")
    calls: list[bool] = []
    real = train_module.setup_logger_with_wandb_resume

    def recording(cfg, run_dir=None, *, resume=True):
        calls.append(resume)
        return real(cfg, run_dir, resume=resume)

    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    with patch.object(train_module, "setup_logger_with_wandb_resume", recording):
        _training(model, data, family, conf, out).run()
    assert calls == [False]


class _CountingPoisson(torch.nn.Module):
    """A stateful live loss: a buffer, as a weighted loss would hold, and a call count."""

    def __init__(self, **_: object) -> None:  # accepts a loss config's keyword arguments when configured
        super().__init__()
        self.register_buffer("scale", torch.tensor(2.0))
        self.calls = 0

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.scale * torch.nn.functional.poisson_nll_loss(prediction, target, log_input=False)


@pytest.mark.parametrize("scratch", ["dilated_cnn"], indirect=True)
def test_live_loss_state_stays_out_of_reloadable_checkpoints(scratch):
    """A declared Model trained with a stateful live loss reloads from its checkpoints without that loss."""
    family, loss = scratch.family, _CountingPoisson()
    model = rr.Model("tiny_dilated_cnn", config_dirs=[scratch.conf])
    task = rexp.TrainingTask(family.task, loss=loss)
    result = _training(model, scratch.data, family, scratch.conf, scratch.root / "live_loss", task=task).run()
    assert loss.calls > 0
    saved = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    assert not [key for key in saved if key.startswith("loss_fn.")]
    _assert_reloads(result, scratch.data, TRACKS, family)


@pytest.mark.parametrize("scratch", ["dilated_cnn"], indirect=True)
def test_checkpoint_directory_override_keeps_runs_isolated(scratch, tmp_path):
    family, checkpoints = scratch.family, tmp_path / "elsewhere"
    override = f"callbacks.model_checkpoint.dirpath={checkpoints}"

    def training(out: str) -> rexp.Training:
        model = rr.Model("tiny_dilated_cnn", config_dirs=[scratch.conf])
        return _training(model, scratch.data, family, scratch.conf, tmp_path / out, overrides=[*OVERRIDES, override])

    result = training("a").run()
    written = sorted(checkpoints.glob("*.ckpt"))
    assert written and sorted(result.artifacts.values()) == written
    assert result.best_checkpoint.parent == checkpoints
    with pytest.raises(FileExistsError, match="already holds checkpoints"):
        training("b").run()


@pytest.mark.parametrize("scratch", ["dilated_cnn"], indirect=True)
def test_live_loss_replacing_a_stateful_configured_loss_reloads(scratch):
    """A finetuning checkpoint records no loss config for a live loss, so the generic reload does not rebuild
    the configured (buffered) loss and look for its state, which the checkpoint deliberately omits."""
    family, live = scratch.family, _CountingPoisson()
    model = rr.Model.from_checkpoint(scratch.result.best_checkpoint, checkpoint_source="local")
    configured = f"+loss._target_={_CountingPoisson.__module__}.{_CountingPoisson.__qualname__}"
    task = rexp.TrainingTask(family.task, loss=live)
    training = _training(
        model,
        scratch.data,
        family,
        scratch.conf,
        scratch.root / "live_over_buffered",
        task=task,
        overrides=[*OVERRIDES, configured],
    )
    assert training.preview()["config"]["loss"]["_target_"].endswith("_CountingPoisson")  # the configured loss
    result = training.run()
    assert live.calls > 0
    saved = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    assert saved["hyper_parameters"]["loss_fn_config"] is None
    assert not [key for key in saved["state_dict"] if key.startswith("loss_fn.")]
    _assert_reloads(result, scratch.data, TRACKS, family)  # generic Lightning reconstruction of a finetuning checkpoint


def _replay_in_cli(exported: Path, out: Path) -> dict:
    """Run ``regrex.train.main`` on an exported YAML, composed as ``python -m regrex.train --config-dir`` does."""
    searchpath = [*yaml.safe_load(exported.read_text())["hydra"]["searchpath"], f"file://{_config_path()}"]
    overrides = [f"hydra.searchpath=[{','.join(searchpath)}]", f"hydra.run.dir={out}"]
    with initialize_config_dir(config_dir=str(exported.parent), version_base=None):
        cfg = compose(exported.stem, overrides=overrides, return_hydra_config=True)
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(out)
    with preserved_global_state():
        HydraConfig.instance().set_config(cfg)
        try:
            train_module.main(cfg)
        finally:
            HydraConfig.instance().cfg = None
    return torch.load(out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)


def test_kernel_l2_survives_export_replay_reload_and_head_adaptation(tmp_path: Path) -> None:
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    data = _data(tmp_path, family, TRACKS, "data")
    overrides = [*bounded_overrides(cpu=True), "regularization.l2.kernels=0.2", "optimizer.weight_decay=0"]
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    training = _training(model, data, family, conf, tmp_path / "api", overrides=overrides)
    exported = training.to_yaml(tmp_path / "l2.yaml")
    assert rexp.Training.from_yaml(exported)._composition.config.regularization.l2.kernels == 0.2
    result = training.run()
    saved = torch.load(result.last_checkpoint, map_location="cpu", weights_only=False)
    cli = _replay_in_cli(exported, tmp_path / "cli")
    assert saved["hyper_parameters"]["regularization_config"]["l2"]["kernels"] == 0.2
    assert cli["state_dict"].keys() == saved["state_dict"].keys()
    for name, value in saved["state_dict"].items():
        torch.testing.assert_close(cli["state_dict"][name], value, rtol=0, atol=0)

    restored = BaseLightningModule.load_from_checkpoint(result.last_checkpoint, map_location="cpu", weights_only=False)
    assert restored.regularization(restored.model) > 0
    without_penalty = BaseLightningModule(**{**saved["hyper_parameters"], "regularization_config": None})
    without_penalty.load_state_dict(saved["state_dict"], strict=True)
    torch.testing.assert_close(without_penalty.regularization(without_penalty.model), torch.tensor(0.0))

    adapted = rr.Model(
        "tiny_dilated_cnn",
        checkpoint=result.last_checkpoint,
        checkpoint_source="local",
        head="dilated_cnn",
        config_dirs=[conf],
    )
    finetuned = _training(adapted, data, family, conf, tmp_path / "adapted", overrides=overrides).run()
    reloaded = BaseLightningModule.load_from_checkpoint(
        finetuned.last_checkpoint, map_location="cpu", weights_only=False
    )
    assert isinstance(reloaded.model, DilatedCNNAdapter)
    torch.testing.assert_close(
        reloaded.regularization(reloaded.model), reloaded.regularization(reloaded.model.base_model)
    )


@pytest.mark.parametrize("start", ["declaration", "head_only_checkpoint"])
@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.slow
def test_exported_yaml_replays_the_same_training_in_the_cli(tmp_path, start, certified):
    """Same seed, same experiment: the API run and the CLI run of its YAML end with equal weights.

    ``head_only_checkpoint`` starts a full run (``freezing=None``) from a checkpoint saved by a
    head-only run, whose saved freezing must not leak into either path. The scheduler is removed
    (``~scheduler``) for a constant learning rate on both paths.
    """
    from regrex.data.storage.validation import finalize_dataset
    from scripts.benchmark_data_startup import _count_work

    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    overrides = [*OVERRIDES, "~scheduler"]
    model, freezing = rr.Model("tiny_dilated_cnn", config_dirs=[conf]), {}
    if start == "head_only_checkpoint":
        scratch = _training(model, data, family, conf, tmp_path / "scratch").run()
        head = rr.Model.from_checkpoint(scratch.best_checkpoint, checkpoint_source="local")
        frozen = _training(head, data, family, conf, tmp_path / "head", freezing={"unfreeze_groups": ["head"]}).run()
        model, freezing = (
            rr.Model.from_checkpoint(frozen.best_checkpoint, checkpoint_source="local"),
            {"freezing": None},
        )
    if certified:
        finalize_dataset(data.config["zarr_root"])
    training = _training(model, data, family, conf, tmp_path / "api", max_epochs=2, overrides=overrides, **freezing)
    exported = training.to_yaml(tmp_path / "replay.yaml")
    with _count_work() as api_work:
        api = training.run()
    assert "scheduler" not in api.config
    assert all(p.requires_grad for p in model.module.parameters())

    with _count_work() as cli_work:
        cli = _replay_in_cli(exported, tmp_path / "cli")
    if certified:
        for counts in (api_work, cli_work):
            assert counts.stored_sequence_hash_calls == 0
            assert counts.annotation_schema_calls == 0
            assert counts.annotation_digest_calls == 0
            assert counts.check_store_alignment_calls == 0
    last = torch.load(api.last_checkpoint, map_location="cpu", weights_only=False)
    assert cli["global_step"] == last["global_step"] > 0
    # Both paths embed the run metadata; the data identity is the same experiment's.
    assert cli[RUN_METADATA_KEY]["version"] == last[RUN_METADATA_KEY]["version"] == 1
    assert (
        cli[RUN_METADATA_KEY]["provenance"]["data"]["digest"] == last[RUN_METADATA_KEY]["provenance"]["data"]["digest"]
    )
    assert cli[RUN_METADATA_KEY]["training_config"]["seed"] == last[RUN_METADATA_KEY]["training_config"]["seed"]
    assert cli["state_dict"].keys() == last["state_dict"].keys()
    for name, value in last["state_dict"].items():
        torch.testing.assert_close(cli["state_dict"][name], value, rtol=0, atol=0, msg=name)


def test_fresh_and_certified_training_have_identical_checkpoints(tmp_path):
    from regrex.data.storage.validation import finalize_dataset
    from scripts.benchmark_data_startup import _count_work

    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    data = _data(tmp_path, family, TRACKS, "data")
    checkpoints = []
    for certified in (False, True):
        if certified:
            finalize_dataset(data.config["zarr_root"])
        training = _training(
            rr.Model("tiny_dilated_cnn", config_dirs=[conf]),
            data,
            family,
            conf,
            tmp_path / ("certified" if certified else "fresh"),
            seed=123,
            max_epochs=2,
        )
        with _count_work() as work:
            result = training.run()
        assert (work.stored_sequence_hash_calls == 0) is certified
        checkpoints.append(
            {
                name: torch.load(path, map_location="cpu", weights_only=False)
                for name, path in (("best", result.best_checkpoint), ("last", result.last_checkpoint))
            }
        )
    for name in ("best", "last"):
        fresh, certified = (saved[name] for saved in checkpoints)
        assert fresh["global_step"] == certified["global_step"] > 0
        assert fresh["state_dict"].keys() == certified["state_dict"].keys()
        for key, tensor in fresh["state_dict"].items():
            torch.testing.assert_close(tensor, certified["state_dict"][key], rtol=0, atol=0, msg=key)


@pytest.mark.parametrize("failure", ["callback", "training", "stage2_load"])
def test_validation_run_is_cleared_after_post_setup_failure(tmp_path, monkeypatch, failure):
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    data = _data(tmp_path, family, TRACKS, "data")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    if failure == "stage2_load":
        initial = _training(model, data, family, conf, tmp_path / "initial").run()
        model = rr.Model.from_checkpoint(initial.best_checkpoint, checkpoint_source="local")
    training = _training(model, data, family, conf, tmp_path / "run")
    exported = training.to_yaml(tmp_path / "failure.yaml")
    if failure == "stage2_load":
        config = yaml.safe_load(exported.read_text())
        config["two_stage"] = {"enabled": True, "second_stage_lr": 1e-4, "second_stage_epochs": 1}
        exported.write_text(yaml.safe_dump(config))

    modules = []

    class ObserveSetup(train_module.L.Callback):
        def on_train_start(self, trainer, pl_module):
            module = trainer.datamodule
            assert module.validation_report.completed
            assert module._run_validation is not None
            assert module._validation_run_active and module._validation_run_managed
            modules.append(module)
            if failure == "callback":
                raise RuntimeError("post-setup failure")

    original_callbacks = train_module._instantiate_callbacks
    monkeypatch.setattr(
        train_module, "_instantiate_callbacks", lambda *a, **kw: [*original_callbacks(*a, **kw), ObserveSetup()]
    )
    if failure == "training":

        def failed_step(self, *args, **kwargs):
            raise RuntimeError("post-setup failure")

        monkeypatch.setattr(train_module.BaseLightningModule, "training_step", failed_step)
    elif failure == "stage2_load":
        original_stage2 = train_module.run_second_stage

        def failed_stage2(**kwargs):
            with patch.object(
                train_module.BaseLightningModule, "load_from_checkpoint", side_effect=RuntimeError("post-setup failure")
            ):
                return original_stage2(**kwargs)

        monkeypatch.setattr(train_module, "run_second_stage", failed_stage2)

    with pytest.raises(RuntimeError, match="post-setup failure"):
        _replay_in_cli(exported, tmp_path / "cli")
    assert len(modules) == 1
    assert modules[0]._run_validation is None
    assert not modules[0]._validation_run_active
    assert not modules[0]._validation_run_managed


@pytest.mark.slow
def test_first_run_keeps_the_callers_random_state(tmp_path):
    """In a fresh process that has imported only what a user imports, so ``run()`` does the rest."""
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    script = f"""
import random
import numpy as np, torch
import regrex as rr, regrex.experiments as rexp

data = rr.Data({data.config["zarr_root"]!r}).select(species="human").split("fold_0")
training = rexp.Training(
    model=rr.Model("tiny_dilated_cnn", config_dirs=[{str(conf)!r}]), data=data, task={family.task!r},
    max_epochs=1, batch_size=4, num_workers=0, augment=[], output_dir={str(tmp_path / "run")!r},
    config_dirs=[{str(conf)!r}], overrides={list(OVERRIDES)!r},
)
random.seed(1); np.random.seed(1); torch.manual_seed(1)
before = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
training.run()
assert random.getstate() == before[0], "python"
assert (np.random.get_state()[1] == before[1]).all(), "numpy"
assert torch.equal(torch.get_rng_state(), before[2]), "torch"
"""
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr[-2000:]


@pytest.mark.parametrize("mask_source", ["target", "content"])
@pytest.mark.parametrize(("value", "error"), [(float("nan"), None), (-1.0, "targets.finite_nonnegative")])
def test_run_checks_every_unmasked_target(tmp_path, value, error, mask_source):
    """A NaN in a masked edge bin is allowed; a negative count in a used bin stops the run."""
    family = FAMILIES["enformer"]
    conf = _config_dir(tmp_path, "enformer", family)
    n = 12
    sequences = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "chromosome": [f"chr{i + 1}" for i in range(n)],
            "start": np.arange(n) * 10_000,
            "end": np.arange(n) * 10_000 + family.input_length,
            "left_pad": np.zeros(n, dtype=np.int64),
            "right_pad": np.zeros(n, dtype=np.int64),
            "tgt_n_left_invalid": np.ones(n, dtype=np.int64),  # bin 0 is outside the measured window
            "tgt_n_right_invalid": np.zeros(n, dtype=np.int64),
        }
    )
    if mask_source == "content":
        # No target invalidity columns: the loader must omit target_mask and let
        # the loss/validator derive it from content in the central scored window.
        model = rr.Model("tiny_enformer", config_dirs=[conf])
        scored_length = family.output_bins * model.bin_size
        sequences["left_pad"] = (family.input_length - scored_length) // 2 + model.bin_size
        sequences = sequences.drop(columns=["tgt_n_left_invalid", "tgt_n_right_invalid"])
    store = make_store(
        tmp_path / "s.zarr", species="human", input_length=family.input_length, output_bins=8, sequences=sequences
    )
    target = zarr.open_group(store)["human"]["target"]
    target[:, 0 if error is None else 3, 0] = value
    add_split(store, "human", "fold_0", ["train"] * 8 + ["val"] * 4, description="Synthetic fold.")
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    data = rr.Data(store).select(species="human").split("fold_0")
    training = _training(rr.Model("tiny_enformer", config_dirs=[conf]), data, family, conf, tmp_path / "run")
    if error is None:
        assert np.isfinite(training.run().metrics["val__loss"])
    else:
        with pytest.raises(ValueError, match=error):
            training.run()


@pytest.mark.parametrize("mask_source", ["content", "target"])
def test_pooled_scalar_training_supervises_every_row_with_content(tmp_path, mask_source):
    """Chromosome-end fill through persist -> reopen -> loader -> ``Training.run`` on a pooled DilatedCNN.

    Rows whose central base is fill stay supervised; an all-fill row whose stored value is
    NaN never reaches the loss or the target checks, whether the store derives supervision
    from content alone or also emits an all-valid ``target_mask`` (as table exports do).
    The loss is checked against values computed independently from the recorded padding,
    not from the training mask helpers.
    """
    family = replace(FAMILIES["dilated_cnn"], task="mpra_regression")  # MSE, a scalar task
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    path = conf / "model" / "tiny_dilated_cnn.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "output_activation": None}))
    n, length = family.n_train + family.n_val, family.input_length
    # Fill in bp at each end of the 128 bp window; the central base (63) is fill when
    # left_pad > 63 or right_pad >= 65. Train rows 1, 3 and 6 and val rows 9 and 11 lose
    # their centre; val row 10 is all fill.
    left_pad = np.array([0, 100, 0, 120, 0, 0, 64, 0, 0, 96, length, 0])
    right_pad = np.array([0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 100])
    sequences = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "chromosome": [f"chr{i + 1}" for i in range(n)],
            "start": np.arange(n) * 10_000,
            "end": np.arange(n) * 10_000 + length,
            "left_pad": left_pad,
            "right_pad": right_pad,
        }
    )
    if mask_source == "target":
        # The store also declares every scalar value valid; input support must still exclude the all-fill row.
        sequences["tgt_n_left_invalid"] = np.zeros(n, dtype=np.int64)
        sequences["tgt_n_right_invalid"] = np.zeros(n, dtype=np.int64)
    store = make_store(
        tmp_path / "s.zarr",
        species="human",
        input_length=length,
        output_bins=1,
        track_ids=TRACKS[:1],
        sequences=sequences,
    )
    target = zarr.open_group(store)["human"]["target"]
    target[[1, 3, 6, 9, 11], 0, 0] = 4.0  # far from the other values: leaving these rows out moves the loss
    target[10, 0, 0] = float("nan")  # invalid stored value on the all-fill row
    add_split(store, "human", "fold_0", ["train"] * family.n_train + ["val"] * family.n_val, description="Synthetic.")
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    data = rr.Data(store).select(species="human").split("fold_0")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    overrides = [override for override in OVERRIDES if not override.startswith("callbacks.")]
    training = _training(model, data, family, conf, tmp_path / "run", overrides=overrides)
    initial = _initial(training)
    result = training.run()
    changed = _changed(initial, _state(model.module))
    assert changed and changed <= set(initial)
    _assert_reloads(result, data, TRACKS[:1], family)

    # Independent expectation from the recorded padding: a pooled row is supported by any content.
    seq, content, ids = data.sequence_inputs()
    assert list(ids) == list(sequences["id"])
    np.testing.assert_array_equal(content, content_mask_for_padding(left_pad, right_pad, length))
    supported = torch.as_tensor(content.any(axis=1))
    assert supported.tolist() == [True] * 10 + [False, True]
    module = result.model.module.eval().cpu()
    stored = torch.as_tensor(target[:])
    with torch.no_grad():
        prediction = module(torch.as_tensor(seq), content_mask=torch.as_tensor(content))
    squared = (prediction - stored) ** 2
    val = slice(family.n_train, n)
    expected_val_loss = squared[val][supported[val]].mean()
    # On a CUDA host the fit keeps the packaged ``bf16-mixed`` precision (see OVERRIDES), so the
    # logged value carries bf16 rounding that this fp32 recomputation does not. The centre-base
    # alternative below differs by far more than that tolerance.
    tolerance = {"rtol": 1e-2, "atol": 1e-3} if _ON_GPU else {"rtol": 1e-4, "atol": 1e-6}
    torch.testing.assert_close(torch.tensor(result.metrics["val__loss"]), expected_val_loss, **tolerance)
    # Supervision by the central base alone would give a different validation loss.
    centre = torch.as_tensor(content[:, length // 2 - 1])
    assert centre.tolist() == [True, False, True, False, True, True, False, True, True, False, False, False]
    assert not torch.isclose(squared[val][centre[val]].mean(), expected_val_loss, **tolerance)
    # The training step on the stored loader's rows covers the same supported rows.
    datamodule = ZarrDataModule(**dict(data.config), batch_size=family.n_train, num_workers=0, pin_memory=False)
    datamodule.setup("train")
    batch = default_collate([datamodule.train_dataloader().dataset[i] for i in range(family.n_train)])
    train = slice(0, family.n_train)
    loss, *_ = process_single_batch(batch, module, torch.nn.MSELoss(), torch.device("cpu"))
    torch.testing.assert_close(loss, squared[train][supported[train]].mean())
    assert not torch.isclose(loss, squared[train][centre[train]].mean())


@pytest.mark.parametrize(("row", "value"), [(-1, float("nan")), (0, float("inf"))])  # a validation, a training row
def test_default_regression_rejects_non_finite_targets(tmp_path, row, value):
    """Continuous targets under ``peak_regression``, whose loss sets no target obligation of its own."""
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    data = _data(tmp_path, family, TRACKS, "data")
    zarr.open_group(data.config["zarr_root"])["human"]["target"][row, 0, 0] = value
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    with pytest.raises(ValueError, match="targets.finite"):
        _training(model, data, family, conf, tmp_path / "run", task="peak_regression").run()


@pytest.mark.parametrize(
    ("kind", "strand", "probability", "error"),
    [
        (None, None, 0, "target_kind"),
        ("continuous", None, 1, "strandedness is undeclared"),
        ("continuous", None, 0, None),
        ("continuous", ".", 1, None),
    ],
)
def test_metadata_safety_boundary_in_api_and_cli(tmp_path, kind, strand, probability, error):
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    store = make_store(
        tmp_path / "undeclared.zarr",
        n_sequences=12,
        input_length=family.input_length,
        output_bins=1,
        track_ids=TRACKS,
    )
    add_split(store, "human", "fold_0", ["train"] * 8 + ["val"] * 4, description="Synthetic fold.")
    if kind is not None:
        publish_target_metadata(store, "human", {"target": {"kind": kind}})
    if strand is not None:
        add_annotation_variable(
            store, "human", "tracks", "strand", [strand] * len(TRACKS), description="Strand.", role="strand"
        )
    data = rr.Data(store).select(species="human").split("fold_0")
    training = rexp.Training(
        model=rr.Model("tiny_dilated_cnn", config_dirs=[conf]),
        data=data,
        task="peak_regression",
        max_epochs=1,
        batch_size=4,
        num_workers=0,
        augment=[{"reverse_complement": {"p": probability}}],
        output_dir=tmp_path / "run",
        config_dirs=[conf],
        overrides=OVERRIDES,
    )
    exported = training.to_yaml(tmp_path / "undeclared-replay.yaml")
    if error is not None:
        with pytest.raises(ValueError, match=error):
            training.run()
        with pytest.raises(ValueError, match=error):
            _replay_in_cli(exported, tmp_path / "cli")
        assert not list(tmp_path.rglob("*.ckpt"))
        return
    result = training.run()
    assert np.isfinite(result.metrics["val__loss"])
    declarations = {
        "human": {"target_metadata": {"target": {"kind": kind}}, "strand_variable": "strand" if strand else None}
    }
    assert result.provenance["data_metadata"] == declarations
    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint[RUN_METADATA_KEY]["provenance"]["data_metadata"] == declarations
    cli = _replay_in_cli(exported, tmp_path / "cli")
    assert cli["global_step"] > 0
    assert cli[RUN_METADATA_KEY]["provenance"]["data_metadata"] == declarations
    source = rr.Data(store).preview()["species"]["human"]
    assert source["stranded"] is (False if strand else None)
    assert source["target_metadata"]["target"]["kind"] == kind


def test_undeclared_task_requirements_block_api_and_cli(tmp_path):
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    training = _training(
        rr.Model("tiny_dilated_cnn", config_dirs=[conf]),
        data,
        family,
        conf,
        tmp_path / "run",
    )
    exported = training.to_yaml(tmp_path / "undeclared-requirements.yaml")
    config = yaml.safe_load(exported.read_text())
    del config["task"]["requires"]
    exported.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="task declares no requirements"):
        rexp.Training.from_yaml(exported).run()
    with pytest.raises(ValueError, match="task declares no requirements"):
        _replay_in_cli(exported, tmp_path / "cli")
    assert not list(tmp_path.rglob("*.ckpt"))


def test_null_config_group_points_to_removal(tmp_path):
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    with pytest.raises(ValueError, match=r"\['scheduler=null'\].*'~scheduler'"):
        _training(model, data, family, conf, tmp_path / "run", overrides=[*OVERRIDES, "scheduler=null"])


def test_run_restores_the_best_epoch_not_the_last(tmp_path):
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    training = rexp.Training(
        model=model,
        data=data,
        task=family.task,
        batch_size=4,
        num_workers=0,
        augment=[],
        max_epochs=3,
        learning_rate=family.learning_rate,
        output_dir=tmp_path / "run",
        config_dirs=[conf],
        # Select the first epoch regardless of the seed or validation loss trajectory.
        overrides=[*OVERRIDES, "callbacks.model_checkpoint.monitor=epoch", "callbacks.model_checkpoint.mode=min"],
    )
    result = training.run()
    assert result.last_checkpoint is not None and result.best_checkpoint.name.startswith("epoch=00")
    best, last = _state(result.load_model("best").module), _state(result.load_model("last").module)
    assert _changed(best, last)  # the selection differs from the final weights
    for name, value in _state(model.module).items():
        torch.testing.assert_close(value, best[name], rtol=0, atol=0, msg=name)


def test_run_refuses_requirements_it_cannot_check(tmp_path):
    family = FAMILIES["dilated_cnn"]
    conf = _config_dir(tmp_path, "dilated_cnn", family)
    rng = np.random.default_rng(0)
    memory = rr.Data.from_arrays(
        rng.integers(0, 4, size=(8, family.input_length)),
        rng.random((8, 1, 1), dtype=np.float32),
        tracks=pd.DataFrame({"track_id": ["t"]}),
        sequences=pd.DataFrame({"id": [f"s{i}" for i in range(8)], "fold": ["train"] * 6 + ["val"] * 2}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        sequence_roles={"fold": "split"},
    ).split("fold")
    training = _training(rr.Model("tiny_dilated_cnn", config_dirs=[conf]), memory, family, conf, tmp_path / "run")
    with pytest.raises(NotImplementedError, match="loader.memory_store"):
        training.run()
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("pairing", [None, [1, 2, 0], [0, 1, 2], [1, 0, 2]])
def test_stranded_reverse_complement_requires_verified_pairing(tmp_path, pairing):
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    store = data.config["zarr_root"]
    add_annotation_variable(store, "human", "tracks", "strand", ["+", "-", "."], description="Strand", role="strand")
    if pairing is not None:
        zarr.open_group(store)["human"]["target"].attrs["track_strand_pair"] = pairing
    data = rr.Data(store).select(species="human").split("fold_0")
    task = rexp.TrainingTask(
        family.task,
        requires={
            "data": {"target_kind": ["continuous"]},
            "model": {"output": "scalar"},
            "augment": {"reverse_complement": {"stranded": [False, True]}},
        },
    )
    training = rexp.Training(
        model=rr.Model("tiny_dilated_cnn", config_dirs=[conf]),
        data=data,
        task=task,
        max_epochs=1,
        batch_size=4,
        num_workers=0,
        augment=[{"reverse_complement": {"p": 1.0}}],
        output_dir=tmp_path / "run",
        config_dirs=[conf],
        overrides=OVERRIDES,
    )
    assert any(
        r["rule"] == "requires.augment.reverse_complement" for r in training.preview()["compatibility"]["deferred"]
    )
    exported = training.to_yaml(tmp_path / "stranded.yaml")
    if pairing == [1, 0, 2]:
        assert np.isfinite(training.run().metrics["val__loss"])
        assert _replay_in_cli(exported, tmp_path / "cli")["global_step"] > 0
    else:
        with pytest.raises(ValueError, match="track_strand_pair"):
            training.run()
        with pytest.raises(ValueError, match="track_strand_pair"):
            _replay_in_cli(exported, tmp_path / "cli")
        assert not list((tmp_path / "run").rglob("*.ckpt"))


@pytest.mark.parametrize("allow_stranded", [False, True])
def test_run_rechecks_strands_published_after_composition(tmp_path, allow_stranded):
    """A formerly unstranded snapshot cannot bypass current task or pairing requirements."""
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    store = data.config["zarr_root"]
    add_annotation_variable(
        store, "human", "tracks", "strand", ["."] * len(TRACKS), description="Initial declaration.", role="strand"
    )
    data = rr.Data(store).select(species="human").split("fold_0")
    task = rexp.TrainingTask(
        "peak_regression",
        requires={
            "data": {"target_kind": ["continuous"]},
            "model": {"output": "scalar"},
            "augment": {"reverse_complement": {"stranded": [False, True] if allow_stranded else False}},
        },
    )
    training = rexp.Training(
        model=rr.Model("tiny_dilated_cnn", config_dirs=[conf]),
        data=data,
        task=task,
        max_epochs=1,
        batch_size=4,
        num_workers=0,
        augment=[{"reverse_complement": {"p": 1.0}}],
        output_dir=tmp_path / "run",
        config_dirs=[conf],
        overrides=OVERRIDES,
    )
    assert training.preview()["components"]["data"]["stranded"] is False
    assert training.preview()["compatibility"]["status"] == "pending"

    # Correct the store after construction, before execution; no worker is reading it.
    add_annotation_variable(
        store,
        "human",
        "tracks",
        "strand",
        ["+", "-", "."],
        description="Corrected declaration.",
        role="strand",
        overwrite=True,
    )
    error = "track_strand_pair" if allow_stranded else "not allowed on stranded"
    # Lightning setup now runs after workers launch; no training batch may execute.
    with patch.object(train_module.BaseLightningModule, "training_step", autospec=True) as step:
        with pytest.raises(ValueError, match=error):
            training.run()
        step.assert_not_called()
    assert not list((tmp_path / "run").rglob("*.ckpt"))


def test_preconstructed_training_rejects_changed_shared_model_recipe(tmp_path):
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    model = rr.Model("tiny_dilated_cnn", config_dirs=[conf])
    first = _training(model, data, family, conf, tmp_path / "first")
    second = _training(model, data, family, conf, tmp_path / "second")
    assert second.preview()["exportable"]
    first.run()
    assert not second.preview()["exportable"]
    with pytest.raises(ValueError, match="model recipe.*changed"):
        second.to_yaml(tmp_path / "stale.yaml")
    with pytest.raises(ValueError, match="model recipe.*changed"):
        second.run()
    assert not (tmp_path / "second").exists()
    # The finished run keeps its original, frozen scratch recipe for replay.
    first.to_yaml(tmp_path / "first.yaml")
    continued = _training(model, data, family, conf, tmp_path / "continued")
    assert continued.preview()["exportable"]
