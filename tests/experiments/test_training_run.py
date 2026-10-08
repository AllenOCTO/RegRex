"""``Training.run``: four model families trained and finetuned through the public API.

Each family's model config is the packaged one at reduced width (written to a temporary
``model/`` directory), trained on a small synthetic store on the CPU. AlphaGenome has no size
options, so its cases build the full ~450M-parameter architecture and are ``slow``. The
oracle for "the run trained these weights" is the same declaration built under the run seed,
which reproduces the run's initial weights exactly.
"""

import shutil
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
from regrex._config import _config_path
from regrex.data.annotation_access import add_split
from regrex.data.target_storage import publish_target_metadata
from regrex.models._model_state import _ModelState
from regrex.models.alphagenome import AlphaGenomeWrapper
from regrex.models.borzoi import BorzoiWrapper
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.enformer import EnformerWrapper
from regrex.models.head_adapters import AlphaGenomeAdapter, BorzoiAdapter, DilatedCNNAdapter, EnformerAdapter
from tests.data.store_helpers import make_store

TRACKS = ("track_c", "track_a", "track_b")  # unsorted, to expose reordering
NEW_TRACKS = ("new_b", "new_a")
# Bounded CPU runs: no W&B, no plotting callbacks, fp32.
OVERRIDES = (
    "~logger",
    "trainer.accelerator=cpu",
    "trainer.devices=1",
    "trainer.precision=32",
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    "data.pin_memory=false",
    "matmul_precision=null",
    "callbacks.correlation_heatmap=null",
    "callbacks.visualize_tracks=null",
)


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
    ),
    # From random weights, Adam at 1e-4 underflows the ATAC head's softplus to all-zero output.
    # Its RMSBatchNorm always normalizes with the stored running_var.
    "alphagenome": Family(AlphaGenomeWrapper, AlphaGenomeAdapter, "profile_regression", 2048, 16, {}, 1e-6, False),
}
FAMILY_PARAMS = [pytest.param(name, marks=[pytest.mark.slow] if name == "alphagenome" else []) for name in FAMILIES]


def _data(root: Path, family: Family, tracks: tuple[str, ...], name: str) -> rr.Data:
    store = make_store(
        root / f"{name}.zarr",
        species="human",
        n_sequences=12,
        input_length=family.input_length,
        output_bins=family.output_bins,
        track_ids=tracks,
    )
    add_split(store, "human", "fold_0", ["train"] * 8 + ["val"] * 4, description="Synthetic fold.")
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    return rr.Data(store).select(species="human").split("fold_0")


def _config_dir(root: Path, name: str, family: Family) -> Path:
    """Write the packaged ``model/<name>.yaml`` at reduced width as ``model/tiny_<name>.yaml``."""
    config = yaml.safe_load((Path(_config_path()) / "model" / f"{name}.yaml").read_text())
    (root / "conf" / "model").mkdir(parents=True, exist_ok=True)
    geometry = {"input_length": family.input_length, "output_bins": family.output_bins}
    (root / "conf" / "model" / f"tiny_{name}.yaml").write_text(yaml.safe_dump({**config, **family.width, **geometry}))
    return root / "conf"


def _training(model: rr.Model, data: rr.Data, family: Family, conf: Path, out: Path, **kwargs) -> rexp.Training:
    kwargs = {"max_epochs": 1, "learning_rate": family.learning_rate, **kwargs}
    return rexp.Training(
        model=model,
        data=data,
        task=family.task,
        batch_size=4,
        num_workers=0,
        augment=[],
        output_dir=out,
        config_dirs=[conf],
        overrides=list(OVERRIDES),
        **kwargs,
    )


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


def test_loaded_model_trains_from_its_current_weights(tmp_path):
    """A loaded Model trains from its current, edited weights, and a rerun needs a fresh Model."""
    family = FAMILIES["dilated_cnn"]
    conf, data = _config_dir(tmp_path, "dilated_cnn", family), _data(tmp_path, family, TRACKS, "data")
    first = _training(rr.Model("tiny_dilated_cnn", config_dirs=[conf]), data, family, conf, tmp_path / "a").run()

    model = rr.Model.from_checkpoint(first.best_checkpoint)
    with torch.no_grad():
        model.module.first_conv.weight.add_(1.0)  # an edit no checkpoint holds
    edited = model.module.first_conv.weight.detach().clone()
    training = _training(model, data, family, conf, tmp_path / "b", freezing={"unfreeze_groups": ["head"]})
    result = training.run()
    torch.testing.assert_close(model.module.first_conv.weight, edited, rtol=0, atol=0)
    _assert_reloads(result, data, TRACKS, family)

    with pytest.raises(FileExistsError, match="already holds checkpoints"):
        training.run()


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
        overrides=[*OVERRIDES, "callbacks.model_checkpoint.mode=max"],  # select the worst epoch
    )
    result = training.run()
    assert result.last_checkpoint is not None and not result.best_checkpoint.name.startswith("epoch=02")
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


@pytest.mark.parametrize(("value", "error"), [(float("nan"), None), (-1.0, "targets.finite_nonnegative")])
def test_run_checks_every_unmasked_target(tmp_path, value, error):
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
