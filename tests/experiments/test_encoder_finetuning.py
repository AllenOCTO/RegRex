"""Pretrained-encoder fine-tuning through ``Training.run``: a head attached at a backbone cut point
with the cut point's layers trainable, selected-best reload and fresh-process reconstruction.

The mechanics run on the tiny encoder stand-in (``tests.api.test_model.TinyEncoderModel``). The
real pretrained AlphaGenome encoder with the packaged ``mpra`` head at the 281 bp lentiMPRA
construct length is ``heavy``: it downloads the published weights (~0.9 GB) and writes a
full-model checkpoint (~2.5 GB).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import torch
import yaml

import regrex as rr
import regrex.experiments as rexp
from regrex.data.storage.annotation_access import add_split
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.models.base import CutPoint, ModelConstraints
from regrex.models.head_builder import AttachedHeadModel, attach_head
from regrex.training.batch_utils import support_mask_from_content
from regrex.utils.sequence_utils import content_mask_for_length
from tests.api.test_model import TinyEncoderModel
from tests.data.store_helpers import make_store
from tests.experiments.test_training_run import OVERRIDES, _changed, _initial, _state

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK = "activity"
# The scalar task composes no profile-plotting callbacks, so those null overrides do not apply.
SCALAR_OVERRIDES = [override for override in OVERRIDES if not override.startswith("callbacks.")]
# Half TinyEncoderModel's 64 bp backbone floor: a head at its encoder cut point (no minimum) must
# still train, because the cut point's constraints, not the backbone's, bind the data length.
# The encoder yields ceil(L / 8) bins of 4 channels.
TINY_LENGTH = 32
TINY_HEAD = {
    "_target_": "regrex.models.readout_head.ScalarReadoutHead",
    "attach": "encoder",
    "pooling": {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": "auto"},
    "hidden_sizes": [8],
    "dropout": 0.0,
}
TINY_CHECKPOINT = {"_target_": f"{__name__}.load_encoder_group_model", "input_length": TINY_LENGTH}
ALPHAGENOME_REPO, ALPHAGENOME_FILE = "gtca/alphagenome_pytorch", "model_all_folds.safetensors"
MPRA_LENGTH = 281  # the lentiMPRA construct: 3 encoder bins at 128 bp
N_TRAIN, N_VAL = 6, 2


class EncoderGroupModel(TinyEncoderModel):
    """The tiny encoder backbone whose ``encoder`` cut point declares an ``encoder`` freezing group, as AlphaGenome's does."""

    cut_points = MappingProxyType(
        {
            "encoder": CutPoint(
                bin_size=8, channels=4, constraints=ModelConstraints("profile"), freezing={"encoder": ("encoder",)}
            )
        }
    )


def create_encoder_group_model(target_names: list[str], **params: Any) -> EncoderGroupModel:
    return EncoderGroupModel(target_names, **params)


def load_encoder_group_model(input_length: int) -> EncoderGroupModel:
    """A "pretrained" backbone: the deterministic stand-in's weights under a fixed seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return EncoderGroupModel([TRACK], input_length=input_length)


def _store(root: Path, input_length: int, *, species: str = "human") -> rr.Data:
    """A continuous one-track scalar store whose ``fold_0`` split puts the first rows in training."""
    store = make_store(
        root / "constructs.zarr",
        species=species,
        n_sequences=N_TRAIN + N_VAL,
        input_length=input_length,
        output_bins=1,
        track_ids=(TRACK,),
    )
    add_split(store, species, "fold_0", ["train"] * N_TRAIN + ["val"] * N_VAL, description="Synthetic fold.")
    publish_target_metadata(store, species, {"target": {"kind": "continuous"}})
    return rr.Data(store).select(species=species).split("fold_0")


def _tiny_model(root: Path, data: rr.Data) -> rr.Model:
    conf = root / "lab" / "model"
    conf.mkdir(parents=True)
    (conf / "tiny_encoder.yaml").write_text(yaml.safe_dump({"_target_": f"{__name__}.create_encoder_group_model"}))
    return rr.Model("tiny_encoder", checkpoint=TINY_CHECKPOINT, head=TINY_HEAD, data=data, config_dirs=[root / "lab"])


def _training(model: rr.Model, data: rr.Data, out: Path, groups: list[str], **kwargs: Any) -> rexp.Training:
    return rexp.Training(
        model=model,
        data=data,
        task="mpra_regression",
        max_epochs=1,
        batch_size=2,
        num_workers=0,
        augment=[],  # the task forbids reverse-complement augmentation, which the finetune setup composes
        freezing={"unfreeze_groups": groups},
        output_dir=out,
        overrides=[*SCALAR_OVERRIDES, "callbacks.model_checkpoint.save_top_k=1", *kwargs.pop("overrides", [])],
        **kwargs,
    )


def _named(module: torch.nn.Module, prefix: str) -> set[str]:
    return {name for name, _ in module.named_parameters() if name.startswith(prefix)}


def _predict(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    module.eval()
    with torch.no_grad():
        return module(x).cpu()


def _assert_best_reloads(result: rexp.TrainingResult, data: rr.Data) -> torch.Tensor:
    """The selected best checkpoint reloads into an independent Model with the same state and predictions."""
    module = result.model.module
    reloaded = result.load_model("best").module
    assert reloaded is not module and type(reloaded) is AttachedHeadModel
    assert list(reloaded.target_names) == list(module.target_names) == [TRACK]
    assert (reloaded.input_length, reloaded.output_bins, reloaded.bin_size) == (module.input_length, 1, 1)
    state, restored = _state(module), _state(reloaded)
    assert state.keys() == restored.keys()
    assert not _changed({n: t.cpu() for n, t in state.items()}, {n: t.cpu() for n, t in restored.items()})
    val = torch.as_tensor(data.seq()[N_TRAIN:])
    predictions = _predict(module.cpu(), val)
    torch.testing.assert_close(_predict(reloaded.cpu(), val), predictions)
    assert predictions.shape == (N_VAL, 1, 1) and torch.isfinite(predictions).all()
    assert predictions.std() > 0, "degenerate (constant) predictions"
    return predictions


@pytest.mark.parametrize("groups", [["encoder", "head"], ["head"]])
def test_attached_head_trains_the_requested_cut_point_groups(tmp_path: Path, groups: list[str]) -> None:
    """``freezing.unfreeze_groups`` reaches the cut point's groups: the encoder trains only when asked to."""
    data = _store(tmp_path, TINY_LENGTH)
    model = _tiny_model(tmp_path, data)
    training = _training(model, data, tmp_path / "run", groups, learning_rate=1e-2)
    initial = _initial(training)
    result = training.run()

    module = model.module
    assert result.model is model and type(module) is AttachedHeadModel and type(module.base_model) is EncoderGroupModel
    encoder, readout, unused = (
        _named(module, "base_model.encoder."),
        _named(module, "readout."),
        _named(module, "base_model.head."),
    )
    assert encoder and readout and unused
    expected = (encoder if "encoder" in groups else set()) | readout
    assert {n for n, p in module.named_parameters() if p.requires_grad} == expected
    changed = _changed(initial, _state(module))
    assert changed == expected, f"changed {sorted(changed ^ expected)} differ from the trainable set"
    _assert_best_reloads(result, data)


def test_flatten_head_scores_an_all_fill_row_and_support_excludes_it() -> None:
    """The packaged MPRA head (``FlattenPool``) does not consume the content mask: an all-fill row is
    forwarded (and predicted from its fill) instead of aborting the batch, and the scalar support
    rule marks exactly that row unsupervised. A span-pooling head still refuses it explicitly."""
    backbone = TinyEncoderModel([TRACK], input_length=TINY_LENGTH)
    flatten, _ = attach_head(backbone, TINY_HEAD, num_tracks=1, input_length=TINY_LENGTH)
    assert not flatten.consumes_content_mask
    x = torch.randint(0, 4, (3, TINY_LENGTH))
    content_mask = torch.stack(
        [
            torch.as_tensor(content_mask_for_length(TINY_LENGTH, TINY_LENGTH)),
            torch.as_tensor(content_mask_for_length(TINY_LENGTH // 2, TINY_LENGTH)),
            torch.zeros(TINY_LENGTH, dtype=torch.bool),  # a row with no recorded content at all
        ]
    )
    assert content_mask.shape == (3, TINY_LENGTH) and not content_mask[2].any()

    predictions = flatten(x, content_mask=content_mask)
    assert predictions.shape == (3, 1, 1) and torch.isfinite(predictions).all()
    support = support_mask_from_content(content_mask, output_bins=1, bin_size=1, output_geometry="scalar")
    assert support.tolist() == [[True], [True], [False]]

    adaptive_head = {
        **TINY_HEAD,
        "pooling": {"_target_": "regrex.models.pooling.AdaptiveAvgPoolFlatten", "output_bins": 2},
    }
    adaptive, _ = attach_head(backbone, adaptive_head, num_tracks=1, input_length=TINY_LENGTH)
    assert adaptive.consumes_content_mask
    with pytest.raises(ValueError, match="non-empty valid span for every sample"):
        adaptive(x, content_mask=content_mask)


_RELOAD_IN_FRESH_PROCESS = """
import json, sys
import numpy as np, torch
import regrex as rr
module = rr.Model.from_checkpoint(sys.argv[1], checkpoint_source="local").module.eval()
x = torch.as_tensor(np.load(sys.argv[2]))
with torch.no_grad():
    predictions = module(x)
json.dump({"predictions": predictions.flatten().tolist(), "target_names": list(module.target_names),
           "input_length": module.input_length}, sys.stdout)
"""


@pytest.mark.heavy(
    f"downloads the pretrained AlphaGenome weights (~0.9 GB) from the Hugging Face Hub ({ALPHAGENOME_REPO}), "
    "runs the full 450M-parameter module and writes a ~2.5 GB checkpoint"
)
def test_pretrained_alphagenome_encoder_finetunes_through_training_run(tmp_path: Path) -> None:
    """The real pretrained encoder at the 281 bp construct length: encoder and ``mpra`` head train, every other
    published tensor (transformer, decoder, heads and the encoder's normalization buffers) stays as published,
    and the best checkpoint reloads in this and in a fresh process."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from regrex.models.alphagenome import ALPHAGENOME_ENCODER_BIN_SIZE, ALPHAGENOME_MIN_INPUT_LENGTH, AlphaGenomeWrapper

    assert MPRA_LENGTH < ALPHAGENOME_MIN_INPUT_LENGTH  # below the transformer's floor; the encoder cut point has none
    data = _store(tmp_path, MPRA_LENGTH, species="Homo_sapiens")
    model = rr.Model("alphagenome", checkpoint="alphagenome_all_folds", head="mpra", data=data)
    assert model.config["head"]["pooling"]["n_bins"] == -(-MPRA_LENGTH // ALPHAGENOME_ENCODER_BIN_SIZE) == 3
    training = _training(model, data, tmp_path / "run", ["encoder", "head"], learning_rate=1e-4)
    assert training.preview()["compatibility"]["status"] != "incompatible"
    result = training.run()

    module = model.module
    assert type(module) is AttachedHeadModel and type(module.base_model) is AlphaGenomeWrapper
    assert (module.input_length, module.output_bins, module.bin_size) == (MPRA_LENGTH, 1, 1)
    encoder, readout = _named(module, "base_model.model.encoder."), _named(module, "readout.")
    assert {n for n, p in module.named_parameters() if p.requires_grad} == encoder | readout

    published = load_file(hf_hub_download(ALPHAGENOME_REPO, ALPHAGENOME_FILE), device="cpu")
    state = {n: t.detach().cpu() for n, t in [*module.named_parameters(), *module.named_buffers()]}
    missing = [name for name in published if f"base_model.model.{name}" not in state]
    assert not missing, missing[:5]
    changed = {name for name, value in published.items() if not torch.equal(state[f"base_model.model.{name}"], value)}
    assert changed == {name[len("base_model.model.") :] for name in encoder}, sorted(changed ^ encoder)[:5]
    assert all(name.startswith("encoder.") for name in changed)
    assert len(changed) == 67 and sum(state[f"base_model.model.{n}"].numel() for n in changed) == 89_972_992

    predictions = _assert_best_reloads(result, data)
    rows = tmp_path / "val_rows.npy"
    import numpy as np

    np.save(rows, data.seq()[N_TRAIN:])
    completed = subprocess.run(
        [sys.executable, "-c", _RELOAD_IN_FRESH_PROCESS, str(result.best_checkpoint), str(rows)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    fresh = json.loads(completed.stdout.strip().splitlines()[-1])
    assert fresh["target_names"] == [TRACK] and fresh["input_length"] == MPRA_LENGTH
    torch.testing.assert_close(torch.tensor(fresh["predictions"]), predictions.flatten())
