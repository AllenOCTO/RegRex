"""Run metadata: the block every runner-written checkpoint carries, and its data digest."""

import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.annotation_access import add_annotation_variable
from regrex.data.lightning_datamodule import ZarrDataModule
from regrex.data.target_storage import publish_target_metadata
from regrex.training.run_metadata import (
    RUN_METADATA_KEY,
    RUN_METADATA_VERSION,
    RunMetadata,
    data_digest,
    read_run_metadata,
)
from tests.data.store_helpers import make_store

DATA = {"zarr_root": "/data/store.zarr", "mode": "single-species", "species": "human", "split_config": "fold_0"}


def test_data_digest_ignores_loader_settings_and_key_order() -> None:
    reference = data_digest(DATA)
    assert reference == data_digest({**DATA, "batch_size": 64, "num_workers": 8, "augment": ["rc"]})
    assert reference == data_digest(dict(reversed(list(DATA.items()))))
    assert len(reference) == 64


@pytest.mark.parametrize(
    "change", [{"split_config": "fold_1"}, {"selection": {"tracks": ["a"]}}, {"target_array": "x"}]
)
def test_data_digest_changes_with_the_data_identity(change: dict) -> None:
    assert data_digest({**DATA, **change}) != data_digest(DATA)


def test_read_run_metadata_is_none_without_a_block_and_rejects_a_foreign_value() -> None:
    assert read_run_metadata({"state_dict": {}}) is None
    with pytest.raises(ValueError, match="not a run metadata block"):
        read_run_metadata({RUN_METADATA_KEY: "not a block"})


def test_callback_writes_resolved_config_and_provenance_as_plain_values(tmp_path) -> None:
    cfg = OmegaConf.create({"seed": 7, "data": {**DATA, "batch_size": 4}, "lr": "${seed}"})
    callback = RunMetadata(cfg, extra={"task": "peak_regression"})
    with pytest.raises(RuntimeError, match="once training has started"):
        _ = callback.block
    trainer = torch.nn.Module()  # stands in for L.Trainer: only these three attributes are read
    trainer.accelerator, trainer.num_devices, trainer.precision = object(), 1, "32-true"  # type: ignore[attr-defined]
    callback.on_fit_start(trainer, None)  # type: ignore[arg-type]
    checkpoint: dict = {"state_dict": {}}
    callback.on_save_checkpoint(trainer, None, checkpoint)  # type: ignore[arg-type]

    block = read_run_metadata(checkpoint)
    assert block is not None and block["version"] == RUN_METADATA_VERSION
    assert block["training_config"]["lr"] == 7  # resolved, not the interpolation
    provenance = block["provenance"]
    assert provenance["seed"] == 7 and provenance["task"] == "peak_regression"
    assert provenance["data"] == {"path": DATA["zarr_root"], "species": "human", "digest": data_digest(DATA)}
    assert set(provenance["versions"]) == {"regrex", "torch", "lightning", "git_commit", "git_dirty"}
    torch.save(checkpoint, tmp_path / "c.ckpt")  # plain values: weights_only loading still works
    assert torch.load(tmp_path / "c.ckpt", weights_only=True)[RUN_METADATA_KEY] == block
    block["training_config"]["seed"] = 0  # a copy: the callback's record is unchanged
    assert callback.block["training_config"]["seed"] == 7


@pytest.mark.parametrize(
    ("kind", "strand", "expected"),
    [
        (None, None, {"target_metadata": {"target": {"kind": "continuous"}}, "strand": "."}),
        ("counts", None, {"strand": "."}),
        (None, "+", {"target_metadata": {"target": {"kind": "continuous"}}}),
        ("continuous", ".", {}),
    ],
)
def test_checkpoint_defaults_follow_current_store_declarations(tmp_path, kind, strand, expected):
    store = make_store(tmp_path / "data.zarr", track_ids=("track",))
    if kind is not None:
        publish_target_metadata(store, "human", {"target": {"kind": kind}})
    if strand is not None:
        add_annotation_variable(store, "human", "tracks", "strand", [strand], description="Strand.", role="strand")
    cfg = OmegaConf.create({"data": {**DATA, "zarr_root": store}})
    # A caller's old assumptions must not override declarations present at execution time.
    callback = RunMetadata(cfg, extra={"defaults": {"human": {"strand": "."}}, "task": "regression"})
    trainer = torch.nn.Module()
    trainer.accelerator, trainer.num_devices, trainer.precision = object(), 1, "32-true"
    trainer.datamodule = ZarrDataModule(store, "single-species", "human", {})
    callback.on_fit_start(trainer, None)
    checkpoint = {}
    callback.on_save_checkpoint(trainer, None, checkpoint)
    provenance = checkpoint[RUN_METADATA_KEY]["provenance"]
    assert provenance["defaults"] == ({"human": expected} if expected else {})
    assert provenance["task"] == "regression"
