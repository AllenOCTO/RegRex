"""Dataset safety boundaries and deterministic RC labels through the real loader."""

import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.storage import annotation_storage
from regrex.data.storage.annotation_access import add_annotation_variable, add_split
from regrex.data.storage.dataset import open_dataset
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.data.storage.validation import finalize_dataset
from regrex.training.data_requirements import validate_data_requirements
from regrex.utils.sequence_encoding import reverse_complement
from tests.data.store_helpers import make_store


def _module(tmp_path, *, bins=4, strands=None, pair=None, p=1, kind="continuous", setup=True):
    store = make_store(tmp_path / "data.zarr", input_length=8, output_bins=bins, track_ids=("plus", "minus", "atac"))
    add_split(store, "human", "fold", ["train", "train", "val", "val"], description="Test split.")
    if kind is not None:
        publish_target_metadata(store, "human", {"target": {"kind": kind}})
    if strands is not None:
        add_annotation_variable(store, "human", "tracks", "strand", strands, description="Strand.", role="strand")
    group = zarr.open_group(store, mode="a")["human"]
    values = np.arange(bins * 3, dtype=np.float32).reshape(bins, 3) + np.array([10, 100, 1000], dtype=np.float32)
    group["target"][:] = np.broadcast_to(values, (4, bins, 3))
    group["target"].attrs.update({"bin_size": 8 // bins, "target_mode": "central_window"})
    if pair is not None:
        group["target"].attrs["track_strand_pair"] = pair
    module = ZarrDataModule(
        store,
        "single-species",
        "human",
        {"method": "annotation", "column": "fold"},
        augmentations=[{"reverse_complement": {"p": p}}],
        num_workers=0,
    )
    if setup:
        module.setup(stage="train")
    return module, torch.tensor(values)


def _config(*, kind=True, rc=(False, True)):
    return OmegaConf.create(
        {
            "task": {
                "requires": {
                    "data": {"target_kind": ["continuous"]} if kind else {},
                    "model": {},
                    "augment": {} if rc is None else {"reverse_complement": {"stranded": list(rc)}},
                }
            }
        }
    )


@pytest.mark.parametrize("bins", [1, 4])
@pytest.mark.parametrize("stranded", [False, True])
def test_deterministic_rc_keeps_channel_meaning(tmp_path, bins, stranded):
    module, target = _module(
        tmp_path,
        bins=bins,
        strands=["+", "-", "."] if stranded else ["."] * 3,
        pair=[1, 0, 2] if stranded else None,
    )
    validate_data_requirements(_config(), module)
    seq = torch.tensor(module.train_dataset.sequences[0])
    sample = module.train_dataset[0]
    torch.testing.assert_close(sample["seq"], reverse_complement(seq), check_dtype=False)
    expected = target.flip(0)[:, [1, 0, 2]] if stranded else target.flip(0)
    torch.testing.assert_close(sample["target"], expected)


@pytest.mark.parametrize("indices", [[2], [1, 2, 0]])
def test_selected_strands_drive_training_requirements(tmp_path, indices):
    module, target = _module(tmp_path, strands=["+", "-", "."], pair=[1, 0, 2], setup=False)
    module.selection = {"zarr_root": module.zarr_root, "species": "human", "tracks": indices}
    module.setup("train")
    validate_data_requirements(_config(rc=(False,) if indices == [2] else (True,)), module)
    partners = [2] if indices == [2] else [0, 2, 1]
    torch.testing.assert_close(module.train_dataset[0]["target"], target.flip(0)[:, partners])


@pytest.mark.parametrize("bins", [1, 4])
@pytest.mark.parametrize("pair", [None, [0, 1, 2], [1, 0, 2]])
def test_unstranded_rc_requires_self_pairing_when_present(tmp_path, bins, pair):
    module, target = _module(tmp_path, bins=bins, strands=["."] * 3, pair=pair)
    if pair == [1, 0, 2]:
        with pytest.raises(ValueError, match="track_strand_pair.*unstranded tracks to themselves"):
            validate_data_requirements(_config(), module)
    else:
        validate_data_requirements(_config(), module)
        torch.testing.assert_close(module.train_dataset[0]["target"], target.flip(0))


def test_disabled_rc_does_not_apply_unstranded_permutation(tmp_path):
    module, target = _module(tmp_path, strands=["."] * 3, pair=[1, 0, 2], p=0)
    validate_data_requirements(_config(), module)
    torch.testing.assert_close(module.train_dataset[0]["target"], target)


def test_kind_independent_task_and_disabled_rc_allow_unknowns(tmp_path):
    module, _ = _module(tmp_path, kind=None, p=0)
    validate_data_requirements(_config(kind=False, rc=None), module)


@pytest.mark.parametrize("task", [{}, {"requires": None}])
def test_undeclared_task_requirements_are_rejected_with_rc_disabled(tmp_path, task):
    module, _ = _module(tmp_path, p=0)
    with pytest.raises(ValueError, match="task declares no requirements"):
        validate_data_requirements(OmegaConf.create({"task": task}), module)


def test_rc_requires_task_permission_even_with_pairing(tmp_path):
    module, _ = _module(tmp_path, strands=["+", "-", "."], pair=[1, 0, 2])
    with pytest.raises(ValueError, match="not allowed on stranded"):
        validate_data_requirements(_config(rc=(False,)), module)


def test_unknown_strand_can_be_repaired_without_rebuilding(tmp_path):
    module, _ = _module(tmp_path)
    with pytest.raises(ValueError, match="strandedness is undeclared"):
        validate_data_requirements(_config(), module)
    store = module.zarr_root
    del module  # No readers remain during publication.
    add_annotation_variable(store, "human", "tracks", "strand", ["."] * 3, description="Verified.", role="strand")
    module = ZarrDataModule(
        store,
        "single-species",
        "human",
        {"method": "annotation", "column": "fold"},
        augmentations=[{"reverse_complement": {"p": 1}}],
        num_workers=0,
    )
    module.setup(stage="train")
    validate_data_requirements(_config(), module)


@pytest.mark.parametrize("source", ["certificate", "run"])
@pytest.mark.parametrize(
    "kind,strands,pair,p,needs_kind,allowed,error",
    [
        (None, None, None, 0, False, (False, True), None),
        (None, None, None, 0, True, (False, True), "target_kind"),
        ("continuous", None, None, 0, True, (False, True), None),
        ("continuous", None, None, 1, True, (False, True), "strandedness is undeclared"),
        ("continuous", ["."] * 3, None, 1, True, (False, True), None),
        ("continuous", ["."] * 3, [1, 0, 2], 1, True, (False, True), "unstranded tracks to themselves"),
        ("continuous", ["+", "-", "."], None, 1, True, (False, True), "track_strand_pair"),
        ("continuous", ["+", "-", "."], [1, 0, 2], 1, True, (False,), "not allowed on stranded"),
        ("continuous", ["+", "-", "."], [1, 0, 2], 1, True, (False, True), None),
    ],
)
def test_reused_integrity_never_defaults_or_bypasses_task_requirements(
    tmp_path, monkeypatch, source, kind, strands, pair, p, needs_kind, allowed, error
):
    module, target = _module(tmp_path, kind=kind, strands=strands, pair=pair, p=0, setup=False)
    if source == "certificate":
        finalize_dataset(module.zarr_root)
    else:
        # A previous fit with no RC and a kind-independent task can establish integrity.
        module.begin_validation_run()
        module.set_training_requirements(_config(kind=False))
        module.setup("fit")

    def no_scan(*args, **kwargs):
        raise AssertionError("Reused integrity triggered a full scan")

    monkeypatch.setattr(annotation_storage, "_load_checked", no_scan)
    module.augmentations = [{"reverse_complement": {"p": p}}]
    module.set_training_requirements(_config(kind=needs_kind, rc=allowed))
    if error:
        with pytest.raises(ValueError, match=error):
            module.setup("fit")
        assert module.train_dataset is None and module.val_dataset is None
        assert not module.validation_report.completed
        assert module._run_validation is None
    else:
        module.setup("fit")
        assert module.validation_report.completed
        assert module.validation_report.validation_source == source
        expected = target.flip(0) if p else target
        if p and pair:
            expected = expected[:, pair]
        torch.testing.assert_close(module.train_dataset[0]["target"], expected)
    info = open_dataset(module.zarr_root).species[0]
    assert info.target_metadata.get("target", {}).get("kind") == kind
    assert (info.strand_variable is None) == (strands is None)
