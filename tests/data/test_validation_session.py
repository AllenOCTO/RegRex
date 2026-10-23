"""One fresh integrity check per species and setup, never a persistent certificate."""

import pickle
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import zarr
from torch.utils.data import DataLoader

from regrex.data import dataset_store
from regrex.data.annotation_access import add_split
from regrex.data.annotations import InvalidAnnotationError
from regrex.data.lightning_datamodule import ZarrDataModule
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store


def _store(path, species=("human",)):
    for name in species:
        make_store(
            path,
            species=name,
            input_length=12,
            sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["train", "train", "val", "test"]}),
        )
    return path


def _module(store, species=("human",), **kwargs):
    return ZarrDataModule(
        store,
        mode="single-species" if len(species) == 1 else "multi-species",
        species=list(species),
        split_config={"method": "annotation"},
        num_workers=0,
        **kwargs,
    )


@pytest.mark.parametrize("stage", ["train", None])
@pytest.mark.parametrize("species", [("human",), ("human", "mouse")])
@pytest.mark.parametrize("path_style", ["path", "relative", "trailing_slash"])
def test_setup_verifies_each_annotation_once(tmp_path, monkeypatch, stage, species, path_style):
    store = _store(tmp_path / "data.zarr", species)
    if path_style == "relative":
        monkeypatch.chdir(tmp_path)
        store = f"./{store.name}"
    elif path_style == "trailing_slash":
        store = f"{store}/"
    checks, scans = Counter(), Counter()
    original_check = dataset_store._load_checked
    original_hash = dataset_store._stored_sequence_hashes

    def checked(root, entry):
        checks[entry.species, entry.axis] += 1
        return original_check(root, entry)

    def hashed(group, **kwargs):
        scans[group.name] += 1
        return original_hash(group, **kwargs)

    monkeypatch.setattr(dataset_store, "_load_checked", checked)
    monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", hashed)
    dm = _module(store, species)
    dm.setup(stage)
    assert checks == {(name, axis): 1 for name in species for axis in ("sequences", "tracks")}
    assert sorted(scans.values()) == [1] * len(species)
    assert all(status.state == "ok" for status in dm.validation_report.statuses)
    assert dm.validation_report.cache_hits == len(species) * 2 * (1 if stage == "train" else 2)


def test_new_setup_rechecks_dna_even_when_inventory_is_unchanged(tmp_path):
    store = _store(tmp_path / "data.zarr")
    dm = _module(store)
    dm.setup("train")
    root = zarr.open_group(str(store), mode="a")
    before = dataset_store.read_inventory(root)
    seq = root["human/seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    assert dataset_store.read_inventory(root) == before
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        dm.setup("train")
    assert dm.train_dataset is None and dm.val_dataset is None
    assert dm.validation_report.statuses[-1].state == "invalid"


def test_republished_split_is_used_by_next_setup(tmp_path):
    store = _store(tmp_path / "data.zarr")
    dm = _module(store)
    dm.setup("train")
    before = dm.validation_report.statuses[0].entry
    add_split(str(store), "human", "split", ["val", "train", "train", "test"], description="New split.", overwrite=True)
    dm.setup("train")
    np.testing.assert_array_equal(dm.train_dataset.indices, [1, 2])
    assert dm.validation_report.statuses[0].entry != before


def test_shared_annotations_do_not_share_split_frame_mutations(tmp_path):
    dm = _module(_store(tmp_path / "data.zarr"))
    dm.setup("train")
    assert dm.train_dataset._sequences_ref is dm.val_dataset._sequences_ref
    dm.train_dataset._sequences.loc[0, "split"] = "test"
    assert dm.val_dataset._sequences.loc[0, "split"] == "train"
    restored = pickle.loads(pickle.dumps(dm.val_dataset))
    np.testing.assert_array_equal(restored.indices, dm.val_dataset.indices)
    assert restored[0]["seq"].shape == dm.val_dataset[0]["seq"].shape


def test_changed_generation_during_setup_leaves_no_datasets(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    dm = _module(store)
    original = dm._make_dataset

    def make(split, *args, **kwargs):
        result = original(split, *args, **kwargs)
        if split == "train":
            add_split(
                str(store), "human", "split", ["train", "val", "val", "test"], description="Changed.", overwrite=True
            )
        return result

    monkeypatch.setattr(dm, "_make_dataset", make)
    with pytest.raises(InvalidAnnotationError, match="changed during"):
        dm.setup("train")
    assert dm.train_dataset is None and dm.val_dataset is None


def test_unverified_setup_never_reports_full_verification(tmp_path, monkeypatch):
    dm = _module(_store(tmp_path / "data.zarr"), verify_annotations=False)

    def fail(*args, **kwargs):
        raise AssertionError("unverified setup ran integrity scans")

    monkeypatch.setattr(dataset_store, "_load_checked", fail)
    dm.setup("train")
    assert dm.validation_report.statuses == ()
    assert not dm.train_dataset._sequences_ref.verified


def test_shared_dataset_can_be_sent_to_spawned_worker(tmp_path):
    dm = _module(_store(tmp_path / "data.zarr"))
    dm.setup("train")
    batches = list(DataLoader(dm.val_dataset, batch_size=1, num_workers=1, multiprocessing_context="spawn"))
    assert len(batches) == 1
    np.testing.assert_array_equal(batches[0]["seq"][0].numpy(), dm.val_dataset[0]["seq"])


def test_standalone_dataset_still_verifies_each_construction(tmp_path, monkeypatch):
    from regrex.data.zarr_dataset import SingleSpecieDataset

    store = _store(tmp_path / "data.zarr")
    original = dataset_store._stored_sequence_hashes
    scans = []

    def hashed(group, **kwargs):
        scans.append(group.name)
        return original(group, **kwargs)

    monkeypatch.setattr(dataset_store, "_stored_sequence_hashes", hashed)
    for split in ("train", "val"):
        SingleSpecieDataset(store, split, "human", {"method": "annotation"})
    assert len(scans) == 2


def test_final_metadata_change_aborts_setup(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    dm = _module(store)
    original = dm._make_dataset

    def make(split, *args, **kwargs):
        result = original(split, *args, **kwargs)
        if split == "val":
            zarr.open_group(str(store), mode="a")["human/seq"].attrs["shift_pad"] = 1
        return result

    monkeypatch.setattr(dm, "_make_dataset", make)
    with pytest.raises(InvalidAnnotationError, match="changed during"):
        dm.setup("train")
    assert dm.train_dataset is None and dm.val_dataset is None
    assert not dm.validation_report.completed
