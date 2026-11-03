"""One fresh integrity check per species and setup, never a persistent certificate."""

import pickle
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage import annotation_storage, dataset_store, sequence_integrity
from regrex.data.storage.annotation_access import add_split
from regrex.data.storage.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.data.storage.validation_session import ValidationSession
from regrex.utils.sequence_encoding import NUM_BASES
from scripts.benchmark_data_startup import _count_work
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


@pytest.mark.parametrize("stage", ["train", "test", None])
@pytest.mark.parametrize("species", [("human",), ("human", "mouse")])
def test_setup_verifies_each_annotation_once(tmp_path, monkeypatch, stage, species):
    store = _store(tmp_path / "data.zarr", species)
    checks, scans = Counter(), Counter()
    original_check = annotation_storage._load_checked
    original_hash = sequence_integrity._iter_stored_sequence_hashes

    def checked(root, entry):
        checks[entry.species, entry.axis] += 1
        return original_check(root, entry)

    def hashed(group, **kwargs):
        scans[group.name] += 1
        return original_hash(group, **kwargs)

    monkeypatch.setattr(annotation_storage, "_load_checked", checked)
    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", hashed)
    dm = _module(store, species)
    dm.setup(stage)
    assert checks == {(name, axis): 1 for name in species for axis in ("sequences", "tracks")}
    assert sorted(scans.values()) == [1] * len(species)
    assert all(status.state == "ok" for status in dm.validation_report.statuses)
    splits = {"train": ("train", "val"), "test": ("test",), None: ("train", "val", "test")}[stage]
    assert dm.validation_report.cache_hits == len(species) * 2 * len(splits)
    for split, indices in {"train": [0, 1], "val": [2], "test": [3]}.items():
        dataset = getattr(dm, f"{split}_dataset")
        if split not in splits:
            assert dataset is None
            continue
        datasets = {species[0]: dataset} if len(species) == 1 else dataset.datasets
        assert set(datasets) == set(species)
        for selected in datasets.values():
            np.testing.assert_array_equal(selected.indices, indices)


@pytest.mark.parametrize("path_style", ["relative", "trailing_slash"])
def test_multispecies_setup_accepts_equivalent_path_spellings(tmp_path, monkeypatch, path_style):
    species = ("human", "mouse")
    store = _store(tmp_path / "data.zarr", species)
    monkeypatch.chdir(tmp_path)
    path = f"./{store.name}" if path_style == "relative" else f"{store}/"
    dm = _module(path, species)
    dm.setup("train")
    for name in species:
        np.testing.assert_array_equal(dm.train_dataset.datasets[name].indices, [0, 1])
        np.testing.assert_array_equal(dm.val_dataset.datasets[name].indices, [2])


def test_shared_and_standalone_samples_match(tmp_path):
    store = _store(tmp_path / "data.zarr")
    dm = _module(store)
    dm.setup(None)
    for split in ("train", "val", "test"):
        shared = getattr(dm, f"{split}_dataset")
        standalone = SingleSpecieDataset(store, split, "human", {"method": "annotation"})
        assert shared.celltype_names == standalone.celltype_names
        np.testing.assert_array_equal(shared.indices, standalone.indices)
        for index in range(len(standalone)):
            actual, expected = shared[index], standalone[index]
            assert actual.keys() == expected.keys()
            for key, value in expected.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
                else:
                    assert actual[key] == value


def test_setup_metadata_traversal_scales_linearly_with_species(tmp_path):
    measured = []
    for species in (("human",), ("human", "mouse")):
        store = _store(tmp_path / f"{len(species)}.zarr", species)
        with _count_work() as counts:
            _module(store, species).setup("train")
        measured.append(counts)
    single, multi = measured
    # Opening and final checks cover the whole store; intermediate checks are local.
    assert single.layout_species_visits > 0
    assert single.array_metadata_visits > 0
    assert multi.layout_species_visits == 2 * single.layout_species_visits
    assert multi.array_metadata_visits == 2 * single.array_metadata_visits
    assert multi.annotation_presence_checks == 2 * single.annotation_presence_checks
    assert multi.root_metadata_opens <= 2 * single.root_metadata_opens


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

    monkeypatch.setattr(annotation_storage, "_load_checked", fail)
    dm.setup("train")
    assert dm.validation_report.statuses == ()
    assert not dm.train_dataset._sequences_ref.verified


@pytest.mark.slow
def test_shared_dataset_can_be_sent_to_spawned_worker(tmp_path):
    dm = _module(_store(tmp_path / "data.zarr"))
    dm.setup("train")
    batches = list(DataLoader(dm.val_dataset, batch_size=1, num_workers=1, multiprocessing_context="spawn"))
    assert len(batches) == 1
    np.testing.assert_array_equal(batches[0]["seq"][0].numpy(), dm.val_dataset[0]["seq"])


def test_standalone_dataset_still_verifies_each_construction(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    original = sequence_integrity._iter_stored_sequence_hashes
    scans = []

    def hashed(group, **kwargs):
        scans.append(group.name)
        return original(group, **kwargs)

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", hashed)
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


@pytest.mark.parametrize("change", ["metadata", "missing_generation"])
def test_final_check_covers_species_not_currently_being_constructed(tmp_path, monkeypatch, change):
    store = _store(tmp_path / "data.zarr", ("human", "mouse"))
    dm = _module(store, ("human", "mouse"))
    original = dm._make_dataset

    def make(split, *args, **kwargs):
        result = original(split, *args, **kwargs)
        if split == "val":
            root = zarr.open_group(str(store), mode="a")
            if change == "metadata":
                root["human/seq"].attrs["shift_pad"] = 1
            else:
                entry = dataset_store.read_inventory(root).entry_for("human", "tracks")
                del root[entry.path]
        return result

    monkeypatch.setattr(dm, "_make_dataset", make)
    error = InvalidAnnotationError if change == "metadata" else MissingAnnotationError
    with pytest.raises(error):
        dm.setup("train")
    assert dm.train_dataset is None and dm.val_dataset is None
    assert not dm.validation_report.completed


def test_failed_presence_check_closes_session(tmp_path):
    path = _store(tmp_path / "data.zarr")
    session = ValidationSession(str(path), ["human"])
    session.resolve("human", "tracks")
    entry = session.inventory.entry_for("human", "tracks")
    del zarr.open_group(str(path), mode="a")[entry.path]
    with pytest.raises(MissingAnnotationError):
        session.resolve("human", "tracks")
    with pytest.raises(RuntimeError, match="closed"):
        session.resolve("human", "tracks")
    assert not session.report.completed
