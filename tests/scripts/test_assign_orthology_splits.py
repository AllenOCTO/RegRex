"""Tests for scripts/assign_orthology_splits.py."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import zarr

from regrex.data import dataset_store
from regrex.data.annotations import InvalidAnnotationError
from regrex.data.dataset_store import read_inventory, resolve
from tests.data.store_helpers import make_store

_SCRIPT = Path(__file__).parents[2] / "scripts" / "assign_orthology_splits.py"
_spec = importlib.util.spec_from_file_location("assign_orthology_splits", _SCRIPT)
assign_orthology_splits = importlib.util.module_from_spec(_spec)
sys.modules["assign_orthology_splits"] = assign_orthology_splits
_spec.loader.exec_module(assign_orthology_splits)


def _splits(train, val, test):
    return {"train": {"human": train}, "val": {"human": val}, "test": {"human": test}}


def test_split_schemes_are_added_side_by_side(tmp_path):
    store = make_store(tmp_path / "s.zarr", n_sequences=4)
    assign_orthology_splits.assign_splits_to_sequences(["human"], _splits([0, 1], [2], [3]), store)
    assign_orthology_splits.assign_splits_to_sequences(["human"], _splits([2], [0], [1]), store, column="fold_0")

    sequences = resolve(store, "human", "sequences").read()
    pd.testing.assert_series_equal(
        sequences["split"], pd.Series(["train", "train", "val", "test"], dtype=object), check_names=False
    )
    assert sequences["fold_0"].tolist() == ["val", "test", "train", "unassigned"]


def test_replacing_a_split_scheme_requires_overwrite(tmp_path):
    store = make_store(tmp_path / "s.zarr", n_sequences=4)
    assign = assign_orthology_splits.assign_splits_to_sequences
    assign(["human"], _splits([0, 1], [2], [3]), store)
    with pytest.raises(InvalidAnnotationError, match="overwrite"):
        assign(["human"], _splits([3], [2], [0, 1]), store)
    assign(["human"], _splits([3], [2], [0, 1]), store, overwrite=True)
    assert resolve(store, "human", "sequences").read()["split"].tolist() == ["test", "test", "val", "train"]


def test_written_split_carries_role_split_and_a_description(tmp_path):
    store = make_store(tmp_path / "s.zarr", n_sequences=4)
    assign_orthology_splits.assign_splits_to_sequences(["human"], _splits([0, 1], [2], [3]), store)

    ds = resolve(store, "human", "sequences").dataset()
    assert ds["split"].attrs["role"] == "split"
    assert ds["split"].attrs["description"] == assign_orthology_splits.DEFAULT_SPLIT_DESCRIPTION


def test_custom_description_is_recorded(tmp_path):
    store = make_store(tmp_path / "s.zarr", n_sequences=4)
    assign_orthology_splits.assign_splits_to_sequences(
        ["human"], _splits([0, 1], [2], [3]), store, description="A custom split description."
    )

    ds = resolve(store, "human", "sequences").dataset()
    assert ds["split"].attrs["description"] == "A custom split description."


def test_existing_column_in_any_species_blocks_every_write(tmp_path):
    store = make_store(tmp_path / "s.zarr", species="human", n_sequences=4)
    make_store(store, species="mouse", n_sequences=4)
    assign = assign_orthology_splits.assign_splits_to_sequences
    splits = {name: {"human": idx, "mouse": idx} for name, idx in (("train", [0, 1]), ("val", [2]), ("test", [3]))}
    assign(["mouse"], splits, store, column="fold_0")

    with pytest.raises(InvalidAnnotationError, match="fold_0"):
        assign(["human", "mouse"], splits, store, column="fold_0")
    assert "fold_0" not in resolve(store, "human", "sequences").read().columns


def test_multi_species_publication_is_atomic_and_retryable(tmp_path, monkeypatch):
    store = make_store(tmp_path / "s.zarr", species="human", n_sequences=4)
    make_store(store, species="mouse", n_sequences=4)
    old_splits = {name: {"human": idx, "mouse": idx} for name, idx in (("train", [0, 1]), ("val", [2]), ("test", [3]))}
    new_splits = {name: {"human": idx, "mouse": idx} for name, idx in (("train", [3]), ("val", [2]), ("test", [0, 1]))}
    assign_orthology_splits.assign_splits_to_sequences(["human", "mouse"], old_splits, store)
    before = read_inventory(zarr.open_group(store, mode="r"))
    old_entries = {species: before.entry_for(species, "sequences") for species in ("human", "mouse")}
    original_write = dataset_store._write_annotation
    calls = 0

    def fail_second_write(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected second-species failure")
        return original_write(*args, **kwargs)

    monkeypatch.setattr(dataset_store, "_write_annotation", fail_second_write)
    with pytest.raises(RuntimeError, match="second-species"):
        assign_orthology_splits.assign_splits_to_sequences(["human", "mouse"], new_splits, store, overwrite=True)

    failed_inventory = read_inventory(zarr.open_group(store, mode="r"))
    for species, old in old_entries.items():
        assert failed_inventory.entry_for(species, "sequences") == old
        assert old is not None
        assert isinstance(zarr.open_group(store, mode="r").get(old.path), zarr.Group)
        assert resolve(store, species, "sequences").read()["split"].tolist() == ["train", "train", "val", "test"]

    monkeypatch.setattr(dataset_store, "_write_annotation", original_write)
    assign_orthology_splits.assign_splits_to_sequences(["human", "mouse"], new_splits, store, overwrite=True)

    after = read_inventory(zarr.open_group(store, mode="r"))
    for species, old in old_entries.items():
        current = after.entry_for(species, "sequences")
        assert current is not None and current != old
        assert resolve(store, species, "sequences").read()["split"].tolist() == ["test", "test", "val", "train"]
        assert old is not None
        assert zarr.open_group(store, mode="r").get(old.path) is None
