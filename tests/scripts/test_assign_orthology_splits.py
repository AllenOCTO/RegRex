"""Tests for scripts/assign_orthology_splits.py."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from regrex.data.annotations import InvalidAnnotationError
from regrex.data.dataset_store import resolve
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
