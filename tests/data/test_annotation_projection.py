"""Partition previews read one selected annotation column, never certify the store."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.storage import annotation_storage, dataset_store
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import InvalidAnnotationError, MissingAnnotationError
from regrex.data.storage.dataset_store import INVENTORY_ATTR, read_inventory
from regrex.training.composition import training_data
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store

FOLD = ["train", "val", "test", "unassigned", "train"]
CHROMOSOMES = ["chr1", "chr2", "chr3", "chr4", "chr1"]


@pytest.fixture
def store(tmp_path: Path) -> str:
    return make_store(
        tmp_path / "data.zarr",
        sequences=pd.DataFrame(
            {
                "id": [f"s{i}" for i in range(len(FOLD))],
                "chromosome": CHROMOSOMES,
                "start": np.arange(len(FOLD)) * 10,
                "end": np.arange(len(FOLD)) * 10 + 8,
                "fold_0": FOLD,
                "other": np.arange(len(FOLD)),
            }
        ),
    )


def _generation(store: str) -> zarr.Group:
    root = zarr.open_group(store, mode="a")
    entry = read_inventory(root).entry_for("human", "sequences")
    assert entry is not None
    return root[entry.path]


def _read(store: str, rows: list[int] | None = None) -> pd.DataFrame:
    return annotation_storage._read_partition_column(store, "human", "fold_0", rows=rows).to_frame()


def _guard_reads(monkeypatch: pytest.MonkeyPatch, allowed: set[str]) -> list[tuple[str, Any]]:
    """Guard both basic and orthogonal Zarr reads, including annotation and core IDs."""
    reads = []
    basic = zarr.Array.get_basic_selection
    orthogonal = zarr.Array.get_orthogonal_selection

    def checked_basic(self: zarr.Array, selection: Any, *args: Any, **kwargs: Any) -> Any:
        assert self.path in allowed, f"Unexpected array value read: {self.path}"
        reads.append((self.path, selection))
        return basic(self, selection, *args, **kwargs)

    def checked_orthogonal(self: zarr.Array, selection: Any, *args: Any, **kwargs: Any) -> Any:
        assert self.path in allowed, f"Unexpected array value read: {self.path}"
        reads.append((self.path, selection))
        return orthogonal(self, selection, *args, **kwargs)

    monkeypatch.setattr(zarr.Array, "get_basic_selection", checked_basic)
    monkeypatch.setattr(zarr.Array, "get_orthogonal_selection", checked_orthogonal)
    return reads


@pytest.mark.parametrize("rows", [None, [], [4, 1, 0], [2, 2, 0], [-1, 0]])
def test_only_requested_column_and_positions_are_read(
    store: str, monkeypatch: pytest.MonkeyPatch, rows: list[int] | None
) -> None:
    path = _generation(store)["fold_0"].path
    reads = _guard_reads(monkeypatch, {path})
    result = _read(store, rows)
    expected_rows = list(range(len(FOLD))) if rows is None else rows
    assert result.to_dict("list") == {"fold_0": [FOLD[i] for i in expected_rows]}
    assert result.index.equals(pd.RangeIndex(len(expected_rows)))
    assert len(reads) == 1
    selection = reads[0][1]
    selection = selection[0] if isinstance(selection, tuple) else selection
    if rows is None:
        assert selection == slice(None)
    else:
        np.testing.assert_array_equal(selection, [i % len(FOLD) for i in rows])


def test_chromosome_reads_only_selected_values(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    group = _generation(store)
    _guard_reads(monkeypatch, {group["chromosome"].path})
    result = annotation_storage._read_partition_column(store, "human", "chromosome", rows=[4, 1])
    assert result.name == "chromosome"
    assert result.tolist() == ["chr1", "chr2"]


def test_non_partition_column_is_rejected_before_reading(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _guard_reads(monkeypatch, set())
    with pytest.raises(InvalidAnnotationError, match="expected role 'split'"):
        annotation_storage._read_partition_column(store, "human", "other")


@pytest.mark.parametrize("corruption", ["dna", "ids", "annotation_ids", "other", "hash", "coordinates"])
def test_unrelated_corruption_is_not_read_or_certified(store: str, corruption: str) -> None:
    group = _generation(store)
    root = zarr.open_group(store, mode="a")
    if corruption == "dna":
        root["human/seq"][0, 0] = (int(root["human/seq"][0, 0]) + 1) % NUM_BASES
    elif corruption == "ids":
        root["human/id"][0] = "wrong"
    elif corruption == "annotation_ids":
        group["sequence"][0] = "wrong"
    elif corruption == "other":
        group["other"].attrs["role"] = "invalid"
    elif corruption == "hash":
        group["seq_sha256"][0] = "broken"
    else:
        group["start"][0] = -1
    assert _read(store, [1, 0])["fold_0"].tolist() == ["val", "train"]
    with pytest.raises(InvalidAnnotationError):
        resolve(store, "human", "sequences", verify=True)


def test_unverified_full_read_still_validates_unrelated_variables(store: str) -> None:
    _generation(store)["other"].attrs["role"] = "invalid"
    assert len(_read(store)) == len(FOLD)
    ref = resolve(store, "human", "sequences", verify=False)
    assert ref.verified is False
    with pytest.raises(InvalidAnnotationError, match="unknown role"):
        ref.read(["fold_0"])


def test_invalid_split_values_fail_only_when_selected(store: str) -> None:
    _generation(store)["fold_0"][2] = "invalid"
    assert _read(store, [4, 1])["fold_0"].tolist() == ["train", "val"]
    assert _read(store, []).empty
    for rows in (None, [2], [4, 2]):
        with pytest.raises(InvalidAnnotationError, match="unknown split value"):
            _read(store, rows)


@pytest.mark.parametrize("role", [None, "coordinate", "strand", "invalid"])
def test_split_requires_declared_role(store: str, role: str | None) -> None:
    _generation(store)["fold_0"].attrs["role"] = role
    with pytest.raises(InvalidAnnotationError, match="role"):
        _read(store, [])


@pytest.mark.parametrize("malformation", ["missing", "group", "rows", "rank", "dimension", "dtype", "description"])
def test_malformed_requested_variable_fails(store: str, malformation: str) -> None:
    group = _generation(store)
    attrs = dict(group["fold_0"].attrs)
    if malformation == "description":
        group["fold_0"].attrs["description"] = " "
    else:
        del group["fold_0"]
        if malformation == "group":
            group.create_group("fold_0")
        elif malformation != "missing":
            shape = (4,) if malformation == "rows" else (5, 1) if malformation == "rank" else (5,)
            dims = (
                ("sequence", "extra")
                if malformation == "rank"
                else ("wrong",)
                if malformation == "dimension"
                else ("sequence",)
            )
            array = group.create_array(
                "fold_0", shape=shape, dtype="int64" if malformation == "dtype" else str, dimension_names=dims
            )
            array.attrs.update(attrs)
    with pytest.raises(InvalidAnnotationError):
        _read(store, [])


@pytest.mark.parametrize("value", ["", " "])
def test_chromosome_must_be_nonempty(store: str, value: str) -> None:
    _generation(store)["chromosome"][1] = value
    with pytest.raises(InvalidAnnotationError, match="chromosome must be non-empty"):
        annotation_storage._read_partition_column(store, "human", "chromosome", rows=[1])


@pytest.mark.parametrize("registered", [False, True])
def test_annotation_presence_required(store: str, registered: bool) -> None:
    root = zarr.open_group(store, mode="a")
    group = _generation(store)
    if registered:
        del root[group.path]
    else:
        root.attrs[INVENTORY_ATTR] = {"entries": []}
    with pytest.raises(MissingAnnotationError):
        _read(store)


def test_fresh_inventory_detects_generation_change(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def changing_inventory(root: zarr.Group) -> Any:
        nonlocal calls
        inventory = read_inventory(root)
        calls += 1
        if calls == 1:
            entry = inventory.entry_for("human", "sequences")
            assert entry is not None
            writer = zarr.open_group(store, mode="a")
            writer.attrs[INVENTORY_ATTR] = inventory.with_entry(replace(entry, path=entry.path + "-new")).to_dict()
        return inventory

    monkeypatch.setattr(dataset_store, "read_inventory", changing_inventory)
    with pytest.raises(InvalidAnnotationError, match="generation changed"):
        _read(store, [0])
    assert calls == 2


@pytest.mark.parametrize("rows", [[5], [-6], [1.5], [True], [[1]]])
def test_invalid_positions_fail_before_value_reads(store: str, monkeypatch: pytest.MonkeyPatch, rows: Any) -> None:
    _guard_reads(monkeypatch, set())
    with pytest.raises((ValueError, IndexError), match="positions"):
        _read(store, rows)


@pytest.mark.parametrize("rows", [None, [], [4, 1], [2, 0, 1], [4, 4, 1]])
@pytest.mark.parametrize("method", ["annotation", "chromosome"])
def test_training_counts_only_projected_rows(
    store: str, monkeypatch: pytest.MonkeyPatch, rows: list[int] | None, method: str
) -> None:
    column = "fold_0" if method == "annotation" else "chromosome"
    split = {
        "method": method,
        "column": column,
        "train_chroms": "auto",
        "val_chroms": ["chr2"],
        "test_chroms": ["chr3"],
    }
    preview = {
        "path": store,
        "species": {
            "human": {"split": split, "target_metadata": {"target": {"kind": "continuous"}}, "stranded": False}
        },
    }
    reads = _guard_reads(monkeypatch, {_generation(store)[column].path})
    snapshot = training_data(preview, {"human": ("t0", "t1")}, {"selection": {"sequences": rows}})
    selected = list(range(len(FOLD))) if rows is None else rows
    assignments = FOLD if method == "annotation" else ["train", "val", "test", "train", "train"]
    assert snapshot.partitions == {
        name: sum(assignments[i] == name for i in selected) for name in ("train", "val", "test")
    }
    assert len(reads) == 1
    if rows is not None:
        selection = reads[0][1]
        np.testing.assert_array_equal(selection[0] if isinstance(selection, tuple) else selection, rows)
