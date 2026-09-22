"""Tests for the native-table inventory runtime contract."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.dataset import open_dataset, stamp_schema_version
from regrex.data.table_access import publish_native_table, resolve_table, update_table
from regrex.data.table_inventory import NATIVE_INVENTORY_VERSION, check_entry, read_inventory

SPECIES = "human"


def _store(dataset_dir: Path, *, publish: bool = True) -> Path:
    dataset_dir.mkdir()
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    group.create_array("seq", data=np.zeros((3, 8), dtype=np.uint8))
    group.create_array("target", data=np.zeros((3, 2, 1), dtype=np.float32))
    group.create_array("id", data=np.array(["a", "b", "c"], dtype="U1"))
    if publish:
        publish_native_table(
            store,
            group,
            "coords",
            pd.DataFrame({"id": ["a", "b", "c"], "chrom": ["chr1"] * 3}),
            produced_by="test",
        )
    return store


def test_native_registration_is_self_contained_and_resolvable(tmp_path):
    store = _store(tmp_path / "ds")
    inventory = read_inventory(zarr.open_group(str(store), mode="r"))
    entry = inventory.entry_for(SPECIES, "coords")

    assert inventory.version == NATIVE_INVENTORY_VERSION
    assert inventory.is_self_contained
    assert entry is not None and entry.is_native
    assert resolve_table(store, SPECIES, "coords").read()["id"].tolist() == ["a", "b", "c"]


def test_rewrite_changes_only_the_inventory_pointer_after_success(tmp_path):
    store = _store(tmp_path / "ds")
    old = resolve_table(store, SPECIES, "coords")
    update_table(store, SPECIES, "coords", lambda frame: frame.assign(chrom="chr2"), produced_by="test")
    new = resolve_table(store, SPECIES, "coords")

    assert new.entry.path != old.entry.path
    assert new.read()["chrom"].tolist() == ["chr2"] * 3
    assert old.read()["chrom"].tolist() == ["chr1"] * 3


def test_check_entry_reports_native_content_drift(tmp_path):
    store = _store(tmp_path / "ds")
    ref = resolve_table(store, SPECIES, "coords")
    root = zarr.open_group(str(store), mode="a")
    root[ref.entry.path]["chrom"][0] = "chr9"

    status = check_entry(ref.entry, str(tmp_path / "ds"), store)
    assert status.state == "stale"


def test_open_dataset_rejects_missing_native_coords_registration(tmp_path):
    _store(tmp_path / "ds", publish=False)

    with pytest.raises(FileNotFoundError, match="no registered native coords table.*migrate_dataset_tables"):
        open_dataset(tmp_path / "ds")
