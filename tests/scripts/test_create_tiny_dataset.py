"""Tests for scripts/create_tiny_dataset.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.dataset import stamp_schema_version
from regrex.data.table_access import write_coords_table
from regrex.data.table_inventory import read_inventory, register_table

_SCRIPT = Path(__file__).parents[2] / "scripts" / "create_tiny_dataset.py"
_spec = importlib.util.spec_from_file_location("create_tiny_dataset", _SCRIPT)
create_tiny_dataset = importlib.util.module_from_spec(_spec)
sys.modules["create_tiny_dataset"] = create_tiny_dataset
_spec.loader.exec_module(create_tiny_dataset)

SPECIES = "human"
N, L, OUTPUT_BINS, C = 6, 16, 2, 3


def _build_input(input_path: Path) -> zarr.Group:
    """A dataset directory with seq/target/id arrays but no coords table yet."""
    input_path.mkdir(parents=True, exist_ok=True)
    store = input_path / "dataset.zarr"
    rng = np.random.default_rng(0)
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    group.create_array("seq", data=rng.integers(0, 4, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array([f"w{i}" for i in range(N)], dtype="U8"))
    return group


def _coords_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chrom": ["chr1"] * N,
            "start": np.arange(N),
            "end": np.arange(N) + 1,
            "id": [f"w{i}" for i in range(N)],
            "split": ["train"] * N,
        }
    )


def test_native_input_stays_registered_in_the_tiny_copy(tmp_path):
    """The tiny copy's coords table is always a registered, native Zarr table."""
    group = _build_input(tmp_path / "in")
    store = tmp_path / "in" / "dataset.zarr"
    write_coords_table(store, group, _coords_frame(), produced_by="test")
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    inventory = read_inventory(zarr.open_group(str(output_path / "dataset.zarr"), mode="r"))
    entry = inventory.entry_for(SPECIES, "coords")
    assert entry is not None
    assert entry.storage == "zarr"


@pytest.mark.parametrize("register", [True, False])
def test_legacy_parquet_input_is_rejected_with_migration_guidance(tmp_path, register):
    """A Parquet-only input, registered or not, can no longer be sampled without migrating it first."""
    _build_input(tmp_path / "in")
    store = tmp_path / "in" / "dataset.zarr"
    tables = tmp_path / "in" / "tables"
    tables.mkdir()
    coords_path = tables / f"{SPECIES}_coords.parquet"
    _coords_frame().to_parquet(coords_path, index=False)
    if register:
        register_table(store_path=store, species=SPECIES, kind="coords", table_path=coords_path, produced_by="test")

    with pytest.raises(FileNotFoundError, match="migrate_dataset_tables"):
        create_tiny_dataset.create_tiny_multispecie_zarr(
            input_path=tmp_path / "in", output_path=tmp_path / "out", species_list=[SPECIES], n_samples=2, seed=0
        )
