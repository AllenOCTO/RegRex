"""Tests for scripts/create_tiny_dataset.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from regrex.data.dataset import stamp_schema_version
from regrex.data.table_inventory import read_inventory, register_table

_SCRIPT = Path(__file__).parents[2] / "scripts" / "create_tiny_dataset.py"
_spec = importlib.util.spec_from_file_location("create_tiny_dataset", _SCRIPT)
create_tiny_dataset = importlib.util.module_from_spec(_spec)
sys.modules["create_tiny_dataset"] = create_tiny_dataset
_spec.loader.exec_module(create_tiny_dataset)

SPECIES = "human"
N, L, OUTPUT_BINS, C = 6, 16, 2, 3


def _build_legacy_input(input_path: Path, *, register: bool) -> Path:
    """A dataset directory with a Parquet coords sidecar, registered or not."""
    input_path.mkdir(parents=True, exist_ok=True)
    store = input_path / "dataset.zarr"
    rng = np.random.default_rng(0)
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    group.create_array("seq", data=rng.integers(0, 4, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array([f"w{i}" for i in range(N)], dtype="U8"))

    tables = input_path / "tables"
    tables.mkdir()
    coords_path = tables / f"{SPECIES}_coords.parquet"
    pd.DataFrame(
        {
            "chrom": ["chr1"] * N,
            "start": np.arange(N),
            "end": np.arange(N) + 1,
            "id": [f"w{i}" for i in range(N)],
            "split": ["train"] * N,
        }
    ).to_parquet(coords_path, index=False)
    if register:
        register_table(store_path=store, species=SPECIES, kind="coords", table_path=coords_path, produced_by="test")
    return input_path


def test_registered_parquet_input_stays_registered_in_the_tiny_copy(tmp_path):
    """Regression: sampling from a *registered* Parquet coords table used to write the sampled
    sidecar without registering it, silently downgrading the tiny copy to an unverified table
    (github.com/AllenOCTO/RegRex/pull/431 review)."""
    _build_legacy_input(tmp_path / "in", register=True)
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    inventory = read_inventory(zarr.open_group(str(output_path / "dataset.zarr"), mode="r"))
    entry = inventory.entry_for(SPECIES, "coords")
    assert entry is not None, "coords table of a registered-parquet input must stay registered in the tiny copy"
    assert entry.storage == "parquet"


def test_unregistered_legacy_input_stays_unregistered(tmp_path):
    """A genuinely unregistered (legacy) input's tiny copy is not given a registration it never had."""
    _build_legacy_input(tmp_path / "in", register=False)
    output_path = tmp_path / "out"

    create_tiny_dataset.create_tiny_multispecie_zarr(
        input_path=tmp_path / "in", output_path=output_path, species_list=[SPECIES], n_samples=2, seed=0
    )

    inventory = read_inventory(zarr.open_group(str(output_path / "dataset.zarr"), mode="r"))
    assert inventory.entry_for(SPECIES, "coords") is None
    assert (output_path / "tables" / f"{SPECIES}_coords.parquet").exists()
