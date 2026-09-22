"""Tests for the self-describing dataset format in regrex.data.dataset."""

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from regrex.data.dataset import (
    REGREX_DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_KEY,
    UNSPECIFIED_SCHEMA_VERSION,
    open_dataset,
    resolve_store_path,
    stamp_schema_version,
)
from regrex.data.table_access import publish_native_table, write_coords_table
from regrex.data.zarr_dataset import SingleSpecieDataset
from regrex.utils.sequence_encoding import NUM_BASES

L, OUTPUT_BINS, C = 40, 4, 3
N_SAMPLES = {"human": 12, "mouse": 8}
SPLIT_CONFIG = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": []}


@pytest.fixture
def tiny_dataset(tmp_path):
    """Build a tiny canonical dataset with registered native annotation tables."""
    rng = np.random.default_rng(0)
    store = tmp_path / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    ids_by_species = {}
    for sp, n in N_SAMPLES.items():
        g = root.create_group(sp)
        g.create_array("seq", data=rng.integers(0, NUM_BASES, size=(n, L), dtype=np.uint8))
        g.create_array("target", data=np.abs(rng.standard_normal((n, OUTPUT_BINS, C))).astype(np.float32))
        g.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]
        chroms = ["chr1"] * (n // 2) + ["chr2"] * (n - n // 2)
        ids = [f"{chroms[i]}_{i}" for i in range(n)]
        ids_by_species[sp] = ids
        g.create_array("id", data=np.array(ids, dtype="U16"))
        coords = pd.DataFrame(
            {
                "chrom": chroms,
                "start": np.arange(n) * L,
                "end": (np.arange(n) + 1) * L,
                "id": ids,
                "left_pad": np.zeros(n, dtype=int),
                "right_pad": np.zeros(n, dtype=int),
            }
        )
        write_coords_table(store, g, coords, produced_by="test")

    root = zarr.open_group(str(store), mode="a")
    root["human"].create_array(
        "target__cpm", data=np.abs(rng.standard_normal((N_SAMPLES["human"], OUTPUT_BINS, C))).astype(np.float32)
    )
    root.require_group("target_processing")
    publish_native_table(
        store,
        root["human"],
        "specificity",
        pd.DataFrame({"id": ids_by_species["human"], "is_specific": np.zeros(N_SAMPLES["human"], bool)}),
        produced_by="test",
    )
    return {"dataset_dir": tmp_path, "store": store}


def test_schema_version_written_and_read_back(tiny_dataset):
    ds = open_dataset(tiny_dataset["dataset_dir"])
    assert ds.schema_version == REGREX_DATASET_SCHEMA_VERSION == 1


def test_stamp_schema_version_idempotent_on_fresh_and_current(tmp_path):
    """Stamping an unstamped store, then re-stamping at the current version, both succeed."""
    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="w")
    stamp_schema_version(root)
    assert root.attrs[SCHEMA_VERSION_KEY] == REGREX_DATASET_SCHEMA_VERSION
    stamp_schema_version(root)  # re-run over an already-current store is a no-op
    assert root.attrs[SCHEMA_VERSION_KEY] == REGREX_DATASET_SCHEMA_VERSION


def test_stamp_schema_version_refuses_to_overwrite_different_version(tmp_path):
    """An append-mode rebuild must not silently relabel a store built at another version."""
    root = zarr.open_group(str(tmp_path / "d.zarr"), mode="w")
    other = REGREX_DATASET_SCHEMA_VERSION + 1
    root.attrs[SCHEMA_VERSION_KEY] = other
    with pytest.raises(ValueError, match="refusing to overwrite"):
        stamp_schema_version(root)
    assert root.attrs[SCHEMA_VERSION_KEY] == other  # left untouched


def test_legacy_store_missing_schema_version_falls_back(tmp_path):
    """A store built before the schema attr existed reads back as unspecified (0), not an error."""
    store = tmp_path / "legacy.zarr"
    root = zarr.open_group(str(store), mode="w")  # deliberately NOT stamped
    g = root.create_group("human")
    g.create_array("seq", data=np.zeros((3, L), dtype=np.uint8))
    g.create_array("target", data=np.zeros((3, OUTPUT_BINS, C), dtype=np.float32))
    g.create_array("id", data=np.array(["a", "b", "c"], dtype="U1"))
    write_coords_table(
        store,
        g,
        pd.DataFrame({"id": ["a", "b", "c"], "chrom": ["chr1"] * 3}),
        produced_by="test",
    )

    ds = open_dataset(store)
    assert ds.schema_version == UNSPECIFIED_SCHEMA_VERSION == 0
    assert ds.species_names == ["human"]


def test_open_dataset_discovers_species_tables_and_describe(tiny_dataset):
    ds = open_dataset(tiny_dataset["dataset_dir"])

    # 'target_processing' has no seq/target and is not a species.
    assert ds.species_names == ["human", "mouse"]

    human = next(s for s in ds.species if s.name == "human")
    assert human.n_samples == N_SAMPLES["human"]
    assert human.output_bins == OUTPUT_BINS
    assert human.n_celltypes == C
    assert human.target_arrays == ("target", "target__cpm")
    assert human.has_coords is True
    assert human.has_specificity is True

    mouse = next(s for s in ds.species if s.name == "mouse")
    assert mouse.target_arrays == ("target",)
    assert mouse.has_specificity is False

    text = ds.describe()
    for token in ("schema_version=1", "human", "mouse", "target__cpm", "coords=yes", "specificity=no"):
        assert token in text
    assert repr(ds) == text


def test_open_dataset_accepts_store_path_directly(tiny_dataset):
    """Passing the store path resolves identically to passing the dataset dir."""
    from_dir = open_dataset(tiny_dataset["dataset_dir"])
    from_store = open_dataset(tiny_dataset["store"])
    assert from_store.species_names == from_dir.species_names
    assert from_store.store_path == from_dir.store_path


def test_open_dataset_no_species_raises(tmp_path):
    store = tmp_path / "empty.zarr"
    zarr.open_group(str(store), mode="w").require_group("target_processing")
    with pytest.raises(ValueError, match="No species groups"):
        open_dataset(store)


def test_resolve_store_path_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No Zarr store"):
        resolve_store_path(tmp_path)
    zarr.open_group(str(tmp_path / "a.zarr"), mode="w")
    zarr.open_group(str(tmp_path / "b.zarr"), mode="w")
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_store_path(tmp_path)


def test_from_dataset_dir_matches_direct(tmp_path):
    """A sample loaded via from_dataset_dir equals the direct SingleSpecieDataset path."""
    rng = np.random.default_rng(0)
    store = tmp_path / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    n = N_SAMPLES["human"]
    grp = root.create_group("human")
    grp.create_array("seq", data=rng.integers(0, NUM_BASES, size=(n, L), dtype=np.uint8))
    grp.create_array("target", data=np.abs(rng.standard_normal((n, OUTPUT_BINS, C))).astype(np.float32))
    grp.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]
    chroms = ["chr1"] * (n // 2) + ["chr2"] * (n - n // 2)
    ids = [f"{chroms[i]}_{i}" for i in range(n)]
    grp.create_array("id", data=np.array(ids))
    coords = pd.DataFrame(
        {
            "chrom": chroms,
            "start": np.arange(n) * L,
            "end": (np.arange(n) + 1) * L,
            "id": ids,
            "left_pad": np.zeros(n, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
        }
    )
    write_coords_table(str(store), grp, coords, produced_by="test")

    via_dir = SingleSpecieDataset.from_dataset_dir(tmp_path, species="human", split="train", split_config=SPLIT_CONFIG)
    direct = SingleSpecieDataset(zarr_root=store, split="train", species="human", split_config=SPLIT_CONFIG)
    assert len(via_dir) == len(direct) == N_SAMPLES["human"] // 2

    a, b = via_dir[0], direct[0]
    torch.testing.assert_close(a["seq"], b["seq"])
    torch.testing.assert_close(a["target"], b["target"])
    torch.testing.assert_close(a["content_mask"], b["content_mask"])
