"""Tests for the dataset table inventory and inventory-aware dataset loading."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.dataset import open_dataset, resolve_store_path, resolve_table_path
from regrex.data.native_tables import native_table_digest, open_native_table
from regrex.data.table_inventory import (
    EMPTY_INVENTORY,
    TABLE_INVENTORY_ATTR,
    TableEntry,
    read_inventory,
    refresh_registration,
    register_table,
    table_digest,
)
from regrex.data.zarr_dataset import SingleSpecieDataset
from regrex.evaluation.cache_identity import build_dataset_cache_identity
from regrex.utils.remote_paths import rrelative, rsame
from regrex.utils.sequence_encoding import NUM_BASES

L, OUTPUT_BINS, C, N = 24, 4, 3, 8
SPLIT_CONFIG = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": []}
SPECIES = "human"


def _coords_frame(n: int = N, left_pad: int = 0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chrom": ["chr1"] * n,
            "start": np.arange(n) * L,
            "end": (np.arange(n) + 1) * L,
            "id": [f"chr1_{i}" for i in range(n)],
            "left_pad": np.full(n, left_pad, dtype=int),
            "right_pad": np.zeros(n, dtype=int),
            "tgt_n_left_invalid": np.zeros(n, dtype=int),
            "tgt_n_right_invalid": np.zeros(n, dtype=int),
        }
    )


def _build_dataset_dir(root_dir, *, register: bool = True, tables_dir=None, seed: int = 0):
    """Create ``root_dir/{data.zarr,tables/}`` and optionally register the coords table."""
    rng = np.random.default_rng(seed)
    root_dir.mkdir(parents=True, exist_ok=True)
    store = root_dir / "data.zarr"
    tables = tables_dir if tables_dir is not None else root_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(str(store), mode="w")
    grp = root.create_group(SPECIES)
    grp.create_array("seq", data=rng.integers(0, NUM_BASES, size=(N, L), dtype=np.uint8))
    grp.create_array("target", data=np.abs(rng.standard_normal((N, OUTPUT_BINS, C))).astype(np.float32))
    grp.create_array("id", data=np.array([f"chr1_{i}" for i in range(N)], dtype="U16"))
    grp.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]

    coords_path = tables / f"{SPECIES}_coords.parquet"
    _coords_frame(left_pad=seed).to_parquet(coords_path, index=False)
    if register:
        register_table(store_path=store, species=SPECIES, kind="coords", table_path=coords_path, produced_by="test")
    return store, coords_path


@pytest.fixture
def dataset_dir(tmp_path):
    """A canonical, registered dataset directory."""
    _build_dataset_dir(tmp_path / "ds")
    return tmp_path / "ds"


class TestRegistration:
    def test_register_records_relative_path_rows_and_digest(self, dataset_dir):
        store = dataset_dir / "data.zarr"
        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        sha256, n_rows = table_digest(dataset_dir / "tables" / f"{SPECIES}_coords.parquet")

        assert entry is not None
        assert entry.path == f"tables/{SPECIES}_coords.parquet"
        assert entry.external is False
        assert (entry.sha256, entry.n_rows) == (sha256, N)
        assert entry.produced_by == "test"

    def test_unknown_kind_is_rejected_before_writing(self, dataset_dir):
        """``TableKind`` is a static hint only; an untyped caller must not poison the store."""
        store = dataset_dir / "data.zarr"
        coords_path = dataset_dir / "tables" / f"{SPECIES}_coords.parquet"
        before = read_inventory(zarr.open_group(str(store), mode="r"))

        with pytest.raises(ValueError, match="unknown kind"):
            register_table(
                store_path=store,
                species=SPECIES,
                kind="cords",  # type: ignore[arg-type]
                table_path=coords_path,
                produced_by="test",
            )

        assert read_inventory(zarr.open_group(str(store), mode="r")) == before

    def test_legacy_store_reports_empty_inventory(self, tmp_path):
        _build_dataset_dir(tmp_path / "ds", register=False)
        assert read_inventory(zarr.open_group(str(tmp_path / "ds" / "data.zarr"), mode="r")) == EMPTY_INVENTORY

    def test_future_inventory_version_is_rejected(self, dataset_dir):
        root = zarr.open_group(str(dataset_dir / "data.zarr"), mode="a")
        root.attrs[TABLE_INVENTORY_ATTR] = {"version": 99, "tables": []}
        with pytest.raises(ValueError, match="newer than the supported"):
            read_inventory(zarr.open_group(str(dataset_dir / "data.zarr"), mode="r"))

    def test_external_table_is_marked_not_self_contained(self, tmp_path):
        external = tmp_path / "elsewhere"
        _build_dataset_dir(tmp_path / "ds", tables_dir=external)
        dataset = open_dataset(tmp_path / "ds")

        entry = dataset.registered_tables[0]
        assert entry.external is True
        assert entry.path == str(external / f"{SPECIES}_coords.parquet")
        assert dataset.is_self_contained is False

    def test_refresh_registration_only_updates_registered_tables(self, tmp_path):
        store, coords_path = _build_dataset_dir(tmp_path / "ds", register=False)
        assert refresh_registration(store, SPECIES, "coords", coords_path, produced_by="test") is None

        register_table(store_path=store, species=SPECIES, kind="coords", table_path=coords_path, produced_by="test")
        coords = _coords_frame()
        coords["split"] = "train"
        coords.to_parquet(coords_path, index=False)
        refreshed = refresh_registration(store, SPECIES, "coords", coords_path, produced_by="test")

        assert refreshed is not None
        assert refreshed.sha256 == table_digest(coords_path)[0]


def _load_script(name: str):
    """Import a top-level ``scripts/`` module by path (they are not an importable package)."""
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSpecificityGeneration:
    def test_script_defaults_to_native_table_and_registers_after_write(self, dataset_dir):
        _load_script("compute_specificity").run({"zarr_root": str(dataset_dir), "species": [SPECIES]})

        root = zarr.open_group(str(dataset_dir / "data.zarr"), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "specificity")
        table = open_native_table(root[SPECIES], "specificity")  # type: ignore[arg-type]
        assert not (dataset_dir / "tables" / f"{SPECIES}_specificity.parquet").exists()
        assert entry is not None and table is not None
        assert entry.storage == "zarr"
        assert (entry.sha256, entry.n_rows) == (native_table_digest(table).sha256, N)
        assert open_dataset(dataset_dir).is_self_contained is True

    def test_script_with_tables_dir_writes_and_registers_parquet_sidecar(self, dataset_dir):
        _load_script("compute_specificity").run(
            {"zarr_root": str(dataset_dir), "species": [SPECIES], "tables_dir": str(dataset_dir / "tables")}
        )

        written = dataset_dir / "tables" / f"{SPECIES}_specificity.parquet"
        entry = read_inventory(zarr.open_group(str(dataset_dir / "data.zarr"), mode="r")).entry_for(
            SPECIES, "specificity"
        )
        assert written.exists()
        assert entry is not None
        assert (entry.sha256, entry.n_rows) == table_digest(written)
        assert open_dataset(dataset_dir).is_self_contained is True


class TestDatasetHandle:
    def test_self_contained_and_describe(self, dataset_dir):
        dataset = open_dataset(dataset_dir)
        assert dataset.is_self_contained is True
        assert [status.state for status in dataset.verify_tables()] == ["ok"]
        assert "registered tables: 1 (self_contained=yes)" in dataset.describe()

    def test_legacy_dataset_is_not_claimed_self_contained(self, tmp_path):
        _build_dataset_dir(tmp_path / "ds", register=False)
        dataset = open_dataset(tmp_path / "ds")
        assert dataset.is_self_contained is False
        assert dataset.verify_tables() == ()

    def test_verify_tables_reports_missing_and_stale(self, dataset_dir):
        coords_path = dataset_dir / "tables" / f"{SPECIES}_coords.parquet"
        _coords_frame(left_pad=3).to_parquet(coords_path, index=False)
        assert [s.state for s in open_dataset(dataset_dir).verify_tables()] == ["stale"]

        coords_path.unlink()
        assert [s.state for s in open_dataset(dataset_dir).verify_tables()] == ["missing"]


class TestReaderBehaviour:
    def test_loads_from_dataset_dir_and_store_path(self, dataset_dir):
        from_dir = SingleSpecieDataset(dataset_dir, split="train", species=SPECIES, split_config=SPLIT_CONFIG)
        from_store = SingleSpecieDataset(
            dataset_dir / "data.zarr", split="train", species=SPECIES, split_config=SPLIT_CONFIG
        )
        assert len(from_dir) == len(from_store) == N
        assert from_dir.table_identity["coords"] == from_store.table_identity["coords"]

    def test_two_dataset_dirs_do_not_share_tables(self, tmp_path):
        _build_dataset_dir(tmp_path / "a", seed=0)
        _build_dataset_dir(tmp_path / "b", seed=2)

        first = SingleSpecieDataset(tmp_path / "a", split="train", species=SPECIES, split_config=SPLIT_CONFIG)
        second = SingleSpecieDataset(tmp_path / "b", split="train", species=SPECIES, split_config=SPLIT_CONFIG)

        assert first.table_identity["coords"] != second.table_identity["coords"]
        # left_pad differs per dataset, so the masks must differ too.
        assert first[0]["content_mask"].sum() != second[0]["content_mask"].sum()

    def test_registered_missing_coords_raises_instead_of_all_valid_masks(self, dataset_dir):
        (dataset_dir / "tables" / f"{SPECIES}_coords.parquet").unlink()
        with pytest.raises(FileNotFoundError, match="registered table not found"):
            SingleSpecieDataset(dataset_dir, split="train", species=SPECIES, split_config=SPLIT_CONFIG)

    def test_registered_stale_coords_raises(self, dataset_dir):
        _coords_frame(left_pad=5).to_parquet(dataset_dir / "tables" / f"{SPECIES}_coords.parquet", index=False)
        with pytest.raises(ValueError, match="content changed since registration"):
            SingleSpecieDataset(dataset_dir, split="train", species=SPECIES, split_config=SPLIT_CONFIG)

    def test_verification_can_be_disabled(self, dataset_dir):
        _coords_frame(left_pad=5).to_parquet(dataset_dir / "tables" / f"{SPECIES}_coords.parquet", index=False)
        dataset = SingleSpecieDataset(
            dataset_dir, split="train", species=SPECIES, split_config=SPLIT_CONFIG, verify_tables=False
        )
        assert len(dataset) == N

    def test_legacy_unregistered_tables_still_load_and_are_identified_by_content(self, tmp_path):
        _build_dataset_dir(tmp_path / "ds", register=False)
        dataset = SingleSpecieDataset(tmp_path / "ds", split="train", species=SPECIES, split_config=SPLIT_CONFIG)

        assert len(dataset) == N
        identity = dataset.table_identity["coords"]
        assert identity["registered"] is False
        assert identity["verified"] is False
        assert identity["sha256"] == table_digest(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet")[0]

    def test_external_tables_dir_override_is_used_without_verification(self, tmp_path, caplog):
        _build_dataset_dir(tmp_path / "ds")
        external = tmp_path / "external_tables"
        external.mkdir()
        _coords_frame(left_pad=2).to_parquet(external / f"{SPECIES}_coords.parquet", index=False)

        dataset = SingleSpecieDataset(
            tmp_path / "ds",
            split="train",
            species=SPECIES,
            split_config={**SPLIT_CONFIG, "tables_dir": str(external)},
        )
        assert len(dataset) == N
        identity = dataset.table_identity["coords"]
        # The override is what was actually read, so it - not the registered table - must
        # drive the cache identity.
        assert identity["sha256"] == table_digest(external / f"{SPECIES}_coords.parquet")[0]
        assert (identity["registered"], identity["verified"], identity["external"]) == (False, False, True)
        assert "skipping inventory verification" in caplog.text

    def test_tables_dir_overrides_with_different_content_get_different_identities(self, tmp_path):
        _build_dataset_dir(tmp_path / "ds")
        identities = []
        for left_pad in (1, 6):
            override = tmp_path / f"tables_{left_pad}"
            override.mkdir()
            _coords_frame(left_pad=left_pad).to_parquet(override / f"{SPECIES}_coords.parquet", index=False)
            dataset = SingleSpecieDataset(
                tmp_path / "ds",
                split="train",
                species=SPECIES,
                split_config={**SPLIT_CONFIG, "tables_dir": str(override)},
            )
            identities.append(build_dataset_cache_identity(dataset)["tables"]["coords"])

        assert identities[0] != identities[1]

    def test_specificity_table_path_override_enters_the_identity(self, tmp_path):
        _build_dataset_dir(tmp_path / "ds")
        identities, lengths = [], []
        for offset in (0, 1):
            override = tmp_path / f"spec_{offset}.parquet"
            mask = np.arange(N) % 2 == offset
            pd.DataFrame({"id": [f"chr1_{i}" for i in range(N)], "is_specific": mask}).to_parquet(override, index=False)
            dataset = SingleSpecieDataset(
                tmp_path / "ds",
                split="train",
                species=SPECIES,
                split_config={
                    **SPLIT_CONFIG,
                    "specificity_filter": {"enabled": True, "table_path": str(override)},
                },
            )
            identities.append(dataset.table_identity["specificity"])
            lengths.append(len(dataset))

        assert lengths == [int(N / 2), int(N / 2)]
        assert identities[0]["sha256"] != identities[1]["sha256"]
        assert identities[0]["registered"] is False

    def test_specificity_table_is_verified_and_identified(self, dataset_dir):
        store = dataset_dir / "data.zarr"
        specificity_path = dataset_dir / "tables" / f"{SPECIES}_specificity.parquet"
        is_specific = np.arange(N) % 2 == 0
        pd.DataFrame({"id": [f"chr1_{i}" for i in range(N)], "is_specific": is_specific}).to_parquet(
            specificity_path, index=False
        )
        register_table(
            store_path=store, species=SPECIES, kind="specificity", table_path=specificity_path, produced_by="test"
        )
        split_config = {**SPLIT_CONFIG, "specificity_filter": {"enabled": True}}

        dataset = SingleSpecieDataset(dataset_dir, split="train", species=SPECIES, split_config=split_config)
        assert len(dataset) == int(is_specific.sum())
        assert dataset.table_identity["specificity"]["n_rows"] == N

        pd.DataFrame({"id": [f"chr1_{i}" for i in range(N)], "is_specific": ~is_specific}).to_parquet(
            specificity_path, index=False
        )
        with pytest.raises(ValueError, match="content changed since registration"):
            SingleSpecieDataset(dataset_dir, split="train", species=SPECIES, split_config=split_config)


class TestExternalRegisteredTables:
    """A registered external table is the dataset's table, absent an explicit override."""

    def test_registered_external_coords_are_read_without_override(self, tmp_path):
        external = tmp_path / "elsewhere"
        _build_dataset_dir(tmp_path / "ds", tables_dir=external, seed=3)

        dataset = SingleSpecieDataset(tmp_path / "ds", split="train", species=SPECIES, split_config=SPLIT_CONFIG)

        assert len(dataset) == N
        assert dataset.table_identity["coords"]["external"] is True
        # left_pad=3 comes from the external table; a canonical-path fallback would be all-valid.
        assert int(dataset[0]["content_mask"].sum()) == L - 3

    def test_registered_external_coords_missing_raises(self, tmp_path):
        external = tmp_path / "elsewhere"
        _build_dataset_dir(tmp_path / "ds", tables_dir=external)
        # A decoy at the canonical location must not be silently substituted.
        (tmp_path / "ds" / "tables").mkdir(exist_ok=True)
        _coords_frame(left_pad=1).to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)
        (external / f"{SPECIES}_coords.parquet").unlink()

        with pytest.raises(FileNotFoundError, match="registered table not found"):
            SingleSpecieDataset(tmp_path / "ds", split="train", species=SPECIES, split_config=SPLIT_CONFIG)


class TestExternalRegistrationPaths:
    """External local tables must be registered absolutely, remote URLs verbatim."""

    def test_external_local_table_is_registered_absolute(self, tmp_path, monkeypatch):
        store, _ = _build_dataset_dir(tmp_path / "ds")
        external_dir = tmp_path / "elsewhere"
        external_dir.mkdir()
        coords = external_dir / f"{SPECIES}_extra_coords.parquet"
        _coords_frame(left_pad=2).to_parquet(coords, index=False)

        monkeypatch.chdir(tmp_path)
        entry = register_table(
            store_path=store,
            species=SPECIES,
            kind="specificity",
            table_path=Path("elsewhere") / coords.name,
            produced_by="test",
        )

        assert entry.external is True
        assert Path(entry.path).is_absolute()
        # Resolution must not depend on the working directory it was registered from.
        monkeypatch.chdir(tmp_path / "ds")
        assert Path(entry.resolve(tmp_path / "ds")) == coords.resolve()

    def test_remote_external_table_keeps_its_url(self):
        entry = TableEntry(
            species=SPECIES,
            kind="coords",
            path="gs://bucket/shared/human_coords.parquet",
            external=True,
            n_rows=N,
            sha256="0" * 64,
            produced_by="test",
            regrex_version="0.0.0",
        )
        assert entry.resolve("/local/ds") == "gs://bucket/shared/human_coords.parquet"


class TestDatasetHandleExternalTables:
    def test_open_dataset_sees_registered_external_tables(self, tmp_path):
        external = tmp_path / "elsewhere"
        _build_dataset_dir(tmp_path / "ds", tables_dir=external)

        dataset = open_dataset(tmp_path / "ds")

        assert dataset.species[0].has_coords is True
        assert dataset.is_self_contained is False

    def test_open_dataset_ignores_canonical_decoy_for_external_entry(self, tmp_path):
        external = tmp_path / "elsewhere"
        _build_dataset_dir(tmp_path / "ds", tables_dir=external)
        (tmp_path / "ds" / "tables").mkdir(exist_ok=True)
        _coords_frame(left_pad=1).to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)
        (external / f"{SPECIES}_coords.parquet").unlink()

        dataset = open_dataset(tmp_path / "ds")

        # The reader would raise here, so describe() must not advertise the decoy as coords.
        assert dataset.species[0].has_coords is False


class TestCacheIdentity:
    def test_registered_tables_enter_the_dataset_cache_identity(self, tmp_path):
        _build_dataset_dir(tmp_path / "a", seed=0)
        _build_dataset_dir(tmp_path / "b", seed=2)
        first = SingleSpecieDataset(tmp_path / "a", split="train", species=SPECIES, split_config=SPLIT_CONFIG)
        second = SingleSpecieDataset(tmp_path / "b", split="train", species=SPECIES, split_config=SPLIT_CONFIG)

        identity = build_dataset_cache_identity(first)
        assert identity["tables"]["coords"]["sha256"] == first.table_identity["coords"]["sha256"]
        assert build_dataset_cache_identity(second)["tables"] != identity["tables"]

    def test_unverified_identity_reflects_current_content_not_registered_digest(self, dataset_dir):
        """With verification disabled, a rewritten table must not reuse the registered digest."""
        coords_path = dataset_dir / "tables" / f"{SPECIES}_coords.parquet"
        registered = read_inventory(zarr.open_group(str(dataset_dir / "data.zarr"), mode="r")).entry_for(
            SPECIES, "coords"
        )
        _coords_frame(left_pad=5).to_parquet(coords_path, index=False)

        dataset = SingleSpecieDataset(
            dataset_dir, split="train", species=SPECIES, split_config=SPLIT_CONFIG, verify_tables=False
        )
        identity = build_dataset_cache_identity(dataset)["tables"]["coords"]

        assert registered is not None
        assert identity["sha256"] == table_digest(coords_path)[0] != registered.sha256
        assert identity["verified"] is False

    def test_legacy_table_content_change_changes_the_cache_identity(self, tmp_path):
        """Legacy sidecars are unregistered but still shape masks, so they must be identified."""
        _build_dataset_dir(tmp_path / "ds", register=False)
        before = build_dataset_cache_identity(
            SingleSpecieDataset(tmp_path / "ds", split="train", species=SPECIES, split_config=SPLIT_CONFIG)
        )
        _coords_frame(left_pad=4).to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)
        after = build_dataset_cache_identity(
            SingleSpecieDataset(tmp_path / "ds", split="train", species=SPECIES, split_config=SPLIT_CONFIG)
        )

        assert before["tables"] != after["tables"]


class TestRemotePathHandling:
    def test_specificity_script_keeps_remote_urls_intact(self):
        """Regression: pathlib mangles ``gs://`` URLs; the script must resolve them as strings."""
        module = _load_script("compute_specificity")
        store, species_list, out_paths = module.resolve_output_paths(
            {"zarr_root": "gs://bucket/dataset/data.zarr", "species": SPECIES}
        )

        assert store == "gs://bucket/dataset/data.zarr"
        assert species_list == [SPECIES]
        assert out_paths[SPECIES] is None  # native table inside the store, no sidecar path

        _, _, sidecar_paths = module.resolve_output_paths(
            {
                "zarr_root": "gs://bucket/dataset/data.zarr",
                "species": SPECIES,
                "tables_dir": "gs://bucket/dataset/tables",
            }
        )
        assert sidecar_paths[SPECIES] == f"gs://bucket/dataset/tables/{SPECIES}_specificity.parquet"

    def test_specificity_script_honours_remote_tables_dir_override(self):
        module = _load_script("compute_specificity")
        _, _, out_paths = module.resolve_output_paths(
            {
                "zarr_root": "gs://bucket/dataset/data.zarr",
                "species": [SPECIES],
                "tables_dir": "gs://other/tables",
            }
        )
        assert out_paths[SPECIES] == f"gs://other/tables/{SPECIES}_specificity.parquet"

    def test_store_and_table_resolution_need_no_io_for_remote_urls(self):
        store = resolve_store_path("gs://bucket/dataset/data.zarr")
        assert store == "gs://bucket/dataset/data.zarr"
        assert resolve_table_path(store, SPECIES, "coords") == f"gs://bucket/dataset/tables/{SPECIES}_coords.parquet"

    def test_relative_and_same_path_helpers_handle_urls(self):
        assert rrelative("gs://bucket/ds", "gs://bucket/ds/tables/x.parquet") == "tables/x.parquet"
        assert rrelative("gs://bucket/ds", "gs://other/ds/tables/x.parquet") is None
        assert rrelative("/local/ds", "gs://bucket/ds/x.parquet") is None
        assert rsame("gs://bucket/ds/x.parquet", "gs://bucket/ds/x.parquet")
        assert not rsame("gs://bucket/ds/x.parquet", "gs://bucket/ds/y.parquet")

    def test_specificity_mask_loading_accepts_string_paths(self, tmp_path):
        from regrex.data.specificity import load_specificity_mask

        table_path = tmp_path / "sp.parquet"
        pd.DataFrame({"id": [f"chr1_{i}" for i in range(N)], "is_specific": np.ones(N, bool)}).to_parquet(
            table_path, index=False
        )
        ids = np.array([f"chr1_{i}" for i in range(N)])
        assert load_specificity_mask(str(table_path), ids, species=SPECIES).all()

        with pytest.raises(FileNotFoundError, match="specificity sidecar not found"):
            load_specificity_mask(str(tmp_path / "missing.parquet"), ids, species=SPECIES)
