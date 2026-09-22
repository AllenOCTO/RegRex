"""Tests for scripts/migrate_dataset_tables.py.

This is the only place Parquet sidecars are read: the runtime package (regrex.data) requires a
dataset's coords/specificity tables to already be registered native tables. These tests build
legacy (Parquet-sidecar) datasets directly and drive the migration through it.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.dataset import open_dataset, stamp_schema_version
from regrex.data.native_tables import describe_native_table, open_native_table
from regrex.data.table_access import load_table
from regrex.data.table_inventory import TABLE_INVENTORY_ATTR, read_inventory, register_table
from regrex.data.zarr_dataset import SingleSpecieDataset

L, OUTPUT_BINS, C, N = 24, 4, 3, 8
SPECIES = "human"
SPLIT_CONFIG = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": []}
SPECIFICITY_CONFIG = {**SPLIT_CONFIG, "specificity_filter": {"enabled": True, "apply_to": ["train", "val", "test"]}}


def _ids(n: int = N) -> list[str]:
    return [f"{SPECIES}_w{i}" for i in range(n)]


def _coords(n: int = N) -> pd.DataFrame:
    half = n // 2
    return pd.DataFrame(
        {
            "chrom": ["chr1"] * half + ["chr2"] * (n - half),
            "start": np.arange(n, dtype="int64") * L,
            "end": (np.arange(n, dtype="int64") + 1) * L,
            "id": _ids(n),
            "left_pad": np.zeros(n, dtype="int32"),
            "right_pad": np.zeros(n, dtype="int32"),
            "tgt_n_left_invalid": np.zeros(n, dtype="int32"),
            "tgt_n_right_invalid": np.zeros(n, dtype="int32"),
            "split": (["train", "val", "test", None] * n)[:n],
        }
    )


def _specificity(n: int = N) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": _ids(n),
            "specificity": np.linspace(0, 1, n, dtype="float32"),
            "method": "gini",
            "is_specific": np.arange(n) % 2 == 0,
        }
    )


def _build_legacy(dataset_dir: Path, *, register: bool = True, specificity: bool = False) -> Path:
    """Dataset directory whose coords/specificity are Parquet sidecars (registered or not)."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    rng = np.random.default_rng(0)
    group.create_array("seq", data=rng.integers(0, 4, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array(_ids(), dtype="U32"))
    group.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]

    tables = dataset_dir / "tables"
    tables.mkdir()
    frames = {"coords": _coords()} | ({"specificity": _specificity()} if specificity else {})
    for kind, frame in frames.items():
        path = tables / f"{SPECIES}_{kind}.parquet"
        frame.to_parquet(path, index=False)
        if register:
            register_table(store_path=store, species=SPECIES, kind=kind, table_path=path, produced_by="test")
    return store


def _species_group(store, mode: str = "a") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode)[SPECIES]  # type: ignore[return-value]


def _dataset(location, split: str = "train", config: dict | None = None, **kwargs) -> SingleSpecieDataset:
    return SingleSpecieDataset(
        zarr_root=location, split=split, species=SPECIES, split_config=config or SPLIT_CONFIG, **kwargs
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_script(name: str):
    """Import a top-level ``scripts/`` module by path (they are not an importable package).

    Registered in ``sys.modules`` before exec: a module-level ``@dataclass`` looks itself up via
    ``sys.modules[cls.__module__]`` and fails with a cryptic ``AttributeError`` otherwise.
    """
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def migrate():
    return _load_script("migrate_dataset_tables")


@pytest.fixture
def memory_root():
    root = f"memory://migrate-tables-{np.random.default_rng().integers(1 << 32)}"
    yield root
    fs = fsspec.filesystem("memory")
    prefix = root.removeprefix("memory://")
    if fs.exists(prefix):
        fs.rm(prefix, recursive=True)


@pytest.mark.parametrize("registered", [True, False])
def test_migration_preserves_selection_and_leaves_originals_untouched(tmp_path, registered, migrate):
    """_coords()/_specificity() are deterministic (N=8): rows 0-3 are chr1, 4-7 are chr2, and
    is_specific alternates True/False starting True -- so the expected selections below are
    hand-verifiable ground truth, not a reimplementation of the dataset's own split logic."""
    store = _build_legacy(tmp_path / "ds", register=registered, specificity=True)
    sidecars = sorted((tmp_path / "ds" / "tables").glob("*.parquet"))
    hashes = {p.name: _sha256(p) for p in sidecars}
    arrays_before = {name: _species_group(store, mode="r")[name][:] for name in ("seq", "target", "id")}

    results = migrate.migrate_tables_to_native(tmp_path / "ds")

    assert {(r.kind, r.status) for r in results} == {("coords", "migrated"), ("specificity", "migrated")}
    assert {p.name: _sha256(p) for p in sidecars} == hashes  # originals byte-identical
    assert sorted(p.name for p in (tmp_path / "ds" / "tables").iterdir()) == sorted(hashes)  # nothing added/removed
    for name, before_array in arrays_before.items():  # arrays untouched
        np.testing.assert_array_equal(_species_group(store, mode="r")[name][:], before_array)

    assert sorted(_dataset(tmp_path / "ds", split="train", config=SPLIT_CONFIG).indices) == [0, 1, 2, 3]
    assert sorted(_dataset(tmp_path / "ds", split="val", config=SPLIT_CONFIG).indices) == [4, 5, 6, 7]
    assert sorted(_dataset(tmp_path / "ds", split="train", config=SPECIFICITY_CONFIG).indices) == [0, 2]
    handle = open_dataset(tmp_path / "ds")
    assert handle.species[0].coords_source == "native"
    assert handle.species[0].specificity_source == "native"


def test_registration_records_lineage_and_specificity_provenance(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds", specificity=True)
    sidecar = tmp_path / "ds" / "tables" / f"{SPECIES}_specificity.parquet"
    legacy_entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "specificity")
    assert legacy_entry is not None
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(_specificity(), preserve_index=False)
    table = table.replace_schema_metadata(
        {b"regrex_specificity": json.dumps({"method": "gini", "rule": "std"}).encode()}
    )
    pq.write_table(table, sidecar)
    register_table(store_path=store, species=SPECIES, kind="specificity", table_path=sidecar, produced_by="test")

    migrate.migrate_tables_to_native(tmp_path / "ds", kinds=["specificity"])

    entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "specificity")
    assert entry is not None and entry.is_native
    assert entry.migrated_from_path == f"tables/{SPECIES}_specificity.parquet"
    assert entry.migrated_from_sha256 == _sha256(sidecar)
    info = describe_native_table(open_native_table(_species_group(store, mode="r"), "specificity"))  # type: ignore[arg-type]
    assert info.provenance["source_parquet_metadata"]["regrex_specificity"] == {"method": "gini", "rule": "std"}


def test_dry_run_validates_and_writes_nothing_then_migration_is_idempotent(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds", specificity=True)
    inventory_before = zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR]

    dry = migrate.migrate_tables_to_native(tmp_path / "ds", dry_run=True)

    assert {r.status for r in dry} == {"would-migrate"}
    assert zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR] == inventory_before
    assert "tables" not in _species_group(store, mode="r")

    first = migrate.migrate_tables_to_native(tmp_path / "ds")
    inventory_after = zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR]
    second = migrate.migrate_tables_to_native(tmp_path / "ds")

    assert {r.status for r in first} == {"migrated"}
    assert {r.status for r in second} == {"already-native"}
    assert zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR] == inventory_after


def test_already_native_is_verified_not_just_trusted(tmp_path, migrate):
    """Regression: migration reported "already-native" solely because the inventory said
    storage="zarr", without checking the group is actually present/valid. A missing or tampered
    native table was reported as a successful no-op instead of failing with repair guidance
    (github.com/AllenOCTO/RegRex/pull/431 review)."""
    store = _build_legacy(tmp_path / "ds")
    migrate.migrate_tables_to_native(tmp_path / "ds", kinds=["coords"])

    table = open_native_table(_species_group(store), "coords")
    assert table is not None
    table["left_pad"][0] = 99  # tamper without re-registering -> stale digest

    with pytest.raises(ValueError, match="content changed since registration"):
        migrate.migrate_tables_to_native(tmp_path / "ds")

    import shutil

    shutil.rmtree(store / SPECIES / "tables" / "coords")
    with pytest.raises(FileNotFoundError, match="registered"):
        migrate.migrate_tables_to_native(tmp_path / "ds")


def test_kinds_without_a_source_are_reported_not_invented(tmp_path, migrate):
    _build_legacy(tmp_path / "ds")  # coords only
    results = migrate.migrate_tables_to_native(tmp_path / "ds")
    assert {(r.kind, r.status) for r in results} == {("coords", "migrated"), ("specificity", "no-source")}


def test_stale_registered_sidecar_is_not_migrated(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds")
    _coords().assign(left_pad=9).to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)

    with pytest.raises(ValueError, match="content changed since registration"):
        migrate.migrate_tables_to_native(tmp_path / "ds")
    assert "tables" not in _species_group(store, mode="r")


def test_unsupported_column_fails_without_publishing_anything(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds", register=False)
    path = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
    _coords().assign(when=pd.to_datetime(["2020-01-01"] * N)).to_parquet(path, index=False)

    with pytest.raises(TypeError, match="when.*datetime64"):
        migrate.migrate_tables_to_native(tmp_path / "ds")

    assert "tables" not in _species_group(store, mode="r")
    assert read_inventory(zarr.open_group(str(store), mode="r")).is_empty


def test_misaligned_sidecar_is_not_migrated(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds", register=False)
    path = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
    _coords().iloc[::-1].reset_index(drop=True).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="id mismatch"):
        migrate.migrate_tables_to_native(tmp_path / "ds")
    assert "tables" not in _species_group(store, mode="r")


def test_unknown_species_is_rejected(tmp_path, migrate):
    _build_legacy(tmp_path / "ds")
    with pytest.raises(ValueError, match="not found in the store"):
        migrate.migrate_tables_to_native(tmp_path / "ds", species=["mouse"])


def test_cli_wrapper_runs_dry_run_and_migration(tmp_path, migrate):
    store = _build_legacy(tmp_path / "ds")

    migrate.main(["--dataset", str(tmp_path / "ds"), "--dry-run"])
    assert "tables" not in _species_group(store, mode="r")
    migrate.main(["--dataset", str(tmp_path / "ds"), "--kinds", "coords"])
    assert open_dataset(tmp_path / "ds").species[0].coords_source == "native"


def test_remote_migration_reads_remote_sidecars_and_keeps_them(memory_root, migrate):
    store = f"{memory_root}/data.zarr"
    root = zarr.open_group(store, mode="w")
    stamp_schema_version(root)
    group = root.create_group(SPECIES)
    rng = np.random.default_rng(0)
    group.create_array("seq", data=rng.integers(0, 4, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array(_ids(), dtype="U32"))
    sidecar = f"{memory_root}/tables/{SPECIES}_coords.parquet"
    _coords().to_parquet(sidecar, index=False)
    register_table(store_path=store, species=SPECIES, kind="coords", table_path=sidecar, produced_by="test")
    before = pd.read_parquet(sidecar)

    results = migrate.migrate_tables_to_native(store)

    assert [(r.kind, r.status) for r in results] == [("coords", "migrated"), ("specificity", "no-source")]
    assert fsspec.filesystem("memory").exists(sidecar.removeprefix("memory://"))
    after = load_table(store, SPECIES, "coords")
    pd.testing.assert_frame_equal(after, before)
