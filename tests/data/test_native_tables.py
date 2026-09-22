"""Tests for native Zarr tables: encoding, integrity, native-only contract, remote use."""

import hashlib
import importlib.util
import json
import shutil
import sys
import uuid
from pathlib import Path

import fsspec
import networkx as nx
import numpy as np
import pandas as pd
import pyBigWig
import pytest
import torch
import zarr
from pandas.testing import assert_frame_equal
from pyfaidx import Fasta

from regrex.data.dataset import REGREX_DATASET_SCHEMA_VERSION, open_dataset, read_schema_version, stamp_schema_version
from regrex.data.native_tables import (
    NATIVE_TABLE_FORMAT_ATTR,
    check_id_alignment,
    describe_native_table,
    native_table_digest,
    open_native_table,
    read_native_table,
    write_native_table,
)
from regrex.data.orthology import build_orthology_index
from regrex.data.table_access import load_table, publish_native_table, resolve_table, update_table
from regrex.data.table_inventory import (
    NATIVE_INVENTORY_VERSION,
    TABLE_INVENTORY_VERSION,
    read_inventory,
    register_table,
)
from regrex.data.tfr_to_zarr import assign_dataset_splits_from_folds
from regrex.data.zarr_build import build_from_cfg
from regrex.data.zarr_dataset import MultiSpecieRandomDataset, SingleSpecieDataset
from regrex.evaluation.cache_identity import build_dataset_cache_identity

L, OUTPUT_BINS, C, N = 24, 4, 3, 8
SPECIES = "human"
SPLIT_CONFIG = {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": []}
SPECIFICITY_CONFIG = {**SPLIT_CONFIG, "specificity_filter": {"enabled": True, "apply_to": ["train", "val", "test"]}}


def _ids(species: str = SPECIES, n: int = N) -> list[str]:
    return [f"{species}_w{i}" for i in range(n)]


def _coords(species: str = SPECIES, n: int = N, chroms: tuple[str, str] = ("chr1", "chr2")) -> pd.DataFrame:
    half = n // 2
    return pd.DataFrame(
        {
            "chrom": [chroms[0]] * half + [chroms[1]] * (n - half),
            "start": np.arange(n, dtype="int64") * L,
            "end": (np.arange(n, dtype="int64") + 1) * L,
            "id": _ids(species, n),
            "left_pad": np.zeros(n, dtype="int32"),
            "right_pad": np.zeros(n, dtype="int32"),
            "tgt_n_left_invalid": np.zeros(n, dtype="int32"),
            "tgt_n_right_invalid": np.zeros(n, dtype="int32"),
            "fold": [f"fold{i % 4}" for i in range(n)],  # Borzoi-style labels
            "split": (["train", "val", "test", None] * n)[:n],
        }
    )


def _specificity(species: str = SPECIES, n: int = N) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": _ids(species, n),
            "specificity": np.linspace(0, 1, n, dtype="float32"),
            "method": "gini",
            "is_specific": np.arange(n) % 2 == 0,
        }
    )


def _make_species_group(root: zarr.Group, species: str, seed: int = 0, n: int = N) -> zarr.Group:
    rng = np.random.default_rng(seed)
    group = root.create_group(species)
    group.create_array("seq", data=rng.integers(0, 4, size=(n, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((n, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array(_ids(species, n), dtype="U32"))
    group.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]
    return group


def _build_native(dataset_dir: Path, species: tuple[str, ...] = (SPECIES,), specificity: bool = False) -> Path:
    """Dataset directory whose coords (and optionally specificity) are native tables only."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    for index, name in enumerate(species):
        group = _make_species_group(root, name, seed=index)
        publish_native_table(store, group, "coords", _coords(name), produced_by="test")  # type: ignore[arg-type]
        if specificity:
            publish_native_table(store, group, "specificity", _specificity(name), produced_by="test")  # type: ignore[arg-type]
    return store


def _build_legacy(dataset_dir: Path, *, register: bool = True, specificity: bool = False) -> Path:
    """Dataset directory whose tables are Parquet sidecars in ``tables/`` (registered or not).

    A dataset in this shape predates native tables and can no longer be read directly by
    ``SingleSpecieDataset``/``table_access``; it exists to test that migration and inspection
    still handle it, and that normal reads reject it with guidance.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    stamp_schema_version(root)
    _make_species_group(root, SPECIES)
    tables = dataset_dir / "tables"
    tables.mkdir()
    frames = {"coords": _coords()} | ({"specificity": _specificity()} if specificity else {})
    for kind, frame in frames.items():
        path = tables / f"{SPECIES}_{kind}.parquet"
        frame.to_parquet(path, index=False)
        if register:
            register_table(store_path=store, species=SPECIES, kind=kind, table_path=path, produced_by="test")  # type: ignore[arg-type]
    return store


def _dataset(location, split: str = "train", species: str = SPECIES, config: dict | None = None, **kwargs):
    return SingleSpecieDataset(
        zarr_root=location, split=split, species=species, split_config=config or SPLIT_CONFIG, **kwargs
    )


def _selection(dataset: SingleSpecieDataset) -> tuple[list[int], dict[str, torch.Tensor]]:
    """Selected rows plus everything a consumer receives for them (targets and masks)."""
    items = [dataset[i] for i in range(len(dataset))]
    return list(dataset.indices), {
        key: torch.stack([item[key] for item in items]) for key in ("target", "content_mask", "target_mask")
    }


def _assert_same_selection(before, after) -> None:
    assert before[0] == after[0]
    assert before[1].keys() == after[1].keys()
    for key in before[1]:
        torch.testing.assert_close(before[1][key], after[1][key])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_script(name: str):
    """Import a top-level ``scripts/`` module by path (they are not an importable package).

    Registered in ``sys.modules`` before exec: a module a dataclass decorator can't find via
    ``sys.modules[cls.__module__]`` fails with a cryptic ``AttributeError`` on ``__dict__``.
    """
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _species_group(store, species: str = SPECIES, mode: str = "a") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode)[species]  # type: ignore[return-value]


@pytest.fixture
def memory_root():
    root = f"memory://native-tables-{uuid.uuid4().hex}"
    yield root
    fs = fsspec.filesystem("memory")
    prefix = root.removeprefix("memory://")
    if fs.exists(prefix):
        fs.rm(prefix, recursive=True)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class TestNativeTableEncoding:
    @staticmethod
    def _wide_frame() -> pd.DataFrame:
        n = 7
        return pd.DataFrame(
            {
                "chrom": ["chr1"] * 4 + ["chr2"] * 3,
                "start": np.arange(n, dtype="int64"),
                "id": _ids(n=n),
                "left_pad": np.zeros(n, dtype="int32"),
                "specificity": np.array([0.5, np.nan, 1, 2, 3, 4, 5], dtype="float32"),
                "is_specific": np.array([True, False] * 3 + [True]),
                "split": ["train", None, "val", "test", "train", None, "val"],
                "fold": pd.array([1, None, 3, 4, 5, 6, 7], dtype="Int64"),
                "flag": pd.array([True, None, False, True, True, None, False], dtype="boolean"),
                "cell_type": pd.Categorical(["a", "b", None, "a", "b", "a", "b"], categories=["b", "a"], ordered=True),
            }
        )

    def test_round_trip_preserves_ids_coordinates_specificity_nulls_and_categories(self):
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-1", mode="w").create_group(SPECIES)
        digest = write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy(), chunk_rows=3)

        table = open_native_table(group, "coords")
        assert table is not None
        assert_frame_equal(read_native_table(table), frame)  # exact: order, dtypes, nulls, categories
        assert native_table_digest(table) == digest

    def test_reading_a_column_subset_reads_only_those_columns(self):
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-2", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy())
        table = open_native_table(group, "coords")
        assert table is not None

        subset = read_native_table(table, ["split", "id"])

        assert list(subset.columns) == ["id", "split"]  # stored order, not request order
        assert_frame_equal(subset, frame[["id", "split"]])
        with pytest.raises(ValueError, match="no columns"):
            read_native_table(table, ["missing"])

    def test_zero_row_table_round_trips(self):
        frame = self._wide_frame().iloc[:0].reset_index(drop=True)
        group = zarr.open_group("memory://rt-3", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=[])
        table = open_native_table(group, "coords")
        assert table is not None
        assert read_native_table(table).shape == (0, frame.shape[1])

    def test_large_columns_are_arrays_and_attrs_stay_small(self):
        n = 5_000
        frame = pd.DataFrame({"id": _ids(n=n), "score": np.arange(n, dtype="float32")})
        group = zarr.open_group("memory://rt-4", mode="w").create_group(SPECIES)
        write_native_table(group, "specificity", frame, expected_ids=frame["id"].to_numpy(), provenance={"m": 1})
        table = open_native_table(group, "specificity")
        assert table is not None

        assert set(table.array_keys()) == {"id", "score"}
        assert len(json.dumps(dict(table.attrs))) < 2_000

    def test_describe_reads_attrs_only(self):
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-5", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy(), provenance={"source": "x"})
        table = open_native_table(group, "coords")
        assert table is not None

        info = describe_native_table(table)

        assert info.n_rows == len(frame)
        assert info.columns == tuple(frame.columns)
        assert info.provenance == {"source": "x"}
        assert set(info.column_digests) == set(frame.columns)

    @pytest.mark.parametrize(
        ("column", "match"),
        [
            (pd.to_datetime(["2020-01-01", "2020-01-02"]), "datetime64"),
            ([object(), object()], "must all be str"),
            (np.array([1, 2], dtype="float16"), "float16"),
            ([[1], [2]], "must all be str"),
            (np.array([1 + 1j, 2j]), "complex"),
            (pd.array(["a", "b"], dtype="string"), "StringDtype"),
        ],
    )
    def test_unsupported_dtypes_raise_naming_the_column(self, column, match):
        frame = pd.DataFrame({"id": ["a", "b"], "odd_column": column})
        group = zarr.open_group("memory://rt-6", mode="w").create_group(SPECIES)
        with pytest.raises(TypeError, match=f"odd_column.*{match}"):
            write_native_table(group, "coords", frame, expected_ids=["a", "b"])
        assert open_native_table(group, "coords") is None  # nothing was written

    def test_string_dtype_is_rejected_not_silently_downgraded_to_object(self):
        """Regression: pandas' nullable StringDtype used to be accepted like plain object dtype,
        but always reads back as object -- a silent logical-dtype downgrade the module's other
        types explicitly avoid (nullable Int/UInt/boolean round-trip as themselves). Rejecting it
        matches the project's "explicit, not silent coercion" contract for unsupported dtypes
        (github.com/AllenOCTO/RegRex/pull/431 review)."""
        frame = pd.DataFrame({"id": ["a", "b"], "label": pd.array(["x", "y"], dtype="string")})
        group = zarr.open_group("memory://rt-string-dtype", mode="w").create_group(SPECIES)

        with pytest.raises(TypeError, match=r"label.*astype\(object\).*StringDtype"):
            write_native_table(group, "coords", frame, expected_ids=["a", "b"])

        assert open_native_table(group, "coords") is None
        # The documented workaround (cast to plain object) is accepted.
        write_native_table(group, "coords", frame.assign(label=frame["label"].astype(object)), expected_ids=["a", "b"])
        assert read_native_table(open_native_table(group, "coords"))["label"].tolist() == ["x", "y"]

    def test_non_default_index_is_rejected_instead_of_reordering(self):
        frame = pd.DataFrame({"id": ["b", "a"]}, index=[1, 0])
        group = zarr.open_group("memory://rt-7", mode="w").create_group(SPECIES)
        with pytest.raises(ValueError, match="RangeIndex"):
            write_native_table(group, "coords", frame, expected_ids=["b", "a"])

    @pytest.mark.parametrize(
        ("ids", "expected", "match"),
        [
            (["a", "a"], ["a", "a"], "duplicate"),
            (["a", None], ["a", "b"], "non-null str"),
            (["a", "b"], ["b", "a"], "id mismatch at row 0"),
            (["a", "b"], ["a", "b", "c"], "rows but the ids"),
        ],
    )
    def test_duplicate_missing_or_misaligned_ids_are_rejected(self, ids, expected, match):
        group = zarr.open_group("memory://rt-8", mode="w").create_group(SPECIES)
        with pytest.raises(ValueError, match=match):
            write_native_table(group, "coords", pd.DataFrame({"id": ids}), expected_ids=expected)
        assert open_native_table(group, "coords") is None

    def test_missing_id_column_is_rejected(self):
        group = zarr.open_group("memory://rt-9", mode="w").create_group(SPECIES)
        with pytest.raises(ValueError, match="'id' column"):
            write_native_table(group, "coords", pd.DataFrame({"chrom": ["chr1"]}), expected_ids=["a"])

    def test_check_id_alignment_accepts_zarr_arrays_and_reports_position(self):
        arr = zarr.open_group("memory://rt-10", mode="w").create_array("id", data=np.array(["a", "b", "c"], dtype="U4"))
        check_id_alignment(arr, ["a", "b", "c"], label="t")
        with pytest.raises(ValueError, match="row 2"):
            check_id_alignment(arr, ["a", "b", "x"], label="t")

    def test_interrupted_write_without_manifest_is_rejected(self):
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-11", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy())
        table = open_native_table(group, "coords")
        assert table is not None
        table.update_attributes({"encoding-type": "unfinished"})  # simulate a crash before the manifest was written

        with pytest.raises(ValueError, match="interrupted"):
            read_native_table(table)

    def test_unknown_format_version_is_rejected(self):
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-12", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy())
        table = open_native_table(group, "coords")
        assert table is not None
        table.update_attributes({NATIVE_TABLE_FORMAT_ATTR: 99})

        with pytest.raises(ValueError, match="upgrade RegRex"):
            read_native_table(table)

    def test_layout_is_readable_by_anndata(self):
        anndata_io = pytest.importorskip("anndata.io")
        frame = self._wide_frame()
        group = zarr.open_group("memory://rt-13", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=frame["id"].to_numpy())
        table = open_native_table(group, "coords")
        assert table is not None

        loaded = anndata_io.read_elem(table)

        assert loaded.index.name == "id"
        assert list(loaded.index) == list(frame["id"])
        assert loaded["cell_type"].cat.ordered
        assert list(loaded["split"].isna()) == list(frame["split"].isna())


class TestFailureSafeRewrite:
    """Regression: write_native_table used to `create_group(kind, overwrite=True)` before
    provenance encoding, write, and read-back verification, so any of those failing destroyed
    the previously valid table while its registration still pointed at the (now incomplete)
    group (github.com/AllenOCTO/RegRex/pull/431 review)."""

    class _Unserializable:
        pass

    def test_rewrite_with_unserializable_provenance_leaves_the_old_table_readable(self):
        frame = pd.DataFrame({"id": ["a", "b", "c"], "x": [1, 2, 3]})
        group = zarr.open_group("memory://fs-1", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=["a", "b", "c"])

        with pytest.raises(TypeError, match="not JSON serializable"):
            write_native_table(
                group,
                "coords",
                frame.assign(x=[9, 9, 9]),
                expected_ids=["a", "b", "c"],
                provenance={"bad": self._Unserializable()},
            )

        table = open_native_table(group, "coords")
        assert table is not None
        assert read_native_table(table)["x"].tolist() == [1, 2, 3]  # old values, not [9, 9, 9]
        assert "__staging_coords" not in group["tables"]  # no leftover staging group

    def test_rewrite_that_fails_readback_leaves_the_old_table_readable(self, monkeypatch):
        import regrex.data.native_tables as nt

        frame = pd.DataFrame({"id": ["a", "b", "c"], "x": [1, 2, 3]})
        group = zarr.open_group("memory://fs-2", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=["a", "b", "c"])

        # Simulate a write that silently produced wrong content: the read-back digest check fails.
        # (First call computes the expected digest from `columns`; second is the read-back.)
        real_digest = nt._table_digest
        calls = {"n": 0}

        def flaky(columns, n_rows, index_position):
            calls["n"] += 1
            result = real_digest(columns, n_rows, index_position)
            if calls["n"] == 2:
                return nt.NativeTableDigest(sha256="corrupt", n_rows=result.n_rows, columns=result.columns)
            return result

        monkeypatch.setattr(nt, "_table_digest", flaky)

        with pytest.raises(ValueError, match="read-back differs"):
            write_native_table(group, "coords", frame.assign(x=[9, 9, 9]), expected_ids=["a", "b", "c"])

        table = open_native_table(group, "coords")
        assert table is not None
        assert read_native_table(table)["x"].tolist() == [1, 2, 3]
        assert "__staging_coords" not in group["tables"]

    def test_first_ever_write_needs_no_staging_and_succeeds_directly(self):
        frame = pd.DataFrame({"id": ["a", "b"], "x": [1, 2]})
        group = zarr.open_group("memory://fs-3", mode="w").create_group(SPECIES)

        write_native_table(group, "coords", frame, expected_ids=["a", "b"])

        assert set(group["tables"].group_keys()) == {"coords"}  # no staging group ever created
        assert read_native_table(open_native_table(group, "coords"))["x"].tolist() == [1, 2]

    def test_successful_rewrite_still_replaces_the_table(self):
        frame = pd.DataFrame({"id": ["a", "b"], "x": [1, 2]})
        group = zarr.open_group("memory://fs-4", mode="w").create_group(SPECIES)
        write_native_table(group, "coords", frame, expected_ids=["a", "b"])

        write_native_table(group, "coords", frame.assign(x=[9, 9]), expected_ids=["a", "b"])

        assert set(group["tables"].group_keys()) == {"coords"}
        assert read_native_table(open_native_table(group, "coords"))["x"].tolist() == [9, 9]


class TestNativeDigest:
    def _digest(self, frame: pd.DataFrame, chunk_rows: int = 3, url: str = "memory://dg-a") -> str:
        group = zarr.open_group(url, mode="w").create_group(SPECIES)
        return write_native_table(
            group, "coords", frame, expected_ids=frame["id"].to_numpy(), chunk_rows=chunk_rows
        ).sha256

    def test_digest_ignores_chunking_and_location(self):
        frame = TestNativeTableEncoding._wide_frame()
        assert self._digest(frame, 2, "memory://dg-1") == self._digest(frame, 1000, "memory://dg-2")

    def test_digest_tracks_values_dtypes_row_order_and_column_order(self):
        frame = TestNativeTableEncoding._wide_frame()
        baseline = self._digest(frame)

        changed_value = frame.copy()
        changed_value.loc[2, "start"] = 99
        changed_dtype = frame.astype({"start": "int32"})
        changed_columns = frame[list(frame.columns[::-1])]
        renamed = frame.rename(columns={"start": "begin"})
        changed_null = frame.copy()
        changed_null.loc[0, "split"] = None

        for name, variant in {
            "value": changed_value,
            "dtype": changed_dtype,
            "column order": changed_columns,
            "column name": renamed,
            "null": changed_null,
        }.items():
            assert self._digest(variant, url=f"memory://dg-var-{name.replace(' ', '')}") != baseline, name

    def test_digest_is_stable_for_null_payloads_and_nan(self):
        frame = pd.DataFrame({"id": ["a", "b", "c"], "x": np.array([np.nan, 1.0, 2.0])})
        other = frame.copy()
        other.loc[0, "x"] = -np.nan
        assert self._digest(frame, url="memory://dg-n1") == self._digest(other, url="memory://dg-n2")


# ---------------------------------------------------------------------------
# Native-only contract: registration, precedence, unsupported-override rejection
# ---------------------------------------------------------------------------


class TestRegistrationAndPrecedence:
    def test_native_registration_is_versioned_self_contained_and_leaves_schema_alone(self, tmp_path):
        store = _build_native(tmp_path / "ds", specificity=True)
        root = zarr.open_group(str(store), mode="r")

        inventory = read_inventory(root)
        assert inventory.version == NATIVE_INVENTORY_VERSION
        assert {(e.kind, e.storage, e.external, e.path) for e in inventory.entries} == {
            ("coords", "zarr", False, f"{SPECIES}/tables/coords"),
            ("specificity", "zarr", False, f"{SPECIES}/tables/specificity"),
        }
        assert open_dataset(tmp_path / "ds").is_self_contained
        assert read_schema_version(root) == REGREX_DATASET_SCHEMA_VERSION  # never restamped
        assert not (tmp_path / "ds" / "tables").exists()  # no loose sidecars

    def test_parquet_only_inventory_stays_at_the_base_version(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")
        assert read_inventory(zarr.open_group(str(store), mode="r")).version == TABLE_INVENTORY_VERSION

    def test_native_dataset_loads_without_sidecars_and_uses_native_masks(self, tmp_path):
        _build_native(tmp_path / "ds")
        frame = _coords()
        frame["left_pad"] = [3, 0, 0, 0, 0, 0, 0, 0]
        update_table(tmp_path / "ds" / "data.zarr", SPECIES, "coords", lambda _: frame, produced_by="test")

        dataset = _dataset(tmp_path / "ds")

        assert dataset.table_identity["coords"]["storage"] == "zarr"
        assert not dataset[0]["content_mask"].all()  # padding came from the native table
        assert dataset[1]["content_mask"].all()

    def test_stale_registered_native_table_fails(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        table = open_native_table(_species_group(store), "coords")
        assert table is not None
        table["left_pad"][0] = 5  # edited without re-registering

        with pytest.raises(ValueError, match="content changed since registration.*left_pad"):
            _dataset(tmp_path / "ds")
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["stale"]

    @pytest.mark.parametrize("verify_tables", [True, False])
    def test_missing_registered_native_table_fails_regardless_of_verify_tables(self, tmp_path, verify_tables):
        store = _build_native(tmp_path / "ds")
        shutil.rmtree(store / SPECIES / "tables" / "coords")

        with pytest.raises(FileNotFoundError, match="registered"):
            _dataset(tmp_path / "ds", verify_tables=verify_tables)
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["missing"]

    def test_unregistered_native_group_raises_not_falls_back(self, tmp_path):
        """Registration is the commit point: an unregistered native group (an interrupted write,
        or a dataset that predates native tables entirely) is not a usable coords table."""
        store = _build_legacy(tmp_path / "ds", register=False)
        write_native_table(_species_group(store), "coords", _coords().assign(left_pad=7), expected_ids=_ids())

        with pytest.raises(FileNotFoundError, match="no coords table is registered.*interrupted write"):
            _dataset(tmp_path / "ds")

    def test_registered_parquet_table_is_rejected_with_migration_guidance(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")

        with pytest.raises(FileNotFoundError, match="registered as a Parquet sidecar.*migrate_dataset_tables"):
            _dataset(tmp_path / "ds")

        # Presence-only checks reject it exactly the same way.
        for entry, kind in zip(read_inventory(zarr.open_group(str(store), mode="r")).entries, ["coords"], strict=False):
            assert entry.kind == kind and entry.storage == "parquet"

    def test_unregistered_parquet_sidecar_is_rejected_with_migration_guidance(self, tmp_path):
        _build_legacy(tmp_path / "ds", register=False)

        with pytest.raises(FileNotFoundError, match="no coords table is registered.*unmigrated Parquet"):
            _dataset(tmp_path / "ds")

    @pytest.mark.parametrize(
        ("config", "match"),
        [
            ({**SPLIT_CONFIG, "tables_dir": "/anywhere"}, "tables_dir.*no longer supported"),
            (
                {"method": "orthology", "splits_dir": "/anywhere"},
                "splits_dir.*no longer supported",
            ),
        ],
    )
    def test_removed_coords_overrides_raise_explicitly(self, tmp_path, config, match):
        """The Parquet-override runtime path was removed entirely; a config that still sets one
        must fail loudly, not silently fall back to the dataset's own table without telling the
        caller their override was ignored."""
        _build_native(tmp_path / "ds")
        with pytest.raises(ValueError, match=match):
            _dataset(tmp_path / "ds", config=config)

    @pytest.mark.parametrize("legacy_key", ["table_path", "tables_dir"])
    def test_removed_specificity_overrides_raise_explicitly(self, tmp_path, legacy_key):
        _build_native(tmp_path / "ds", specificity=True)
        config = {**SPLIT_CONFIG, "specificity_filter": {"enabled": True, legacy_key: "/anywhere"}}
        with pytest.raises(ValueError, match=f"no longer accepts a {legacy_key!r}"):
            _dataset(tmp_path / "ds", config=config)

    def test_ids_that_no_longer_align_with_the_arrays_fail(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        ids = _species_group(store)["id"]
        ids[0], ids[1] = ids[1], ids[0]

        with pytest.raises(ValueError, match="id mismatch at row 0"):
            _dataset(tmp_path / "ds")

    def test_row_count_mismatch_with_the_arrays_fails(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        _species_group(store)["seq"].resize((N + 1, L))

        with pytest.raises(ValueError, match=r"coords table has 8 rows but the zarr sequence array has 9"):
            _dataset(tmp_path / "ds")

    def test_corrupt_column_cannot_silently_change_the_selection(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        shutil.rmtree(store / SPECIES / "tables" / "coords" / "chrom")

        with pytest.raises(ValueError, match="content changed since registration|corrupt|incomplete"):
            _dataset(tmp_path / "ds")

    def test_native_specificity_filter_selects_the_same_rows_as_its_flags(self, tmp_path):
        _build_native(tmp_path / "ds", specificity=True)

        dataset = _dataset(tmp_path / "ds", config=SPECIFICITY_CONFIG)

        assert list(dataset.indices) == [0, 2]  # chr1 rows that are is_specific (even rows)
        assert dataset.table_identity["specificity"]["storage"] == "zarr"

    def test_specificity_table_with_null_flags_is_rejected(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        frame = _specificity().assign(is_specific=pd.array([True, None] * 4, dtype="boolean"))
        publish_native_table(store, _species_group(store), "specificity", frame, produced_by="test")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="null 'is_specific'"):
            _dataset(tmp_path / "ds", config=SPECIFICITY_CONFIG)

    def test_missing_specificity_table_raises_only_when_the_filter_is_enabled(self, tmp_path):
        _build_native(tmp_path / "ds")  # coords only, no specificity

        _dataset(tmp_path / "ds")  # filter disabled: fine
        with pytest.raises(FileNotFoundError, match="no specificity table is registered"):
            _dataset(tmp_path / "ds", config=SPECIFICITY_CONFIG)

    def test_publish_requires_an_id_array(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        group = _species_group(store)
        del group["id"]
        with pytest.raises(ValueError, match="no 'id' array"):
            publish_native_table(store, group, "coords", _coords(), produced_by="test")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


class TestBuilders:
    def test_build_from_cfg_output_needs_no_parquet_sidecars(self, tmp_path):
        fasta = tmp_path / "g.fa"
        fasta.write_text(">chr1\n" + "ACGT" * 50_000 + "\n>chr2\n" + "ACGT" * 50_000 + "\n")
        Fasta(str(fasta)).close()
        bed = tmp_path / "w.bed"
        bed.write_text("chr1\t0\t1000\nchr1\t5000\t6000\nchr2\t0\t1000\n")
        bigwig = tmp_path / "s.bw"
        bw = pyBigWig.open(str(bigwig), "w")
        bw.addHeader([("chr1", 200_000), ("chr2", 200_000)])
        bw.addEntries(["chr1", "chr1", "chr2"], [0, 5000, 0], ends=[1000, 6000, 1000], values=[1.0, 2.0, 3.0])
        bw.close()
        out = tmp_path / "ds" / "data.zarr"
        out.parent.mkdir()

        build_from_cfg(
            {
                "out_zarr": str(out),
                "sequence_length": 1000,
                "bin_size": 100,
                "batch_size": 4,
                "species": {SPECIES: {"fasta": str(fasta), "bed": str(bed), "bigwigs": {"Astro": str(bigwig)}}},
            }
        )

        assert not (out.parent / "tables").exists()
        handle = open_dataset(out.parent)
        assert handle.species[0].coords_source == "native"
        assert handle.is_self_contained
        dataset = SingleSpecieDataset(
            zarr_root=out.parent,
            split="train",
            species=SPECIES,
            split_config={"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": ["chr2"], "test_chroms": []},
        )
        assert len(dataset) == 2
        coords = load_table(out, SPECIES, "coords")
        assert list(coords["id"]) == list(zarr.open_group(str(out), mode="r")[SPECIES]["id"][:])


class TestWriteCoordsTable:
    """``write_coords_table``: the helper both builders (zarr_build, tfr_to_zarr) share.

    Regression: the previous version's ``tables_dir=None`` branch left ``coords_path`` unset --
    a ``NameError`` at the tail of ``convert_species``'s summary construction on every
    native (default) conversion (github.com/AllenOCTO/RegRex/pull/431 review). Native-only, it
    always writes natively and always returns a location.
    """

    def test_returns_a_resolved_location_and_registers(self, tmp_path):
        from regrex.data.table_access import write_coords_table

        store = tmp_path / "ds" / "data.zarr"
        root = zarr.open_group(str(store), mode="w")
        group = _make_species_group(root, SPECIES)

        location = write_coords_table(store, group, _coords(), produced_by="test")

        assert location and isinstance(location, str)
        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        assert entry is not None and entry.storage == "zarr" and entry.path in location

    def test_works_on_a_remote_store(self, memory_root):
        from regrex.data.table_access import write_coords_table

        store = f"{memory_root}/data.zarr"
        root = zarr.open_group(store, mode="w")
        group = _make_species_group(root, SPECIES)

        location = write_coords_table(store, group, _coords(), produced_by="test")

        assert load_table(store, SPECIES, "coords").shape[0] == N
        assert location.startswith(memory_root)


# ---------------------------------------------------------------------------
# Cache identity
# ---------------------------------------------------------------------------


class TestCacheIdentity:
    def test_logical_change_alters_identity_and_relocation_does_not(self, tmp_path):
        _build_native(tmp_path / "ds")
        baseline = build_dataset_cache_identity(_dataset(tmp_path / "ds"))

        shutil.copytree(tmp_path / "ds", tmp_path / "elsewhere" / "moved")
        relocated = build_dataset_cache_identity(_dataset(tmp_path / "elsewhere" / "moved"))
        assert relocated == baseline

        update_table(
            tmp_path / "ds" / "data.zarr",
            SPECIES,
            "coords",
            lambda frame: frame.assign(right_pad=[0, 0, 0, 2, 0, 0, 0, 0]),
            produced_by="test",
        )
        changed = build_dataset_cache_identity(_dataset(tmp_path / "ds"))
        assert changed != baseline

    def test_migration_rekeys_caches_but_never_reuses_a_parquet_digest(self, tmp_path):
        """A migrated dataset's cache identity is a logical (native) digest, never the Parquet
        byte digest its registration carried before migration -- the two are unrelated and must
        never collide, so evaluation caches never mistake one for the other."""
        from regrex.data.table_inventory import table_digest

        migrate_tables_to_native = _load_script("migrate_dataset_tables").migrate_tables_to_native
        store = _build_legacy(tmp_path / "ds")
        sidecar = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
        legacy_sha256, legacy_n_rows = table_digest(sidecar)

        migrate_tables_to_native(store, kinds=["coords"])
        native = _dataset(tmp_path / "ds").table_identity["coords"]

        assert native["storage"] == "zarr"
        assert native["n_rows"] == legacy_n_rows  # same rows, migration didn't drop/add any
        assert native["sha256"] != legacy_sha256  # but a different (logical, not byte) digest

    def test_unverified_native_table_is_digested_from_content(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        table = open_native_table(_species_group(store), "coords")
        assert table is not None
        table["right_pad"][3] = 4  # stale relative to registration

        identity = _dataset(tmp_path / "ds", verify_tables=False).table_identity["coords"]
        registered = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")

        assert registered is not None
        assert identity["verified"] is False and identity["storage"] == "zarr"
        assert identity["sha256"] != registered.sha256  # reflects what was actually read


# ---------------------------------------------------------------------------
# Multi-species isolation
# ---------------------------------------------------------------------------


class TestMultiSpecies:
    def test_species_tables_do_not_leak(self, tmp_path):
        store = tmp_path / "ds" / "data.zarr"
        store.parent.mkdir()
        root = zarr.open_group(str(store), mode="w")
        stamp_schema_version(root)
        for seed, (name, chroms) in enumerate({"human": ("chr1", "chr1"), "mouse": ("chr2", "chr2")}.items()):
            group = _make_species_group(root, name, seed=seed)
            publish_native_table(
                store,
                group,
                "coords",
                _coords(name, chroms=chroms),
                produced_by="test",  # type: ignore[arg-type]
            )
        publish_native_table(
            store,
            _species_group(store, "human"),
            "specificity",
            _specificity("human"),
            produced_by="test",  # type: ignore[arg-type]
        )

        handle = open_dataset(tmp_path / "ds")
        by_name = {s.name: s for s in handle.species}
        assert (by_name["human"].specificity_source, by_name["mouse"].specificity_source) == ("native", "absent")

        human = _dataset(tmp_path / "ds", species="human", config=SPLIT_CONFIG)
        mouse = _dataset(tmp_path / "ds", species="mouse", config={**SPLIT_CONFIG, "train_chroms": ["chr2"]})
        assert len(human) == N and len(mouse) == N  # each species selects only through its own coords
        assert set(human.indices) == set(range(N))
        before = human.table_identity
        update_table(store, "mouse", "coords", lambda f: f.assign(left_pad=1), produced_by="test")
        assert _dataset(tmp_path / "ds", species="human", config=SPLIT_CONFIG).table_identity == before

        multi = MultiSpecieRandomDataset(
            zarr_root=tmp_path / "ds",
            split="train",
            species_list=["human", "mouse"],
            split_config={**SPLIT_CONFIG, "train_chroms": ["chr1", "chr2"]},
        )
        assert set(multi.datasets) == {"human", "mouse"}

    def test_specificity_of_one_species_cannot_filter_another(self, tmp_path):
        store = tmp_path / "ds" / "data.zarr"
        store.parent.mkdir()
        root = zarr.open_group(str(store), mode="w")
        stamp_schema_version(root)
        for seed, name in enumerate(("human", "mouse")):
            group = _make_species_group(root, name, seed=seed)
            publish_native_table(store, group, "coords", _coords(name), produced_by="test")  # type: ignore[arg-type]
        publish_native_table(
            store,
            _species_group(store, "human"),
            "specificity",
            _specificity("human"),
            produced_by="test",  # type: ignore[arg-type]
        )

        with pytest.raises(FileNotFoundError, match="no specificity table is registered"):
            _dataset(tmp_path / "ds", species="mouse", config=SPECIFICITY_CONFIG)
        assert list(_dataset(tmp_path / "ds", species="human", config=SPECIFICITY_CONFIG).indices) == [0, 2]


# ---------------------------------------------------------------------------
# Remote (fsspec memory store; no credentials, no real data)
# ---------------------------------------------------------------------------


class TestRemote:
    def _memory_native_store(self, root_url: str) -> str:
        store = f"{root_url}/data.zarr"
        root = zarr.open_group(store, mode="w")
        stamp_schema_version(root)
        group = _make_species_group(root, SPECIES)
        publish_native_table(store, group, "coords", _coords(), produced_by="test")  # type: ignore[arg-type]
        publish_native_table(store, group, "specificity", _specificity(), produced_by="test")  # type: ignore[arg-type]
        return store

    def test_native_dataset_opens_verifies_and_selects_on_a_remote_store(self, memory_root):
        store = self._memory_native_store(memory_root)

        handle = open_dataset(store)
        assert handle.is_self_contained
        assert [s.state for s in handle.verify_tables()] == ["ok", "ok"]
        dataset = _dataset(store, config=SPECIFICITY_CONFIG)

        assert list(dataset.indices) == [0, 2]
        assert dataset.table_identity["coords"]["storage"] == "zarr"

    def test_remote_native_table_tampering_is_detected(self, memory_root):
        store = self._memory_native_store(memory_root)
        table = open_native_table(_species_group(store), "coords")
        assert table is not None
        table["left_pad"][0] = 3

        with pytest.raises(ValueError, match="content changed since registration"):
            _dataset(store)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------


class TestInspection:
    def test_open_and_describe_read_no_array_data(self, tmp_path, monkeypatch):
        _build_native(tmp_path / "ds", specificity=True)
        reads: list[str] = []
        original = zarr.Array.__getitem__

        def spy(self, selection):
            reads.append(self.path)
            return original(self, selection)

        monkeypatch.setattr(zarr.Array, "__getitem__", spy)

        handle = open_dataset(tmp_path / "ds")
        text = handle.describe()
        info = handle.native_table_info(SPECIES, "coords")

        assert reads == []  # no sequence, target, id or table column was read
        assert "native" in text and info is not None and info.n_rows == N
        assert "chrom" in info.columns

    def test_describe_reports_unmigrated_datasets_without_reading_them(self, tmp_path):
        """Inspection stays broad (diagnostic) even though normal reads are native-only, so a
        user with an old dataset can see *why* loading it fails."""
        _build_legacy(tmp_path / "ds", register=False)
        handle = open_dataset(tmp_path / "ds")

        assert handle.species[0].coords_source == "unregistered-parquet"
        assert handle.is_self_contained is False  # unknown provenance, not evidence of self-containment
        assert "coords=yes[unregistered-parquet]" in handle.describe()
        assert handle.native_table_info(SPECIES, "coords") is None


# ---------------------------------------------------------------------------
# Writers that edit an existing table
# ---------------------------------------------------------------------------


class TestEditingWriters:
    def test_assign_dataset_splits_from_folds_rewrites_native_table_and_reregisters(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        arrays_before = _species_group(store, mode="r")["seq"][:]

        counts = assign_dataset_splits_from_folds(store, SPECIES, val_folds=[1], test_folds=[2])

        updated = load_table(store, SPECIES, "coords")
        assert list(updated["split"]) == ["train", "val", "test", "train"] * 2
        assert counts == {"train": 4, "val": 2, "test": 2}
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["ok"]  # re-registered
        np.testing.assert_array_equal(_species_group(store, mode="r")["seq"][:], arrays_before)
        assert list(updated.columns) == list(_coords().columns)  # column order preserved

    def test_assign_dataset_splits_from_folds_rejects_a_legacy_only_dataset(self, tmp_path):
        """Editing coords via update_table requires a native table to edit; a dataset whose
        coords are still a Parquet sidecar must be migrated first, not silently patched there."""
        store = _build_legacy(tmp_path / "ds")
        with pytest.raises(FileNotFoundError, match="registered as a Parquet sidecar"):
            assign_dataset_splits_from_folds(store, SPECIES, val_folds=[1], test_folds=[2])

    def test_orthology_split_script_updates_native_coords_including_unassigned_rows(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        script = _load_script("assign_orthology_splits")
        splits = {
            "train": {SPECIES: [0, 1, 2, 3]},
            "val": {SPECIES: [4, 5]},
            "test": {SPECIES: [6]},
        }  # row 7 is not in the orthology graph

        stats = script.assign_splits_to_coords_tables(
            [SPECIES], splits, store_path=store, provenance={"orthology_split": {"seed": 1}}
        )

        coords = load_table(store, SPECIES, "coords")
        assert list(coords["split"][:7]) == ["train"] * 4 + ["val"] * 2 + ["test"]
        assert coords["split"][7] is None and not coords["in_orthology_graph"][7]
        assert stats[SPECIES] == {"train": 4, "val": 2, "test": 1}
        info = describe_native_table(open_native_table(_species_group(store, mode="r"), "coords"))  # type: ignore[arg-type]
        assert info.provenance == {"orthology_split": {"seed": 1}}
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["ok"]
        orthology_config = {"method": "orthology"}
        train = _dataset(tmp_path / "ds", split="train", config=orthology_config)
        assert list(train.indices) == [0, 1, 2, 3]  # the dataset's own table is used, no override needed

    def test_orthology_split_script_rejects_a_legacy_only_dataset(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")
        script = _load_script("assign_orthology_splits")
        splits = {"train": {SPECIES: [0]}, "val": {SPECIES: []}, "test": {SPECIES: []}}

        with pytest.raises(FileNotFoundError, match="registered as a Parquet sidecar"):
            script.assign_splits_to_coords_tables([SPECIES], splits, store_path=store)

    def test_orthology_index_reads_native_coords(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        graph = nx.Graph()
        graph.add_nodes_from((SPECIES, window_id) for window_id in _ids())

        index = build_orthology_index(
            zarr_root=store, orthology_graph=graph, species_list=[SPECIES], add_within_species_edges=False
        )

        assert len(index["node_to_zarr"]) == N

    def test_zarr_root_arg_is_not_mangled_for_remote_urls(self, monkeypatch):
        """Regression: --zarr-root was parsed with argparse type=Path, which mangles fsspec URLs
        ("gs://b/x" -> "gs:/b/x") before the remote-aware table layer is ever reached
        (github.com/AllenOCTO/RegRex/pull/431 review)."""
        script = _load_script("assign_orthology_splits")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "assign_orthology_splits.py",
                "--zarr-root",
                "gs://bucket/dataset.zarr",
                "--orthology-graph",
                "/tmp/graph.pkl",
                "--species",
                "human",
            ],
        )

        args = script.parse_args()

        assert args.zarr_root == "gs://bucket/dataset.zarr"

    def test_resolve_table_is_native_only(self, tmp_path):
        native = _build_native(tmp_path / "native")
        legacy = _build_legacy(tmp_path / "legacy", register=False)

        assert resolve_table(native, SPECIES, "coords").location.endswith(f"{SPECIES}/tables/coords")
        with pytest.raises(FileNotFoundError, match="no coords table is registered"):
            resolve_table(legacy, SPECIES, "coords")
        with pytest.raises(FileNotFoundError, match="no specificity table is registered"):
            resolve_table(native, SPECIES, "specificity")
