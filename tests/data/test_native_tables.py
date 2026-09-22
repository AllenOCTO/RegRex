"""Tests for native Zarr tables: encoding, integrity, reader precedence, migration, remote use."""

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
    TABLE_INVENTORY_ATTR,
    TABLE_INVENTORY_VERSION,
    read_inventory,
    register_table,
)
from regrex.data.table_migration import migrate_tables_to_native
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
    """Dataset directory whose tables are parquet sidecars in ``tables/`` (registered or not)."""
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
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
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
# Registration, precedence and failure modes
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

    def test_stale_registered_native_table_fails_and_never_falls_back_to_a_sidecar(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        # A perfectly valid legacy sidecar exists too; it must not rescue a stale native table.
        (tmp_path / "ds" / "tables").mkdir()
        _coords().to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)
        table = open_native_table(_species_group(store), "coords")
        assert table is not None
        table["left_pad"][0] = 5  # edited without re-registering

        with pytest.raises(ValueError, match="content changed since registration.*left_pad"):
            _dataset(tmp_path / "ds")
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["stale"]

    @pytest.mark.parametrize("verify_tables", [True, False])
    def test_missing_registered_native_table_fails_even_when_a_sidecar_exists(self, tmp_path, verify_tables):
        store = _build_native(tmp_path / "ds")
        (tmp_path / "ds" / "tables").mkdir()
        _coords().to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)
        shutil.rmtree(store / SPECIES / "tables" / "coords")

        with pytest.raises(FileNotFoundError, match="registered"):
            _dataset(tmp_path / "ds", verify_tables=verify_tables)
        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["missing"]

    def test_unregistered_native_group_is_ignored_and_the_legacy_sidecar_is_used(self, tmp_path, caplog):
        store = _build_legacy(tmp_path / "ds", register=False)
        # An interrupted migration: the group was written but never registered.
        write_native_table(_species_group(store), "coords", _coords().assign(left_pad=7), expected_ids=_ids())

        with caplog.at_level("WARNING"):
            dataset = _dataset(tmp_path / "ds")

        assert "not registered" in caplog.text and "interrupted" in caplog.text
        assert dataset[0]["content_mask"].all()  # the sidecar (left_pad=0) was used, not the orphan (7)
        assert "storage" not in dataset.table_identity["coords"]

    def test_explicit_override_wins_over_registered_native_and_is_marked_unverified(self, tmp_path):
        _build_native(tmp_path / "ds")
        external = tmp_path / "external"
        external.mkdir()
        _coords().assign(left_pad=3).to_parquet(external / f"{SPECIES}_coords.parquet", index=False)

        dataset = _dataset(tmp_path / "ds", config={**SPLIT_CONFIG, "tables_dir": str(external)})

        identity = dataset.table_identity["coords"]
        assert identity["verified"] is False and identity["registered"] is False
        assert "storage" not in identity
        assert not dataset[0]["content_mask"].all()  # the override's padding, not the native table's

    def test_rewriting_a_parquet_override_does_not_replace_the_native_registration(self, tmp_path):
        """Regression: rewrite_table always called refresh_registration, which only checked that
        *some* entry existed for (species, kind) -- not that it was this Parquet file. Rewriting
        an unrelated override for a dataset with registered native coords therefore replaced the
        native registration with the override, silently changing every future default read
        (github.com/AllenOCTO/RegRex/pull/431 review)."""
        store = _build_native(tmp_path / "ds")
        native_entry_before = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        external = tmp_path / "external"
        external.mkdir()
        _coords().assign(left_pad=3).to_parquet(external / f"{SPECIES}_coords.parquet", index=False)

        update_table(
            store,
            SPECIES,
            "coords",
            lambda frame: frame.assign(left_pad=9),
            produced_by="test",
            tables_dir_override=external,
        )

        native_entry_after = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        assert native_entry_after == native_entry_before  # untouched by the override rewrite
        # A default (no-override) read still resolves the native table, unaffected.
        assert open_dataset(tmp_path / "ds").species[0].coords_source == "native"
        assert load_table(store, SPECIES, "coords")["left_pad"].tolist() == [0] * N
        # The override file itself was still rewritten -- just never registered over the native one.
        assert pd.read_parquet(external / f"{SPECIES}_coords.parquet")["left_pad"].tolist() == [9] * N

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

    def test_explicit_tables_dir_still_writes_a_registered_sidecar(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")
        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        assert entry is not None and entry.storage == "parquet"
        assert open_dataset(tmp_path / "ds").species[0].coords_source == "registered-parquet"


class TestWriteCoordsTable:
    """The coords-writing helper both builders (zarr_build, tfr_to_zarr) share.

    Regression: with ``tables_dir=None`` (native, the new default), the caller must get back a
    usable location string instead of an unset local (a ``NameError`` at the tail of
    ``convert_species``'s summary construction, github.com/AllenOCTO/RegRex/pull/431 review).
    """

    def test_native_default_returns_a_resolved_location_and_registers(self, tmp_path):
        from regrex.data.table_access import write_coords_table

        store = tmp_path / "ds" / "data.zarr"
        root = zarr.open_group(str(store), mode="w")
        group = _make_species_group(root, SPECIES)

        location = write_coords_table(store, group, _coords(), tables_dir=None, produced_by="test")

        assert location and isinstance(location, str)
        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        assert entry is not None and entry.storage == "zarr" and entry.path in location

    def test_explicit_tables_dir_returns_the_parquet_path_and_registers(self, tmp_path):
        from regrex.data.table_access import write_coords_table

        store = tmp_path / "ds" / "data.zarr"
        tables_dir = tmp_path / "ds" / "tables"
        root = zarr.open_group(str(store), mode="w")
        group = _make_species_group(root, SPECIES)

        location = write_coords_table(store, group, _coords(), tables_dir=tables_dir, produced_by="test")

        assert location == str(tables_dir / f"{SPECIES}_coords.parquet")
        assert Path(location).exists()
        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "coords")
        assert entry is not None and entry.storage == "parquet"

    def test_remote_tables_dir_is_supported(self, memory_root):
        from regrex.data.table_access import write_coords_table

        store = f"{memory_root}/data.zarr"
        root = zarr.open_group(store, mode="w")
        group = _make_species_group(root, SPECIES)

        location = write_coords_table(store, group, _coords(), tables_dir=f"{memory_root}/tables", produced_by="test")

        assert location == f"{memory_root}/tables/{SPECIES}_coords.parquet"
        assert load_table(store, SPECIES, "coords").shape[0] == N


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


class TestMigration:
    @pytest.mark.parametrize("registered", [True, False])
    def test_migration_preserves_selection_and_leaves_originals_untouched(self, tmp_path, registered):
        store = _build_legacy(tmp_path / "ds", register=registered, specificity=True)
        sidecars = sorted((tmp_path / "ds" / "tables").glob("*.parquet"))
        hashes = {p.name: _sha256(p) for p in sidecars}
        arrays_before = {name: _species_group(store, mode="r")[name][:] for name in ("seq", "target", "id")}
        before = {
            (split, cfg_name): _selection(_dataset(tmp_path / "ds", split=split, config=cfg))
            for split in ("train", "val")
            for cfg_name, cfg in (("chrom", SPLIT_CONFIG), ("specific", SPECIFICITY_CONFIG))
        }

        results = migrate_tables_to_native(tmp_path / "ds")

        assert {(r.kind, r.status) for r in results} == {("coords", "migrated"), ("specificity", "migrated")}
        assert {p.name: _sha256(p) for p in sidecars} == hashes  # originals byte-identical
        assert sorted(p.name for p in (tmp_path / "ds" / "tables").iterdir()) == sorted(hashes)  # nothing added/removed
        for name, before_array in arrays_before.items():  # arrays untouched
            np.testing.assert_array_equal(_species_group(store, mode="r")[name][:], before_array)
        assert read_schema_version(zarr.open_group(str(store), mode="r")) == REGREX_DATASET_SCHEMA_VERSION
        for (split, cfg_name), expected in before.items():
            cfg = SPECIFICITY_CONFIG if cfg_name == "specific" else SPLIT_CONFIG
            migrated = _dataset(tmp_path / "ds", split=split, config=cfg)
            _assert_same_selection(expected, _selection(migrated))
        handle = open_dataset(tmp_path / "ds")
        assert handle.species[0].coords_source == "native"
        assert handle.species[0].specificity_source == "native"

    def test_registration_records_lineage_and_specificity_provenance(self, tmp_path):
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
        register_table(store_path=store, species=SPECIES, kind="specificity", table_path=sidecar, produced_by="test")  # type: ignore[arg-type]

        migrate_tables_to_native(tmp_path / "ds", kinds=["specificity"])

        entry = read_inventory(zarr.open_group(str(store), mode="r")).entry_for(SPECIES, "specificity")
        assert entry is not None and entry.is_native
        assert entry.migrated_from_path == f"tables/{SPECIES}_specificity.parquet"
        assert entry.migrated_from_sha256 == _sha256(sidecar)
        info = describe_native_table(open_native_table(_species_group(store, mode="r"), "specificity"))  # type: ignore[arg-type]
        assert info.provenance["source_parquet_metadata"]["regrex_specificity"] == {"method": "gini", "rule": "std"}

    def test_dry_run_validates_and_writes_nothing_then_migration_is_idempotent(self, tmp_path):
        store = _build_legacy(tmp_path / "ds", specificity=True)
        inventory_before = zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR]

        dry = migrate_tables_to_native(tmp_path / "ds", dry_run=True)

        assert {r.status for r in dry} == {"would-migrate"}
        assert zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR] == inventory_before
        assert "tables" not in _species_group(store, mode="r")

        first = migrate_tables_to_native(tmp_path / "ds")
        inventory_after = zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR]
        second = migrate_tables_to_native(tmp_path / "ds")

        assert {r.status for r in first} == {"migrated"}
        assert {r.status for r in second} == {"already-native"}
        assert zarr.open_group(str(store), mode="r").attrs[TABLE_INVENTORY_ATTR] == inventory_after

    def test_already_native_is_verified_not_just_trusted(self, tmp_path):
        """Regression: migration reported "already-native" solely because the inventory said
        storage="zarr", without checking the group is actually present/valid. A missing or
        tampered native table was reported as a successful no-op instead of failing with repair
        guidance (github.com/AllenOCTO/RegRex/pull/431 review)."""
        store = _build_native(tmp_path / "ds")

        table = open_native_table(_species_group(store), "coords")
        assert table is not None
        table["left_pad"][0] = 99  # tamper without re-registering -> stale digest

        with pytest.raises(ValueError, match="content changed since registration"):
            migrate_tables_to_native(tmp_path / "ds")

        shutil.rmtree(store / SPECIES / "tables" / "coords")
        with pytest.raises(FileNotFoundError, match="registered"):
            migrate_tables_to_native(tmp_path / "ds")

    def test_kinds_without_a_source_are_reported_not_invented(self, tmp_path):
        _build_legacy(tmp_path / "ds")  # coords only
        results = migrate_tables_to_native(tmp_path / "ds")
        assert {(r.kind, r.status) for r in results} == {("coords", "migrated"), ("specificity", "no-source")}

    def test_stale_registered_sidecar_is_not_migrated(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")
        _coords().assign(left_pad=9).to_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet", index=False)

        with pytest.raises(ValueError, match="content changed since registration"):
            migrate_tables_to_native(tmp_path / "ds")
        assert "tables" not in _species_group(store, mode="r")

    def test_unsupported_column_fails_without_publishing_anything(self, tmp_path):
        store = _build_legacy(tmp_path / "ds", register=False)
        path = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
        _coords().assign(when=pd.to_datetime(["2020-01-01"] * N)).to_parquet(path, index=False)

        with pytest.raises(TypeError, match="when.*datetime64"):
            migrate_tables_to_native(tmp_path / "ds")

        assert "tables" not in _species_group(store, mode="r")
        assert read_inventory(zarr.open_group(str(store), mode="r")).is_empty

    def test_misaligned_sidecar_is_not_migrated(self, tmp_path):
        store = _build_legacy(tmp_path / "ds", register=False)
        path = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
        _coords().iloc[::-1].reset_index(drop=True).to_parquet(path, index=False)

        with pytest.raises(ValueError, match="id mismatch"):
            migrate_tables_to_native(tmp_path / "ds")
        assert "tables" not in _species_group(store, mode="r")

    def test_unknown_species_is_rejected(self, tmp_path):
        _build_legacy(tmp_path / "ds")
        with pytest.raises(ValueError, match="not found in the store"):
            migrate_tables_to_native(tmp_path / "ds", species=["mouse"])

    def test_cli_wrapper_runs_dry_run_and_migration(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")
        script = _load_script("migrate_dataset_tables")

        script.main(["--dataset", str(tmp_path / "ds"), "--dry-run"])
        assert "tables" not in _species_group(store, mode="r")
        script.main(["--dataset", str(tmp_path / "ds"), "--kinds", "coords"])
        assert open_dataset(tmp_path / "ds").species[0].coords_source == "native"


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
        _build_legacy(tmp_path / "ds")
        legacy = _dataset(tmp_path / "ds").table_identity["coords"]
        migrate_tables_to_native(tmp_path / "ds")
        native = _dataset(tmp_path / "ds").table_identity["coords"]

        assert native["storage"] == "zarr" and "storage" not in legacy
        assert native["sha256"] != legacy["sha256"]
        assert native["n_rows"] == legacy["n_rows"]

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

        with pytest.raises(FileNotFoundError, match="specificity sidecar not found"):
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

    def test_remote_migration_reads_remote_sidecars_and_keeps_them(self, memory_root):
        store = f"{memory_root}/data.zarr"
        root = zarr.open_group(store, mode="w")
        stamp_schema_version(root)
        _make_species_group(root, SPECIES)
        sidecar = f"{memory_root}/tables/{SPECIES}_coords.parquet"
        _coords().to_parquet(sidecar, index=False)
        register_table(store_path=store, species=SPECIES, kind="coords", table_path=sidecar, produced_by="test")
        before = _selection(_dataset(store))

        results = migrate_tables_to_native(store)

        assert [(r.kind, r.status) for r in results] == [("coords", "migrated"), ("specificity", "no-source")]
        assert fsspec.filesystem("memory").exists(sidecar.removeprefix("memory://"))
        _assert_same_selection(before, _selection(_dataset(store)))


# ---------------------------------------------------------------------------
# Orthology index verification
# ---------------------------------------------------------------------------


class TestOrthologyIndexVerification:
    def test_verify_on_init_checks_the_splits_dir_table_not_the_canonical_one(self, tmp_path, monkeypatch):
        """Regression: verify_on_init used to re-resolve coords with no override, so it could
        validate self.indices (built from an explicit splits_dir) against an unrelated,
        differently-located coords table instead (github.com/AllenOCTO/RegRex/pull/431 review).

        The dataset legitimately resolves coords twice regardless of the bug -- once for padding
        (always the canonical/registered table) and once for the orthology split (the splits_dir
        override) -- so what distinguishes fixed from buggy behaviour is which override
        *verification itself* requests, not how many distinct tables exist overall. Note that
        ``_resolve_table`` memoizes by key, so a spy on the module-level resolver would miss a
        cache-hit call entirely; the spy instead wraps the bound ``_resolve_table`` method, which
        runs on every logical request whether or not it hits the cache.
        """
        from regrex.data.zarr_dataset import SingleSpecieDataset

        # A registered, native coords table at the canonical location -- present (used for
        # padding), but must not be what verification reads, since it did not produce self.indices.
        _build_native(tmp_path / "ds")
        splits_dir = tmp_path / "external_splits"
        splits_dir.mkdir()
        _coords().to_parquet(splits_dir / f"{SPECIES}_coords.parquet", index=False)

        coords_overrides: list[str | None] = []
        real_resolve_table = SingleSpecieDataset._resolve_table

        def spy(self, kind, path_override=None, tables_dir_override=None):
            if kind == "coords":
                coords_overrides.append(tables_dir_override)
            return real_resolve_table(self, kind, path_override=path_override, tables_dir_override=tables_dir_override)

        monkeypatch.setattr(SingleSpecieDataset, "_resolve_table", spy)

        _dataset(
            tmp_path / "ds",
            config={"method": "orthology", "splits_dir": str(splits_dir)},
            verify_on_init=True,
        )

        # Last coords resolution is the one made inside _verify_index_correspondence (it runs
        # after everything else in __init__); it must reuse the splits_dir override.
        assert coords_overrides[-1] == str(splits_dir), (
            f"verification resolved coords with tables_dir_override={coords_overrides[-1]!r}, "
            f"expected the splits_dir override {str(splits_dir)!r} that produced self.indices "
            f"(all coords resolutions, in order: {coords_overrides})"
        )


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

    def test_describe_reports_legacy_provenance_and_limits(self, tmp_path):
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

    def test_assign_dataset_splits_from_folds_refreshes_a_registered_sidecar(self, tmp_path):
        store = _build_legacy(tmp_path / "ds")

        assign_dataset_splits_from_folds(store, SPECIES, val_folds=[1], test_folds=[2])

        assert [s.state for s in open_dataset(tmp_path / "ds").verify_tables()] == ["ok"]
        assert list(pd.read_parquet(tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet")["split"])[:3] == [
            "train",
            "val",
            "test",
        ]

    def test_orthology_split_script_updates_native_coords_including_unassigned_rows(self, tmp_path):
        store = _build_native(tmp_path / "ds")
        script = _load_script("assign_orthology_splits")
        splits = {
            "train": {SPECIES: [0, 1, 2, 3]},
            "val": {SPECIES: [4, 5]},
            "test": {SPECIES: [6]},
        }  # row 7 is not in the orthology graph

        stats = script.assign_splits_to_parquets(
            [SPECIES], splits, tables_dir=None, store_path=store, provenance={"orthology_split": {"seed": 1}}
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
        assert list(train.indices) == [0, 1, 2, 3]  # no splits_dir needed: the dataset's own table is used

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

    def test_resolve_table_reports_how_each_table_was_found(self, tmp_path):
        native = _build_native(tmp_path / "native")
        legacy = _build_legacy(tmp_path / "legacy", register=False)

        assert resolve_table(native, SPECIES, "coords").source == "native"
        assert resolve_table(legacy, SPECIES, "coords").source == "unregistered-parquet"
        assert resolve_table(legacy, SPECIES, "coords", tables_dir_override=tmp_path / "legacy" / "tables").source == (
            "override-parquet"
        )
        assert not resolve_table(native, SPECIES, "specificity").exists
