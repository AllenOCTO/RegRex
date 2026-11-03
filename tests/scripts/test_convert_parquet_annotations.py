"""Tests for scripts/convert_parquet_annotations.py.

This is the only place Parquet sidecars are read: the package's runtime code (regrex.data)
requires a dataset's sequences/tracks metadata to already be published Xarray annotations. These
tests build legacy (pre-annotation, Parquet-sidecar) datasets directly and drive the conversion
through it.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.data.storage.dataset_store import (
    DATASET_SCHEMA_VERSION,
    INVENTORY_ATTR,
    UnsupportedDatasetError,
    read_inventory,
    read_schema_version,
)
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store

L, OUTPUT_BINS, C, N = 24, 4, 3, 8
SPECIES = "human"
_TABLE_INVENTORY_ATTR = "regrex_table_inventory"  # legacy root attr the conversion removes


def _ids(n: int = N) -> list[str]:
    return [f"{SPECIES}_w{i}" for i in range(n)]


def _coords(n: int = N, *, split_with_nulls: bool = False) -> pd.DataFrame:
    half = n // 2
    split = ["train", "val", "test", None] * n if split_with_nulls else ["train"] * n
    return pd.DataFrame(
        {
            "chrom": ["chr1"] * half + ["chr2"] * (n - half),
            "start": np.arange(n, dtype="int64") * L,
            "end": (np.arange(n, dtype="int64") + 1) * L,
            "id": _ids(n),
            "left_pad": np.zeros(n, dtype="int32"),
            "right_pad": np.zeros(n, dtype="int32"),
            "split": split[:n],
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


def _build_legacy(
    dataset_dir: Path,
    *,
    specificity: bool = False,
    split_with_nulls: bool = False,
    zarr_format: Literal[2, 3] = 3,
    species: str = SPECIES,
) -> Path:
    """Dataset directory whose sequences/tracks metadata is still Parquet sidecars (pre-annotations)."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="a", zarr_format=zarr_format)  # no schema version stamped
    group = root.create_group(species)
    rng = np.random.default_rng(0)
    group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array(_ids(), dtype="U32"))
    group.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]
    group.attrs["n_celltypes"] = C
    group["target"].attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]
    group["target"].attrs["descriptions"] = [f"cell type {i}" for i in range(C)]
    root.attrs[_TABLE_INVENTORY_ATTR] = {"version": 1, "tables": []}

    tables = dataset_dir / "tables"
    tables.mkdir(exist_ok=True)
    _coords(split_with_nulls=split_with_nulls).to_parquet(tables / f"{species}_coords.parquet", index=False)
    if specificity:
        _specificity().to_parquet(tables / f"{species}_specificity.parquet", index=False)
    return store


def _species_group(store, mode: str = "a") -> zarr.Group:
    return zarr.open_group(str(store), mode=mode)[SPECIES]  # type: ignore[return-value]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_script(name: str):
    """Import a top-level ``scripts/`` module by path (they are not an importable package)."""
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CONVERT_SCRIPT = _load_script("convert_parquet_annotations")


@pytest.fixture(scope="module")
def convert():
    return CONVERT_SCRIPT


def test_converts_publishes_annotations_and_leaves_originals_untouched(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds", specificity=True)
    sidecars = sorted((tmp_path / "ds" / "tables").glob("*.parquet"))
    hashes = {p.name: _sha256(p) for p in sidecars}
    arrays_before = {name: _species_group(store, mode="r")[name][:] for name in ("seq", "target", "id")}

    results = convert.convert_parquet_annotations(store)

    assert [(r.species, r.status, r.n_sequences, r.n_tracks) for r in results] == [(SPECIES, "converted", N, C)]
    assert {p.name: _sha256(p) for p in sidecars} == hashes  # originals byte-identical
    for name, before_array in arrays_before.items():  # arrays untouched
        np.testing.assert_array_equal(_species_group(store, mode="r")[name][:], before_array)

    root = zarr.open_group(str(store), mode="r")
    assert read_schema_version(root) == DATASET_SCHEMA_VERSION
    assert _TABLE_INVENTORY_ATTR not in root.attrs
    species_group = root[SPECIES]
    assert "celltype_names" not in species_group.attrs and "n_celltypes" not in species_group.attrs
    assert "celltype_names" not in species_group["target"].attrs  # type: ignore[index]
    assert "descriptions" not in species_group["target"].attrs  # type: ignore[index]

    sequences = resolve(store, SPECIES, "sequences").read()
    assert list(sequences["id"]) == _ids()
    assert "chromosome" in sequences.columns and "chrom" not in sequences.columns
    assert sequences["specificity_score"].tolist() == pytest.approx(np.linspace(0, 1, N).tolist())
    tracks = resolve(store, SPECIES, "tracks").read()
    assert tracks["track_id"].tolist() == [f"ct_{i}" for i in range(C)]
    assert tracks["description"].tolist() == [f"cell type {i}" for i in range(C)]


def test_null_split_values_get_the_unassigned_sentinel(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds", split_with_nulls=True)
    convert.convert_parquet_annotations(store)
    sequences = resolve(store, SPECIES, "sequences").read()
    assert "unassigned" in sequences["split"].tolist()
    assert not sequences["split"].isna().any()


def test_split_column_gets_role_split_and_descriptions_mention_the_source(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds", specificity=True)
    convert.convert_parquet_annotations(store)
    ds = resolve(store, SPECIES, "sequences").dataset()
    assert ds["split"].attrs["role"] == "split"
    assert ds["split"].attrs["description"]
    assert "coords.parquet" in ds.attrs["description"]
    assert ds["specificity_score"].attrs["description"]
    assert ds["is_specific"].attrs["description"]
    tracks_ds = resolve(store, SPECIES, "tracks").dataset()
    assert tracks_ds.attrs["description"]
    assert tracks_ds["description"].attrs["description"]


def test_unknown_column_gets_generic_description_and_warns(tmp_path, convert, caplog):
    dataset_dir = tmp_path / "ds"
    store = _build_legacy(dataset_dir)
    coords_path = dataset_dir / "tables" / f"{SPECIES}_coords.parquet"
    _coords().assign(mystery=np.arange(N)).to_parquet(coords_path, index=False)

    with caplog.at_level("WARNING"):
        convert.convert_parquet_annotations(store)

    ds = resolve(store, SPECIES, "sequences").dataset()
    assert "mystery" in ds["mystery"].attrs["description"]
    assert "mystery" in caplog.text


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("already_converted", [False, True])
@pytest.mark.parametrize("mismatch", ["seq_rows", "target_rows", "target_tracks", "coords_ids", "provenance"])
def test_all_species_are_preflighted_before_any_mutation(tmp_path, convert, dry_run, already_converted, mismatch):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    if already_converted:
        convert.convert_parquet_annotations(store)
        zarr.open_group(store, mode="a")[SPECIES].attrs["celltype_names"] = ["pending-cleanup"]
    _build_legacy(directory, species="mouse", specificity=mismatch == "provenance")
    group = zarr.open_group(store, mode="a")["mouse"]
    if mismatch == "seq_rows":
        group["seq"].resize((N - 1, L))
    elif mismatch == "target_rows":
        group["target"].resize((N - 1, OUTPUT_BINS, C))
    elif mismatch == "target_tracks":
        group["target"].resize((N, OUTPUT_BINS, C + 1))
    elif mismatch == "coords_ids":
        group["id"][0] = "wrong-id"
    else:
        path = directory / "tables" / "mouse_specificity.parquet"
        frame = pd.read_parquet(path)
        frame["method"] = 1
        frame.to_parquet(path, index=False)
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    with pytest.raises(InvalidAnnotationError):
        convert.convert_parquet_annotations(store, species=[SPECIES, "mouse"], dry_run=dry_run)
    assert {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


def test_multi_species_conversion_keeps_all_inventory_entries(tmp_path, convert):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    _build_legacy(directory, species="mouse")
    results = convert.convert_parquet_annotations(store, species=[SPECIES, "mouse"])
    assert [(r.species, r.status) for r in results] == [(SPECIES, "converted"), ("mouse", "converted")]
    for species in [SPECIES, "mouse"]:
        assert resolve(store, species, "sequences").verified
        assert resolve(store, species, "tracks").verified


def test_multi_species_retry_preserves_completed_generations(tmp_path, convert, monkeypatch):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    _build_legacy(directory, species="mouse")
    publish = convert.publish_frame

    def fail_later_species(store_path, species, axis, *args, **kwargs):
        if species == "mouse" and axis == "tracks":
            raise OSError("simulated later publication failure")
        return publish(store_path, species, axis, *args, **kwargs)

    monkeypatch.setattr(convert, "publish_frame", fail_later_species)
    with pytest.raises(OSError, match="later publication failure"):
        convert.convert_parquet_annotations(store, species=[SPECIES, "mouse"])
    completed = resolve(store, SPECIES, "sequences").entry.path
    root = zarr.open_group(store, mode="r")
    assert "celltype_names" in root[SPECIES].attrs
    assert "celltype_names" in root["mouse"].attrs

    monkeypatch.setattr(convert, "publish_frame", publish)
    results = convert.convert_parquet_annotations(store, species=[SPECIES, "mouse"])
    assert [r.status for r in results] == ["already-converted", "converted"]
    assert resolve(store, SPECIES, "sequences").entry.path == completed
    root = zarr.open_group(store, mode="r")
    for species in [SPECIES, "mouse"]:
        assert resolve(store, species, "tracks").verified
        assert "celltype_names" not in root[species].attrs


def test_dry_run_validates_and_writes_nothing(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds", specificity=True)

    results = convert.convert_parquet_annotations(store, dry_run=True)

    assert [(r.species, r.status, r.n_sequences, r.n_tracks) for r in results] == [(SPECIES, "would-convert", N, C)]
    root = zarr.open_group(str(store), mode="r")
    assert read_schema_version(root) is None
    assert _TABLE_INVENTORY_ATTR in root.attrs
    assert "annotations" not in root[SPECIES]


@pytest.mark.parametrize("dry_run", [False, True])
def test_duplicate_sequence_at_same_locus_is_rejected_without_modification(tmp_path, convert, dry_run):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    group = _species_group(store)
    group["seq"][1] = group["seq"][0]
    coords_path = directory / "tables" / f"{SPECIES}_coords.parquet"
    coords = pd.read_parquet(coords_path)
    coords.loc[1, ["chrom", "start", "end"]] = coords.loc[0, ["chrom", "start", "end"]].to_numpy()
    coords.to_parquet(coords_path, index=False)
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    with pytest.raises(InvalidAnnotationError, match="same genomic coordinate"):
        convert.convert_parquet_annotations(store, dry_run=dry_run)

    assert {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("problem", ["conflict", "non_string"])
def test_invalid_legacy_track_names_are_rejected_without_modification(tmp_path, convert, dry_run, problem):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    group = _species_group(store)
    if problem == "conflict":
        group["target"].attrs["celltype_names"] = [f"ct_{i}" for i in reversed(range(C))]
        match = "conflicting ordered"
    else:
        group["target"].attrs["celltype_names"] = list(range(C))
        match = "must contain only strings"
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    with pytest.raises(InvalidAnnotationError, match=match):
        convert.convert_parquet_annotations(store, dry_run=dry_run)

    assert {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("dry_run", [False, True])
def test_partial_first_schema_upgrade_is_rejected_without_modification(tmp_path, convert, dry_run):
    directory = tmp_path / "ds"
    store = _build_legacy(directory)
    _build_legacy(directory, species="mouse")
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="must convert every species"):
        convert.convert_parquet_annotations(store, species=[SPECIES], dry_run=dry_run)

    assert {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("authority", ["target", "species_group"])
def test_single_legacy_track_name_authority_is_preserved(tmp_path, convert, authority):
    store = _build_legacy(tmp_path / "ds")
    group = _species_group(store)
    if authority == "target":
        group.attrs.pop("celltype_names")
    else:
        group["target"].attrs.pop("celltype_names")

    convert.convert_parquet_annotations(store)

    assert resolve(store, SPECIES, "tracks").read()["track_id"].tolist() == [f"ct_{i}" for i in range(C)]


def test_already_converted_store_is_skipped_after_verification(tmp_path, convert):
    store = tmp_path / "already.zarr"
    make_store(store, species=SPECIES, n_sequences=N, track_ids=[f"ct_{i}" for i in range(C)])

    results = convert.convert_parquet_annotations(store)

    assert [(r.species, r.status) for r in results] == [(SPECIES, "already-converted")]


def test_already_converted_but_invalid_annotation_raises(tmp_path, convert):
    store = tmp_path / "broken.zarr"
    make_store(store, species=SPECIES, n_sequences=N, track_ids=[f"ct_{i}" for i in range(C)])
    root = zarr.open_group(str(store), mode="a")
    entry = root.attrs[INVENTORY_ATTR]["entries"][0]
    del root[entry["path"]]  # remove the registered generation without updating the inventory

    with pytest.raises(InvalidAnnotationError, match="missing"):
        convert.convert_parquet_annotations(store)


def test_retry_after_registration_failure_succeeds(tmp_path, convert, monkeypatch):
    store = _build_legacy(tmp_path / "ds")
    from regrex.data.storage import annotation_storage

    original = annotation_storage._load_checked
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated registration failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(annotation_storage, "_load_checked", flaky)

    with pytest.raises(RuntimeError, match="simulated registration failure"):
        convert.convert_parquet_annotations(store)

    results = convert.convert_parquet_annotations(store)
    assert results[0].species == SPECIES and results[0].status == "converted"


def test_retry_after_failure_between_sequences_and_tracks_succeeds(tmp_path, convert, monkeypatch):
    store = _build_legacy(tmp_path / "ds")
    original = convert.publish_frame

    def fail_on_tracks(store_path, species, axis, *args, **kwargs):
        if axis == "tracks":
            raise RuntimeError("simulated tracks failure")
        return original(store_path, species, axis, *args, **kwargs)

    monkeypatch.setattr(convert, "publish_frame", fail_on_tracks)
    with pytest.raises(RuntimeError, match="simulated tracks failure"):
        convert.convert_parquet_annotations(store)
    assert read_inventory(zarr.open_group(store, mode="r")).entry_for(SPECIES, "tracks") is None

    monkeypatch.setattr(convert, "publish_frame", original)
    results = convert.convert_parquet_annotations(store)
    assert results[0].status == "converted"
    root = zarr.open_group(store, mode="r")
    assert "celltype_names" not in root[SPECIES]["target"].attrs


def test_unknown_species_is_rejected(tmp_path, convert):
    _build_legacy(tmp_path / "ds")
    store = tmp_path / "ds" / "data.zarr"
    with pytest.raises(ValueError, match="not found in the store"):
        convert.convert_parquet_annotations(store, species=["mouse"])


def test_missing_coords_parquet_is_rejected(tmp_path, convert):
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    store = dataset_dir / "data.zarr"
    root = zarr.open_group(str(store), mode="w")
    group = root.create_group(SPECIES)
    rng = np.random.default_rng(0)
    group.create_array("seq", data=rng.integers(0, NUM_BASES, size=(N, L), dtype=np.uint8))
    group.create_array("target", data=rng.random((N, OUTPUT_BINS, C)).astype(np.float32))
    group.create_array("id", data=np.array(_ids(), dtype="U32"))
    group.attrs["celltype_names"] = [f"ct_{i}" for i in range(C)]

    with pytest.raises(FileNotFoundError, match="no coords Parquet"):
        convert.convert_parquet_annotations(store)


def test_misaligned_coords_parquet_is_rejected(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds")
    path = tmp_path / "ds" / "tables" / f"{SPECIES}_coords.parquet"
    _coords().iloc[::-1].reset_index(drop=True).to_parquet(path, index=False)

    with pytest.raises(InvalidAnnotationError, match="id differs"):
        convert.convert_parquet_annotations(store)
    assert "annotations" not in _species_group(store, mode="r")


def test_cli_wrapper_runs_dry_run_and_conversion(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds")

    convert.main(["--store", str(store), "--dry-run"])
    assert "annotations" not in _species_group(store, mode="r")

    convert.main(["--store", str(store)])
    sequences = resolve(store, SPECIES, "sequences").read()
    assert len(sequences) == N


def test_raw_fold_labels_are_not_marked_as_split(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds")
    path = Path(store).parent / "tables" / f"{SPECIES}_coords.parquet"
    frame = pd.read_parquet(path)
    frame["fold"] = ["fold0", "valid"] * (len(frame) // 2) + ["fold0"] * (len(frame) % 2)
    frame.to_parquet(path, index=False)

    convert.convert_parquet_annotations(store)
    sequences = resolve(store, SPECIES, "sequences").dataset()
    assert "role" not in sequences["fold"].attrs


@pytest.mark.parametrize("dtype", ["string", "string[pyarrow]", object])
def test_split_columns_keep_their_role_for_any_string_dtype(tmp_path, convert, dtype):
    store = _build_legacy(tmp_path / "ds")
    path = Path(store).parent / "tables" / f"{SPECIES}_coords.parquet"
    frame = pd.read_parquet(path)
    frame["fold_0"] = pd.Series((["train", "val", "test"] * N)[: len(frame)], dtype=dtype)
    frame.to_parquet(path, index=False)

    convert.convert_parquet_annotations(store)
    sequences = resolve(store, SPECIES, "sequences").dataset()
    assert sequences["fold_0"].attrs["role"] == "split"


@pytest.mark.parametrize("dry_run", [False, True])
def test_format2_conversion_rejected_without_modification(tmp_path, convert, dry_run):
    store = _build_legacy(tmp_path / "ds", zarr_format=2)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(UnsupportedDatasetError, match="Zarr format 3; found format 2"):
        convert.convert_parquet_annotations(store, dry_run=dry_run)
    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_development_layout_conversion_rejected_before_schema_upgrade(tmp_path, convert):
    store = _build_legacy(tmp_path / "ds")
    zarr.open_group(str(store), mode="a")[SPECIES].require_group("annotations").require_group("regions")
    before = {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()}
    with pytest.raises(UnsupportedDatasetError, match="rebuild the dataset"):
        convert.convert_parquet_annotations(store)
    assert {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()} == before
