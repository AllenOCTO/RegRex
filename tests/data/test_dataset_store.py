"""Tests for :mod:`regrex.data.dataset_store`: inventory, resolution and publication."""

from __future__ import annotations

import dataclasses
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr
import zarr.core.attributes as zattrs

from regrex.data import annotations as ann
from regrex.data.annotations import PROVENANCE_ATTR, InvalidAnnotationError, VariableInfo
from regrex.data.dataset_store import (
    INVENTORY_ATTR,
    SCHEMA_VERSION_ATTR,
    AnnotationVariable,
    MissingAnnotationError,
    UnsupportedDatasetError,
    add_annotation_variable,
    add_split,
    check_entry,
    publish_frame,
    read_inventory,
    resolve,
    set_annotation_variables,
    stamp_schema_version,
)
from tests.data.store_helpers import make_store

SPECIES = "human"


def _memory_url() -> str:
    """A fresh, isolated ``memory://`` store URL."""
    return f"memory://regrex-test-{uuid.uuid4().hex}"


class TestResolve:
    def test_verified_returns_content_and_verified_true(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        ref = resolve(store, SPECIES, "regions", verify=True)
        assert ref.verified is True
        assert ref.read()["id"].tolist() == [f"{SPECIES}_{i}" for i in range(4)]

    def test_unverified_is_presence_only_and_identity_matches(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        verified = resolve(store, SPECIES, "regions", verify=True)
        unverified = resolve(store, SPECIES, "regions", verify=False)
        assert unverified.verified is False
        identity = unverified.identity()
        assert identity["verified"] is False
        assert identity["sha256"] == verified.entry.sha256

    def test_unregistered_species_raises_missing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        with pytest.raises(MissingAnnotationError):
            resolve(store, "mouse", "regions")

    def test_unregistered_axis_raises_missing(self, tmp_path: Path) -> None:
        store = tmp_path / "ds"
        root = zarr.open_group(str(store), mode="a")
        stamp_schema_version(root)
        group = root.require_group(SPECIES)
        group.create_array("seq", data=np.zeros((2, 4), dtype=np.int8))
        group.create_array("target", data=np.zeros((2, 1, 1), dtype=np.float32))
        ids = group.create_array("id", shape=(2,), dtype=str)
        ids[:] = np.array(["a", "b"], dtype=object)
        with pytest.raises(MissingAnnotationError):
            resolve(store, SPECIES, "regions")

    def test_registered_path_deleted_raises_missing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        del root[entry.path]
        with pytest.raises(MissingAnnotationError):
            resolve(store, SPECIES, "regions")

    def test_missing_schema_version_raises_unsupported(self, tmp_path: Path) -> None:
        store = tmp_path / "ds"
        zarr.open_group(str(store), mode="a")
        with pytest.raises(UnsupportedDatasetError, match="convert_parquet_annotations"):
            resolve(store, SPECIES, "regions")

    def test_schema_version_one_raises_unsupported(self, tmp_path: Path) -> None:
        store = tmp_path / "ds"
        root = zarr.open_group(str(store), mode="a")
        root.attrs[SCHEMA_VERSION_ATTR] = 1
        with pytest.raises(UnsupportedDatasetError, match="convert_parquet_annotations"):
            resolve(store, SPECIES, "regions")


class TestCheckEntry:
    def test_ok(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        assert check_entry(root, entry).state == "ok"

    def test_tampered_value_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        root[entry.path]["start"][0] = 999_999
        assert check_entry(root, entry).state == "invalid"

    def test_registered_n_rows_mismatch_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="a")
        inventory = read_inventory(root)
        entry = inventory.entry_for(SPECIES, "regions")
        assert entry is not None
        tampered = inventory.with_entry(dataclasses.replace(entry, n_rows=999))
        root.attrs[INVENTORY_ATTR] = tampered.to_dict()

        root = zarr.open_group(str(store), mode="r")
        bad_entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert bad_entry is not None
        status = check_entry(root, bad_entry)
        assert status.state == "invalid"
        assert "999" in status.detail

    def test_tracks_count_mismatching_target_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4, output_bins=2, track_ids=("t0", "t1"))
        root = zarr.open_group(str(store), mode="a")
        # Simulate drift: the dataset's tracks grew without re-registering the tracks annotation.
        root[SPECIES].create_array("target", data=np.zeros((4, 2, 3), dtype=np.float32), overwrite=True)
        entry = read_inventory(root).entry_for(SPECIES, "tracks")
        assert entry is not None
        status = check_entry(root, entry)
        assert status.state == "invalid"
        assert "tracks" in status.detail.lower()

    def test_misaligned_region_ids_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        root = zarr.open_group(str(store), mode="a")
        id_array = root[SPECIES]["id"]
        values = np.asarray(id_array[:])
        values[0] = "different_id"
        id_array[:] = values
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        status = check_entry(root, entry)
        assert status.state == "invalid"

    def test_os_error_during_read_propagates(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=2)
        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None

        def raise_os_error(*args: object, **kwargs: object) -> None:
            raise OSError("boom")

        monkeypatch.setattr(ann, "read", raise_os_error)
        with pytest.raises(OSError, match="boom"):
            check_entry(root, entry)


class TestReadInventory:
    def test_duplicate_species_axis_entries_raises_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        root.attrs[INVENTORY_ATTR] = {"entries": [entry.to_dict(), entry.to_dict()]}
        root = zarr.open_group(str(store), mode="r")
        with pytest.raises(InvalidAnnotationError):
            read_inventory(root)

    def test_non_mapping_attr_raises_invalid(self, tmp_path: Path) -> None:
        root = zarr.open_group(str(tmp_path / "ds"), mode="a")
        root.attrs[INVENTORY_ATTR] = ["not", "a", "mapping"]
        with pytest.raises(InvalidAnnotationError):
            read_inventory(root)

    def test_entry_missing_keys_raises_invalid(self, tmp_path: Path) -> None:
        root = zarr.open_group(str(tmp_path / "ds"), mode="a")
        root.attrs[INVENTORY_ATTR] = {"entries": [{"species": SPECIES}]}
        with pytest.raises(InvalidAnnotationError):
            read_inventory(root)


class TestPublishSafety:
    def test_failure_during_inventory_write_keeps_previous_generation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        before = resolve(store, SPECIES, "regions", verify=True).read()

        original_setitem = zattrs.Attributes.__setitem__

        def failing_setitem(self: zattrs.Attributes, key: str, value: object) -> None:
            if key == INVENTORY_ATTR:
                raise OSError("simulated failure during inventory write")
            return original_setitem(self, key, value)

        monkeypatch.setattr(zattrs.Attributes, "__setitem__", failing_setitem)
        new_frame = pd.DataFrame(
            {
                "id": before["id"].tolist(),
                "chromosome": ["chrX"] * len(before),
                "start": before["start"].tolist(),
                "end": before["end"].tolist(),
            }
        )
        with pytest.raises(OSError, match="simulated failure"):
            publish_frame(store, SPECIES, "regions", new_frame, description="Test regions.", produced_by="test")
        monkeypatch.undo()

        # The previous generation is still authoritative.
        after_failure = resolve(store, SPECIES, "regions", verify=True).read()
        pd.testing.assert_frame_equal(after_failure, before)

        # A retry succeeds, and the orphaned generation from the failed attempt is gone.
        publish_frame(store, SPECIES, "regions", new_frame, description="Test regions.", produced_by="test")
        after_retry = resolve(store, SPECIES, "regions", verify=True).read()
        assert after_retry["chromosome"].tolist() == ["chrX"] * len(before)

        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert entry is not None
        axis_group = root[SPECIES]["annotations"]["regions"]
        assert list(axis_group.group_keys()) == [entry.path.rsplit("/", 1)[-1]]

    def test_successful_replacement_deletes_superseded_generation(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        root = zarr.open_group(str(store), mode="r")
        first_entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert first_entry is not None

        new_frame = pd.DataFrame(
            {
                "id": [f"{SPECIES}_{i}" for i in range(3)],
                "chromosome": ["chrY"] * 3,
                "start": [0, 1, 2],
                "end": [1, 2, 3],
            }
        )
        publish_frame(store, SPECIES, "regions", new_frame, description="Test regions.", produced_by="test")

        root = zarr.open_group(str(store), mode="r")
        second_entry = read_inventory(root).entry_for(SPECIES, "regions")
        assert second_entry is not None
        assert second_entry.path != first_entry.path

        axis_group = root[SPECIES]["annotations"]["regions"]
        assert list(axis_group.group_keys()) == [second_entry.path.rsplit("/", 1)[-1]]

    def test_provenance_must_be_json_serializable(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        frame = pd.DataFrame(
            {
                "id": [f"{SPECIES}_{i}" for i in range(3)],
                "chromosome": ["chr1"] * 3,
                "start": [0, 1, 2],
                "end": [1, 2, 3],
            }
        )
        with pytest.raises(InvalidAnnotationError, match="JSON-serializable"):
            publish_frame(
                store,
                SPECIES,
                "regions",
                frame,
                description="Test regions.",
                produced_by="test",
                provenance={"tags": {1, 2, 3}},
            )


class TestSetVariables:
    def _publish_base(self, store: Path) -> None:
        frame = pd.DataFrame(
            {
                "id": [f"{SPECIES}_{i}" for i in range(3)],
                "chromosome": ["chr1", "chr2", "chr3"],
                "start": [0, 1000, 2000],
                "end": [8, 1008, 2008],
                "score": [1.0, 2.0, 3.0],
            }
        )
        publish_frame(
            store,
            SPECIES,
            "regions",
            frame,
            description="Test regions.",
            variables={"score": VariableInfo("Test score.", attrs={"unit": "au", "note": "orig"})},
            produced_by="setup",
            provenance={"source": "setup"},
        )

    def test_adding_new_variable_keeps_existing_variables_attrs_and_provenance(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        self._publish_base(store)

        add_split(store, SPECIES, "split", ["train", "val", "test"], description="Holdout.", produced_by="splitter")

        ds = resolve(store, SPECIES, "regions").dataset()
        assert ds["score"].values.tolist() == [1.0, 2.0, 3.0]
        assert ds["score"].attrs["unit"] == "au"
        assert ds["score"].attrs["note"] == "orig"
        assert ds.attrs[PROVENANCE_ATTR] == {"source": "setup"}
        assert ds["split"].values.tolist() == ["train", "val", "test"]

    def test_existing_name_without_overwrite_raises_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        with pytest.raises(InvalidAnnotationError, match="overwrite=True"):
            add_annotation_variable(
                store, SPECIES, "regions", "chromosome", ["chrX"] * 4, description="Chromosome.", role="coordinate"
            )

    def test_overwrite_replaces_values_and_attrs(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=3)
        self._publish_base(store)

        set_annotation_variables(
            store,
            SPECIES,
            "regions",
            {"score": AnnotationVariable([9.0, 9.0, 9.0], "Rescaled score.", attrs={"unit": "normalized"})},
            produced_by="rescaler",
            overwrite=True,
        )

        ds = resolve(store, SPECIES, "regions").dataset()
        assert ds["score"].values.tolist() == [9.0, 9.0, 9.0]
        assert ds["score"].attrs["unit"] == "normalized"
        assert ds["score"].attrs["produced_by"] == "rescaler"
        assert ds["score"].attrs["description"] == "Rescaled score."
        assert "note" not in ds["score"].attrs

    def test_multiple_split_columns_coexist(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        add_split(store, SPECIES, "split", ["train", "val", "test", "train"], description="Holdout.")
        add_split(store, SPECIES, "fold_0", ["train", "train", "val", "test"], description="Fold 0.")

        ds = resolve(store, SPECIES, "regions").dataset()
        assert ds["split"].values.tolist() == ["train", "val", "test", "train"]
        assert ds["fold_0"].values.tolist() == ["train", "train", "val", "test"]
        assert ann.split_variables(ds) == ["fold_0", "split"]

    def test_add_split_rejects_unknown_values_before_writing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        before = read_inventory(zarr.open_group(store, mode="r"))
        with pytest.raises(InvalidAnnotationError, match="unknown split value"):
            add_split(store, SPECIES, "fold_0", ["train", "valid", "test", "train"], description="Fold 0.")
        assert read_inventory(zarr.open_group(store, mode="r")) == before

    def test_add_variable_requires_description(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4)
        with pytest.raises(InvalidAnnotationError, match="every variable needs"):
            add_annotation_variable(store, SPECIES, "regions", "gc", [0.1, 0.2, 0.3, 0.4], description=" ")


class TestMemoryBackend:
    def test_publish_and_resolve_round_trip(self) -> None:
        store = _memory_url()
        make_store(store, species=SPECIES, n_regions=3)
        ref = resolve(store, SPECIES, "regions", verify=True)
        assert ref.verified is True
        assert ref.read()["id"].tolist() == [f"{SPECIES}_{i}" for i in range(3)]


@pytest.mark.parametrize("array", ["seq", "target"])
def test_regions_must_match_seq_and_target_row_counts(tmp_path, array):
    store = make_store(tmp_path / "s.zarr", n_regions=4)
    group = zarr.open_group(store, mode="a")["human"]
    shape = group[array].shape
    group.create_array(array, shape=(shape[0] + 1, *shape[1:]), dtype=group[array].dtype, overwrite=True)
    root = zarr.open_group(store, mode="r")
    entry = read_inventory(root).entry_for("human", "regions")
    status = check_entry(root, entry)
    assert status.state == "invalid"
    assert f"{array!r} has 5 rows" in status.detail


def test_malformed_non_mapping_inventory_entry_raises_contract_error(tmp_path):
    store = make_store(tmp_path / "s.zarr")
    root = zarr.open_group(store, mode="a")
    root.attrs[INVENTORY_ATTR] = {"entries": ["not-a-mapping"]}
    with pytest.raises(InvalidAnnotationError, match="Malformed"):
        read_inventory(zarr.open_group(store, mode="r"))


@pytest.mark.parametrize("remote", [False, True])
def test_store_path_of_round_trips_local_and_fsspec_stores(tmp_path, remote):
    from regrex.data.dataset_store import store_path_of

    url = f"memory://paths-{uuid.uuid4().hex}.zarr" if remote else str(tmp_path / "p.zarr")
    make_store(url)
    path = store_path_of(zarr.open_group(url, mode="r"))
    assert resolve(path, "human", "regions").read().shape[0] == 4
    if not remote:
        assert path == url


class TestCreateRegions:
    def test_add_split_creates_regions_for_a_bare_dataset(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4, annotations=False)
        with pytest.raises(MissingAnnotationError, match="annotation_description"):
            add_split(store, SPECIES, "split", ["train", "val", "test", "train"], description="Holdout.")

        add_split(
            store,
            SPECIES,
            "split",
            ["train", "val", "test", "train"],
            description="Holdout.",
            annotation_description="Synthetic MPRA sequences.",
        )
        ds = resolve(store, SPECIES, "regions").dataset()
        assert ds.attrs["description"] == "Synthetic MPRA sequences."
        assert ann.split_variables(ds) == ["split"]
        assert "chromosome" not in ds


class TestReservedNames:
    """Variables can never shadow the axis identifiers."""

    @pytest.mark.parametrize(
        ("axis", "name"), [("tracks", "track"), ("tracks", "track_id"), ("regions", "region"), ("regions", "id")]
    )
    def test_axis_identifiers_are_rejected(self, tmp_path: Path, axis: str, name: str) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=4, track_ids=("a", "b"))
        before = resolve(store, SPECIES, "tracks").read()["track_id"].tolist()
        n = 4 if axis == "regions" else 2
        with pytest.raises(InvalidAnnotationError, match="identify the"):
            add_annotation_variable(
                store, SPECIES, axis, name, [f"x{i}" for i in range(n)], description="Shadow.", overwrite=True
            )
        assert resolve(store, SPECIES, "tracks").read()["track_id"].tolist() == before

    def test_frame_column_named_like_the_dimension_is_rejected(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_regions=2, track_ids=("a", "b"))
        frame = pd.DataFrame({"track_id": ["a", "b"], "track": ["b", "a"]})
        with pytest.raises(InvalidAnnotationError, match="identify the"):
            publish_frame(
                store, SPECIES, "tracks", frame, description="T.", variables={"track": "Shadow."}, produced_by="t"
            )
