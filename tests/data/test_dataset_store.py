"""Tests for store inventory primitives, annotation resolution and publication."""

from __future__ import annotations

import dataclasses
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr
import zarr.core.attributes as zattrs

from regrex.data.storage import annotation_storage, dataset_store, sequence_integrity, store_arrays
from regrex.data.storage import annotations as ann
from regrex.data.storage.annotation_access import (
    add_annotation_variable,
    add_split,
    publish_frame,
    set_annotation_variables,
    set_annotation_variables_many,
)
from regrex.data.storage.annotation_storage import check_entry, resolve
from regrex.data.storage.annotations import (
    PROVENANCE_ATTR,
    AnnotationVariable,
    InvalidAnnotationError,
    MissingAnnotationError,
    VariableInfo,
)
from regrex.data.storage.dataset_store import (
    DATASET_SCHEMA_VERSION,
    INVENTORY_ATTR,
    SCHEMA_VERSION_ATTR,
    UnsupportedDatasetError,
    read_inventory,
    stamp_schema_version,
)
from tests.data.store_helpers import make_store

SPECIES = "human"


def _memory_url() -> str:
    """A fresh, isolated ``memory://`` store URL."""
    return f"memory://regrex-test-{uuid.uuid4().hex}"


class TestResolve:
    def test_verified_returns_content_and_verified_true(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        ref = resolve(store, SPECIES, "sequences", verify=True)
        assert ref.verified is True
        assert ref.read()["id"].tolist() == [f"{SPECIES}_{i}" for i in range(4)]

    def test_unverified_is_presence_only_and_identity_matches(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        verified = resolve(store, SPECIES, "sequences", verify=True)
        unverified = resolve(store, SPECIES, "sequences", verify=False)
        assert unverified.verified is False
        identity = unverified.identity()
        assert identity["verified"] is False
        assert identity["sha256"] == verified.entry.sha256

    def test_unregistered_species_raises_missing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        with pytest.raises(MissingAnnotationError):
            resolve(store, "mouse", "sequences")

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
            resolve(store, SPECIES, "sequences")

    def test_registered_path_deleted_raises_missing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        del root[entry.path]
        with pytest.raises(MissingAnnotationError):
            resolve(store, SPECIES, "sequences")

    def test_missing_schema_version_raises_unsupported(self, tmp_path: Path) -> None:
        store = tmp_path / "ds"
        zarr.open_group(str(store), mode="a")
        with pytest.raises(UnsupportedDatasetError, match="convert_parquet_annotations"):
            resolve(store, SPECIES, "sequences")

    def test_schema_version_one_raises_unsupported(self, tmp_path: Path) -> None:
        store = tmp_path / "ds"
        root = zarr.open_group(str(store), mode="a")
        root.attrs[SCHEMA_VERSION_ATTR] = 1
        with pytest.raises(UnsupportedDatasetError, match="convert_parquet_annotations"):
            resolve(store, SPECIES, "sequences")

    def test_pre_release_regions_axis_raises_unsupported(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        stale = {**entry.to_dict(), "axis": "regions"}
        root.attrs[INVENTORY_ATTR] = {"entries": [stale]}

        root = zarr.open_group(str(store), mode="r")
        with pytest.raises(UnsupportedDatasetError, match="annotations/regions"):
            read_inventory(root)
        with pytest.raises(UnsupportedDatasetError, match="annotations/regions"):
            resolve(store, SPECIES, "sequences")


class TestCheckEntry:
    @pytest.mark.parametrize("initial_role", [None, "split"])
    def test_tampered_role_is_invalid(self, tmp_path: Path, initial_role: str | None) -> None:
        frame = pd.DataFrame({"id": ["a", "b", "c"], "candidate": ["train", "val", "test"]})
        info = ann.split_info("Candidate assignment.") if initial_role else "Candidate assignment."
        store = make_store(tmp_path / "ds", n_sequences=3, sequences=frame, variables={"candidate": info})
        entry = resolve(store, "human", "sequences").entry
        root = zarr.open_group(store, mode="a")
        attrs = root[entry.path]["candidate"].attrs
        if initial_role:
            del attrs["role"]
        else:
            attrs["role"] = "split"
        with pytest.raises(InvalidAnnotationError, match="content changed"):
            resolve(store, "human", "sequences")

    def test_ok(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        assert check_entry(root, entry).state == "ok"

    def test_tampered_value_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        root[entry.path]["start"][0] = 999_999
        assert check_entry(root, entry).state == "invalid"

    def test_registered_n_rows_mismatch_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="a")
        inventory = read_inventory(root)
        entry = inventory.entry_for(SPECIES, "sequences")
        assert entry is not None
        tampered = inventory.with_entry(dataclasses.replace(entry, n_rows=999))
        root.attrs[INVENTORY_ATTR] = tampered.to_dict()

        root = zarr.open_group(str(store), mode="r")
        bad_entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert bad_entry is not None
        status = check_entry(root, bad_entry)
        assert status.state == "invalid"
        assert "999" in status.detail

    def test_tracks_count_mismatching_target_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4, output_bins=2, track_ids=("t0", "t1"))
        root = zarr.open_group(str(store), mode="a")
        # Simulate drift: the dataset's tracks grew without re-registering the tracks annotation.
        root[SPECIES].create_array("target", data=np.zeros((4, 2, 3), dtype=np.float32), overwrite=True)
        entry = read_inventory(root).entry_for(SPECIES, "tracks")
        assert entry is not None
        status = check_entry(root, entry)
        assert status.state == "invalid"
        assert "tracks" in status.detail.lower()

    def test_misaligned_sequence_ids_is_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        root = zarr.open_group(str(store), mode="a")
        id_array = root[SPECIES]["id"]
        values = np.asarray(id_array[:])
        values[0] = "different_id"
        id_array[:] = values
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        status = check_entry(root, entry)
        assert status.state == "invalid"

    def test_os_error_during_read_propagates(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=2)
        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None

        def raise_os_error(*args: object, **kwargs: object) -> None:
            raise OSError("boom")

        monkeypatch.setattr(annotation_storage, "_read_annotation", raise_os_error)
        with pytest.raises(OSError, match="boom"):
            check_entry(root, entry)


class TestSequenceDuplicateContract:
    """Generated hashes make duplicate handling independent of callers and builders."""

    @staticmethod
    def _duplicate_store(tmp_path: Path) -> tuple[str, list[str]]:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(store, mode="a")
        seq = root[SPECIES]["seq"]
        seq[1] = seq[0]
        ids = [f"{SPECIES}_{i}" for i in range(3)]
        return store, ids

    @staticmethod
    def _frame(ids: list[str], *, same_coordinate: bool = False) -> pd.DataFrame:
        starts = [0, 0 if same_coordinate else 100, 200]
        return pd.DataFrame(
            {"id": ids, "chromosome": ["chr1"] * 3, "start": starts, "end": [start + 8 for start in starts]}
        )

    def test_auto_allows_identical_short_dna_at_distinct_genomic_loci(self, tmp_path: Path) -> None:
        store, ids = self._duplicate_store(tmp_path)
        publish_frame(store, SPECIES, "sequences", self._frame(ids), description="Genomic windows.", produced_by="test")
        ds = resolve(store, SPECIES, "sequences").dataset()
        assert ds.attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR] == "auto"
        assert (
            ds[sequence_integrity.SEQUENCE_HASH_VARIABLE].values[0]
            == ds[sequence_integrity.SEQUENCE_HASH_VARIABLE].values[1]
        )

    def test_auto_rejects_coordinate_free_duplicate_with_conflicting_ids(self, tmp_path: Path) -> None:
        store, ids = self._duplicate_store(tmp_path)
        with pytest.raises(InvalidAnnotationError, match=rf"{ids[0]!r}.*{ids[1]!r}"):
            publish_frame(
                store,
                SPECIES,
                "sequences",
                pd.DataFrame({"id": ids}),
                description="Synthetic constructs.",
                produced_by="test",
            )

    def test_auto_rejects_duplicate_at_the_same_genomic_coordinate(self, tmp_path: Path) -> None:
        store, ids = self._duplicate_store(tmp_path)
        with pytest.raises(InvalidAnnotationError, match=rf"{ids[0]!r}.*{ids[1]!r}.*same genomic coordinate"):
            publish_frame(
                store,
                SPECIES,
                "sequences",
                self._frame(ids, same_coordinate=True),
                description="Windows.",
                produced_by="test",
            )

    def test_allow_and_reject_override_auto(self, tmp_path: Path) -> None:
        store, ids = self._duplicate_store(tmp_path)
        frame = pd.DataFrame({"id": ids})
        publish_frame(
            store,
            SPECIES,
            "sequences",
            frame,
            description="Replicated MPRA constructs.",
            produced_by="test",
            duplicate_sequence_policy="allow",
        )
        assert (
            resolve(store, SPECIES, "sequences").dataset().attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR]
            == "allow"
        )
        with pytest.raises(InvalidAnnotationError, match="policy='reject'"):
            publish_frame(
                store,
                SPECIES,
                "sequences",
                self._frame(ids),
                description="Genomic windows.",
                produced_by="test",
                duplicate_sequence_policy="reject",
            )

    def test_full_verification_recomputes_hashes_and_requires_migration_for_missing_hashes(
        self, tmp_path: Path
    ) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(store, mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        hashes = root[entry.path][sequence_integrity.SEQUENCE_HASH_VARIABLE]
        hashes[0] = "0" * 64
        with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
            resolve(store, SPECIES, "sequences")

        del root[entry.path][sequence_integrity.SEQUENCE_HASH_VARIABLE]
        with pytest.raises(InvalidAnnotationError, match="Republish the sequences annotation"):
            resolve(store, SPECIES, "sequences")

    def test_full_verification_rejects_external_policy_weakening(self, tmp_path: Path) -> None:
        store, ids = self._duplicate_store(tmp_path)
        publish_frame(
            store,
            SPECIES,
            "sequences",
            self._frame(ids),
            description="Genomic windows.",
            produced_by="test",
        )
        root = zarr.open_group(store, mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        root[entry.path].attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR] = "allow"
        with pytest.raises(InvalidAnnotationError, match="content changed since registration"):
            resolve(store, SPECIES, "sequences")

    def test_annotation_updates_keep_generated_hashes_and_policy(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        before = resolve(store, SPECIES, "sequences").dataset()
        before_hashes = before[sequence_integrity.SEQUENCE_HASH_VARIABLE].values.copy()
        add_split(store, SPECIES, "split", ["train", "val", "test"], description="Test split.")
        after = resolve(store, SPECIES, "sequences").dataset()
        np.testing.assert_array_equal(after[sequence_integrity.SEQUENCE_HASH_VARIABLE].values, before_hashes)
        assert after.attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR] == "auto"

    def test_public_writers_reject_caller_supplied_sequence_hashes(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        ids = [f"{SPECIES}_{i}" for i in range(3)]
        with pytest.raises(InvalidAnnotationError, match="derived from stored seq"):
            publish_frame(
                store,
                SPECIES,
                "sequences",
                pd.DataFrame({"id": ids, sequence_integrity.SEQUENCE_HASH_VARIABLE: ["0" * 64] * 3}),
                description="Invalid hashes.",
                variables={sequence_integrity.SEQUENCE_HASH_VARIABLE: "Caller hash."},
                produced_by="test",
            )
        with pytest.raises(InvalidAnnotationError, match="derived from stored seq"):
            add_annotation_variable(
                store,
                SPECIES,
                "sequences",
                sequence_integrity.SEQUENCE_HASH_VARIABLE,
                ["0" * 64] * 3,
                description="Caller hash.",
                overwrite=True,
            )

    def test_invalid_external_policy_metadata_raises_annotation_error(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(store, mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        root[entry.path].attrs[sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR] = ["auto"]
        with pytest.raises(InvalidAnnotationError, match="must be one of"):
            resolve(store, SPECIES, "sequences")


class TestReadInventory:
    def test_duplicate_species_axis_entries_raises_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="a")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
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
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        before = resolve(store, SPECIES, "sequences", verify=True).read()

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
            publish_frame(store, SPECIES, "sequences", new_frame, description="Test sequences.", produced_by="test")
        monkeypatch.undo()

        # The previous generation is still authoritative.
        after_failure = resolve(store, SPECIES, "sequences", verify=True).read()
        pd.testing.assert_frame_equal(after_failure, before)

        # A retry succeeds, and the orphaned generation from the failed attempt is gone.
        publish_frame(store, SPECIES, "sequences", new_frame, description="Test sequences.", produced_by="test")
        after_retry = resolve(store, SPECIES, "sequences", verify=True).read()
        assert after_retry["chromosome"].tolist() == ["chrX"] * len(before)

        root = zarr.open_group(str(store), mode="r")
        entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert entry is not None
        axis_group = root[SPECIES]["annotations"]["sequences"]
        assert list(axis_group.group_keys()) == [entry.path.rsplit("/", 1)[-1]]

    def test_successful_replacement_deletes_superseded_generation(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        root = zarr.open_group(str(store), mode="r")
        first_entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert first_entry is not None

        new_frame = pd.DataFrame(
            {
                "id": [f"{SPECIES}_{i}" for i in range(3)],
                "chromosome": ["chrY"] * 3,
                "start": [0, 1, 2],
                "end": [1, 2, 3],
            }
        )
        publish_frame(store, SPECIES, "sequences", new_frame, description="Test sequences.", produced_by="test")

        root = zarr.open_group(str(store), mode="r")
        second_entry = read_inventory(root).entry_for(SPECIES, "sequences")
        assert second_entry is not None
        assert second_entry.path != first_entry.path

        axis_group = root[SPECIES]["annotations"]["sequences"]
        assert list(axis_group.group_keys()) == [second_entry.path.rsplit("/", 1)[-1]]

    def test_provenance_must_be_json_serializable(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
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
                "sequences",
                frame,
                description="Test sequences.",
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
            "sequences",
            frame,
            description="Test sequences.",
            variables={"score": VariableInfo("Test score.", attrs={"unit": "au", "note": "orig"})},
            produced_by="setup",
            provenance={"source": "setup"},
        )

    def test_adding_new_variable_keeps_existing_variables_attrs_and_provenance(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        self._publish_base(store)

        add_split(store, SPECIES, "split", ["train", "val", "test"], description="Holdout.", produced_by="splitter")

        ds = resolve(store, SPECIES, "sequences").dataset()
        assert ds["score"].values.tolist() == [1.0, 2.0, 3.0]
        assert ds["score"].attrs["unit"] == "au"
        assert ds["score"].attrs["note"] == "orig"
        assert ds.attrs[PROVENANCE_ATTR] == {"source": "setup"}
        assert ds["split"].values.tolist() == ["train", "val", "test"]

    def test_existing_name_without_overwrite_raises_invalid(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        with pytest.raises(InvalidAnnotationError, match="overwrite=True"):
            add_annotation_variable(
                store, SPECIES, "sequences", "chromosome", ["chrX"] * 4, description="Chromosome.", role="coordinate"
            )

    def test_overwrite_replaces_values_and_attrs(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        self._publish_base(store)

        set_annotation_variables(
            store,
            SPECIES,
            "sequences",
            {"score": AnnotationVariable([9.0, 9.0, 9.0], "Rescaled score.", attrs={"unit": "normalized"})},
            produced_by="rescaler",
            overwrite=True,
        )

        ds = resolve(store, SPECIES, "sequences").dataset()
        assert ds["score"].values.tolist() == [9.0, 9.0, 9.0]
        assert ds["score"].attrs["unit"] == "normalized"
        assert ds["score"].attrs["produced_by"] == "rescaler"
        assert ds["score"].attrs["description"] == "Rescaled score."
        assert "note" not in ds["score"].attrs

    def test_multiple_split_columns_coexist(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        add_split(store, SPECIES, "split", ["train", "val", "test", "train"], description="Holdout.")
        add_split(store, SPECIES, "fold_0", ["train", "train", "val", "test"], description="Fold 0.")

        ds = resolve(store, SPECIES, "sequences").dataset()
        assert ds["split"].values.tolist() == ["train", "val", "test", "train"]
        assert ds["fold_0"].values.tolist() == ["train", "train", "val", "test"]
        assert ann.split_variables(ds) == ["fold_0", "split"]

    def test_add_split_rejects_unknown_values_before_writing(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        before = read_inventory(zarr.open_group(store, mode="r"))
        with pytest.raises(InvalidAnnotationError, match="unknown split value"):
            add_split(store, SPECIES, "fold_0", ["train", "valid", "test", "train"], description="Fold 0.")
        assert read_inventory(zarr.open_group(store, mode="r")) == before

    def test_indexed_series_is_aligned_to_sequence_ids(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        values = pd.Series(
            ["test", "val", "train", "train"],
            index=["human_3", "human_2", "human_1", "human_0"],
        )

        add_split(store, SPECIES, "fold_0", values, description="ID-indexed holdout.")

        stored = resolve(store, SPECIES, "sequences").read()
        assert stored["fold_0"].tolist() == ["train", "train", "val", "test"]

    @pytest.mark.parametrize(
        ("index", "message"),
        [
            (["human_0", "human_0", "human_2", "human_3"], "duplicate ID label"),
            (["human_0", "human_1", "human_2", "other"], "missing label.*extra label"),
        ],
    )
    def test_indexed_series_requires_exact_unique_ids(self, tmp_path: Path, index: list[str], message: str) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        values = pd.Series(["train", "train", "val", "test"], index=index)

        with pytest.raises(InvalidAnnotationError, match=message):
            add_split(store, SPECIES, "fold_0", values, description="ID-indexed holdout.")

    def test_default_range_index_remains_positional(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        add_split(
            store,
            SPECIES,
            "fold_0",
            pd.Series(["train", "val", "test", "train"]),
            description="Positional holdout.",
        )
        assert resolve(store, SPECIES, "sequences").read()["fold_0"].tolist() == ["train", "val", "test", "train"]

    def test_add_variable_requires_description(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        with pytest.raises(InvalidAnnotationError, match="every variable needs"):
            add_annotation_variable(store, SPECIES, "sequences", "gc", [0.1, 0.2, 0.3, 0.4], description=" ")


class TestMemoryBackend:
    def test_publish_and_resolve_round_trip(self) -> None:
        store = _memory_url()
        make_store(store, species=SPECIES, n_sequences=3)
        ref = resolve(store, SPECIES, "sequences", verify=True)
        assert ref.verified is True
        assert ref.read()["id"].tolist() == [f"{SPECIES}_{i}" for i in range(3)]


@pytest.mark.parametrize("array", ["seq", "target"])
def test_sequences_must_match_seq_and_target_row_counts(tmp_path, array):
    store = make_store(tmp_path / "s.zarr", n_sequences=4)
    group = zarr.open_group(store, mode="a")["human"]
    shape = group[array].shape
    group.create_array(array, shape=(shape[0] + 1, *shape[1:]), dtype=group[array].dtype, overwrite=True)
    root = zarr.open_group(store, mode="r")
    entry = read_inventory(root).entry_for("human", "sequences")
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
    from regrex.data.storage.dataset_store import store_path_of

    url = f"memory://paths-{uuid.uuid4().hex}.zarr" if remote else str(tmp_path / "p.zarr")
    make_store(url)
    path = store_path_of(zarr.open_group(url, mode="r"))
    assert resolve(path, "human", "sequences").read().shape[0] == 4
    if not remote:
        assert path == url


class TestCreateSequences:
    def test_add_split_creates_sequences_for_a_bare_dataset(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4, annotations=False)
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
        ds = resolve(store, SPECIES, "sequences").dataset()
        assert ds.attrs["description"] == "Synthetic MPRA sequences."
        assert ann.split_variables(ds) == ["split"]
        assert "chromosome" not in ds


class TestReservedNames:
    """Variables can never shadow the axis identifiers."""

    @pytest.mark.parametrize(
        ("axis", "name"), [("tracks", "track"), ("tracks", "track_id"), ("sequences", "sequence"), ("sequences", "id")]
    )
    def test_axis_identifiers_are_rejected(self, tmp_path: Path, axis: str, name: str) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4, track_ids=("a", "b"))
        before = resolve(store, SPECIES, "tracks").read()["track_id"].tolist()
        n = 4 if axis == "sequences" else 2
        with pytest.raises(InvalidAnnotationError, match="identify the"):
            add_annotation_variable(
                store, SPECIES, axis, name, [f"x{i}" for i in range(n)], description="Shadow.", overwrite=True
            )
        assert resolve(store, SPECIES, "tracks").read()["track_id"].tolist() == before

    def test_frame_column_named_like_the_dimension_is_rejected(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=2, track_ids=("a", "b"))
        frame = pd.DataFrame({"track_id": ["a", "b"], "track": ["b", "a"]})
        with pytest.raises(InvalidAnnotationError, match="identify the"):
            publish_frame(
                store, SPECIES, "tracks", frame, description="T.", variables={"track": "Shadow."}, produced_by="t"
            )


class TestTrackOrder:
    """Replacing tracks cannot silently move labels relative to the ``target`` channels."""

    def test_reordered_track_ids_are_rejected(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=2, track_ids=("a", "b"))
        before = read_inventory(zarr.open_group(store, mode="r")).entry_for(SPECIES, "tracks")
        with pytest.raises(InvalidAnnotationError, match="track_id order at position 0"):
            publish_frame(
                store, SPECIES, "tracks", pd.DataFrame({"track_id": ["b", "a"]}), description="T.", produced_by="t"
            )
        assert read_inventory(zarr.open_group(store, mode="r")).entry_for(SPECIES, "tracks") == before
        assert resolve(store, SPECIES, "tracks").read()["track_id"].tolist() == ["a", "b"]

    def test_same_order_replacement_is_allowed(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=2, track_ids=("a", "b"))
        frame = pd.DataFrame({"track_id": ["a", "b"], "assay": ["ATAC", "RNA"]})
        publish_frame(store, SPECIES, "tracks", frame, description="T.", variables={"assay": "Assay."}, produced_by="t")
        assert resolve(store, SPECIES, "tracks").read()["assay"].tolist() == ["ATAC", "RNA"]

    def test_relabel_tracks_allows_a_new_order(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=2, track_ids=("a", "b"))
        publish_frame(
            store,
            SPECIES,
            "tracks",
            pd.DataFrame({"track_id": ["b", "a"]}),
            description="T.",
            produced_by="t",
            relabel_tracks=True,
        )
        assert resolve(store, SPECIES, "tracks").read()["track_id"].tolist() == ["b", "a"]


class TestSetAnnotationVariablesMany:
    """Several annotations gain variables in one publication, or none does."""

    def test_invalid_update_leaves_every_annotation_unchanged(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species="human", n_sequences=2)
        make_store(store, species="mouse", n_sequences=2)
        add_annotation_variable(store, "mouse", "sequences", "gc", [0.1, 0.2], description="GC.")
        before = read_inventory(zarr.open_group(store, mode="r"))
        with pytest.raises(InvalidAnnotationError, match="already has variable"):
            set_annotation_variables_many(
                store,
                {
                    ("human", "sequences"): {"gc": AnnotationVariable([0.3, 0.4], description="GC.")},
                    ("mouse", "sequences"): {"gc": AnnotationVariable([0.3, 0.4], description="GC.")},
                },
                produced_by="t",
            )
        assert read_inventory(zarr.open_group(store, mode="r")) == before

    def test_updates_every_annotation(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species="human", n_sequences=2)
        make_store(store, species="mouse", n_sequences=2)
        set_annotation_variables_many(
            store,
            {
                (name, "sequences"): {"gc": AnnotationVariable([0.3, 0.4], description="GC.")}
                for name in ("human", "mouse")
            },
            produced_by="t",
        )
        for name in ("human", "mouse"):
            assert resolve(store, name, "sequences").read()["gc"].tolist() == [0.3, 0.4]


class TestStoredRoundTrip:
    """Stored annotations read back exactly; storage layout does not affect the digest."""

    def test_digest_unchanged_by_rechunking(self, tmp_path: Path) -> None:
        frame = pd.DataFrame(
            {"id": [f"r{i}" for i in range(6)], "chromosome": ["chr1"] * 6, "start": range(6), "end": range(1, 7)}
        )
        ds = ann.from_frame(frame, ann.SEQUENCES, label="t", description="Test sequences.")
        digests = []
        for name, chunk in (("a", 2), ("b", 3)):
            store = str(tmp_path / f"{name}.zarr")
            ds.to_zarr(
                store,
                group="gen",
                mode="w-",
                consolidated=False,
                zarr_format=3,
                encoding={str(v): {"chunks": (chunk,)} for v in ds.variables},
            )
            stored = annotation_storage._read_annotation(store, "gen", ann.SEQUENCES, label=name)
            digests.append(ann.annotation_digest(stored, ann.SEQUENCES))
        assert digests[0] == digests[1]

    def test_preserves_zero_empty_string_and_nan(self, tmp_path: Path) -> None:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=3)
        frame = pd.DataFrame(
            {
                "id": [f"{SPECIES}_{i}" for i in range(3)],
                "chromosome": ["chr1", "chr2", "chr3"],
                "start": [0, 0, 0],
                "end": [1, 1, 1],
                "note": ["", "present", ""],
                "score": [1.0, np.nan, 3.0],
            }
        )
        publish_frame(
            store,
            SPECIES,
            "sequences",
            frame,
            description="T.",
            variables={"note": "Optional note.", "score": "S."},
            produced_by="t",
        )
        stored = resolve(store, SPECIES, "sequences").read()
        assert stored["start"].tolist() == [0, 0, 0]
        assert stored["note"].tolist() == ["", "present", ""]
        assert np.isnan(stored["score"][1]) and stored["score"][[0, 2]].tolist() == [1.0, 3.0]


class TestDevelopmentLayoutRejection:
    """A leftover 'annotations/regions' group is rejected the same way by every entry point."""

    @staticmethod
    def _store(tmp_path: Path) -> str:
        store = make_store(tmp_path / "ds", species=SPECIES, n_sequences=4)
        zarr.open_group(store, mode="a")[SPECIES].require_group("annotations").require_group("regions")
        return store

    def test_survey_read_write_and_training_all_reject(self, tmp_path: Path) -> None:
        from regrex.data.loading.zarr_dataset import SingleSpecieDataset
        from regrex.data.storage.annotation_access import add_split
        from regrex.data.storage.dataset import open_dataset

        store = self._store(tmp_path)
        before = zarr.open_group(store, mode="r").attrs.asdict()
        entry_points = {
            "survey": lambda: open_dataset(store),
            "read": lambda: resolve(store, SPECIES, "sequences"),
            "write": lambda: add_split(store, SPECIES, "fold_0", ["train", "val", "test", "train"], description="F."),
            "training": lambda: SingleSpecieDataset(
                zarr_root=store, split="train", species=SPECIES, split_config={"method": "chromosome"}
            ),
        }
        for call in entry_points.values():
            with pytest.raises(UnsupportedDatasetError, match="rebuild the dataset"):
                call()
        assert zarr.open_group(store, mode="r").attrs.asdict() == before  # nothing was written

    def test_message_does_not_recommend_the_converter(self, tmp_path: Path) -> None:
        with pytest.raises(UnsupportedDatasetError) as excinfo:
            resolve(self._store(tmp_path), SPECIES, "sequences")
        assert "convert" not in str(excinfo.value)


@pytest.mark.parametrize("entry_point", ["survey", "read", "write", "publish", "stamp", "training"])
def test_zarr_v2_rejected_without_modification(tmp_path: Path, entry_point: str) -> None:
    from regrex.data.loading.zarr_dataset import SingleSpecieDataset
    from regrex.data.storage.dataset import open_dataset

    store = tmp_path / "format2"
    root = zarr.open_group(str(store), mode="w", zarr_format=2)
    root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION
    before = {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()}
    calls = {
        "survey": lambda: open_dataset(store),
        "read": lambda: resolve(store, SPECIES, "sequences"),
        "write": lambda: add_split(store, SPECIES, "split", ["train"], description="Split."),
        "publish": lambda: publish_frame(
            store, SPECIES, "sequences", pd.DataFrame({"id": ["a"]}), description="Sequences.", produced_by="test"
        ),
        "stamp": lambda: stamp_schema_version(root),
        "training": lambda: SingleSpecieDataset(
            zarr_root=store, split="train", species=SPECIES, split_config={"method": "annotation"}
        ),
    }
    with pytest.raises(UnsupportedDatasetError, match="Zarr format 3; found format 2"):
        calls[entry_point]()
    assert {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()} == before


def test_write_species_arrays_creates_a_stamped_species_group(tmp_path: Path) -> None:
    store = tmp_path / "written.zarr"
    seq = np.array([[0, 1, 2, 3], [4, -1, 0, 0]], dtype=np.int64)
    target = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    extra = np.zeros((2, 1, 2), dtype=np.int16)

    store_arrays.write_species_arrays(
        store, "human", seq=seq, targets={"target": target, "target__x": extra}, ids=["a", "b"]
    )

    group = zarr.open_group(str(store), mode="r")["human"]
    assert (
        dataset_store.read_schema_version(zarr.open_group(str(store), mode="r")) == dataset_store.DATASET_SCHEMA_VERSION
    )
    assert group["seq"].dtype == np.int8
    np.testing.assert_array_equal(group["seq"][:], seq)
    np.testing.assert_array_equal(group["target"][:], target)
    assert group["target__x"].dtype == np.int16
    assert group["id"][:].tolist() == ["a", "b"]
    assert store_arrays.target_array_names(group) == ("target", "target__x")


def test_write_species_arrays_refuses_an_existing_species(tmp_path: Path) -> None:
    store = make_store(tmp_path / "data.zarr", species="human")
    before = zarr.open_group(store, mode="r")["human"]["seq"][:]

    with pytest.raises(ValueError, match=r"\[human\] species group already exists"):
        store_arrays.write_species_arrays(
            store, "human", seq=np.zeros((1, 3), dtype=np.int8), targets={"target": np.zeros((1, 1, 1))}, ids=["x"]
        )
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["human"]["seq"][:], before)


def test_write_species_arrays_validates_primary_target_before_secondary(tmp_path: Path) -> None:
    store = tmp_path / "invalid.zarr"
    with pytest.raises(ValueError, match=r"target 'target' has shape"):
        store_arrays.write_species_arrays(
            store,
            "human",
            seq=np.zeros((2, 3), dtype=np.int8),
            ids=["a", "b"],
            targets={"target__extra": np.zeros((2, 1, 4)), "target": np.zeros((2, 4))},
        )
    assert not store.exists()
