"""Certificates reuse full dataset integrity only while the file state is unchanged."""

import json
import os
import shutil
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
import zarr

from regrex.data.storage import (
    annotation_storage,
    annotations,
    dataset_store,
    sequence_integrity,
    validation,
    validation_session,
)
from regrex.data.storage.annotation_access import add_split, set_annotation_variables
from regrex.data.storage.annotations import TRACKS, AnnotationVariable, InvalidAnnotationError
from regrex.data.storage.validation import VALIDATION_ATTR, finalize_dataset
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.test_validation_session import _module, _store


def _files(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("large_metadata", [False, True])
def test_finalized_dataset_reuses_all_integrity_checks_and_preserves_data(tmp_path, large_metadata):
    store = _store(tmp_path / "data.zarr")
    if large_metadata:
        zarr.open_group(store, mode="a")["human"].attrs["description"] = "x" * (1024 * 1024)
    fresh = _module(store)
    fresh.setup("train")
    certificate = finalize_dataset(store)
    if large_metadata:
        assert certificate.stat().st_size > 1024 * 1024
    version = json.loads(certificate.read_text())["id"]
    assert zarr.open_group(store).attrs[VALIDATION_ATTR]["id"] == version
    with (
        patch.object(sequence_integrity, "tqdm", side_effect=AssertionError("DNA progress created")),
        patch.object(annotations, "tqdm", side_effect=AssertionError("Annotation progress created")),
        patch.object(sequence_integrity, "_iter_stored_sequence_hashes", side_effect=AssertionError("DNA scanned")),
        patch.object(annotation_storage, "check_store_alignment", side_effect=AssertionError("Alignment checked")),
        patch.object(annotations, "validate", side_effect=AssertionError("Schema checked")),
        patch.object(annotations, "annotation_digest", side_effect=AssertionError("Annotation hashed")),
    ):
        module = _module(store)
        names, length = module.model_metadata()
        module.setup("train")
        assert module.validation_report.validation_source == "certificate"
        assert module.validation_report.statuses == ()
        assert {entry.axis for entry in module.validation_report.reused_annotations} == {"sequences", "tracks"}
        assert names == fresh.train_dataset.celltype_names
        assert length == fresh.input_length
        for split in ("train", "val"):
            actual = getattr(module, f"{split}_dataset")
            expected = getattr(fresh, f"{split}_dataset")
            pd.testing.assert_frame_equal(actual._sequences, expected._sequences)
            assert actual.indices == expected.indices
            assert actual.annotation_identity == expected.annotation_identity
            assert actual._sequences_ref.verified and actual._tracks_ref.verified
            torch.testing.assert_close(actual[0]["seq"], expected[0]["seq"])
            torch.testing.assert_close(actual[0]["target"], expected[0]["target"])
    assert json.loads(finalize_dataset(store).read_text())["id"] != version


def test_external_certificate_does_not_write_read_only_store(tmp_path):
    store = _store(tmp_path / "data.zarr")
    before = _files(store)
    certificate = finalize_dataset(store, certificate_path=tmp_path / "external.json", read_only=True)
    assert _files(store) == before
    with patch.object(annotation_storage, "_load_checked", side_effect=AssertionError("Integrity checked")):
        module = _module(store, validation_certificate=str(certificate))
        module.model_metadata()
        module.setup("train")
        assert module.validation_report.validation_source == "certificate"
    assert _files(store) == before


@pytest.mark.parametrize("external", [False, True])
def test_out_of_band_dna_write_invalidates_certificate(tmp_path, external):
    store = _store(tmp_path / "data.zarr")
    certificate = finalize_dataset(store, certificate_path=tmp_path / "proof.json", read_only=external)
    group = zarr.open_group(store, mode="a")["human"]
    group["seq"][0] = (np.asarray(group["seq"][0]) + 1) % NUM_BASES
    module = _module(store, validation_certificate=str(certificate))
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        module.setup("train")
    assert module.train_dataset is None and module.val_dataset is None


def test_supported_annotation_write_revokes_version(tmp_path):
    store = _store(tmp_path / "data.zarr")
    finalize_dataset(store)
    version = dict(zarr.open_group(store).attrs[VALIDATION_ATTR])
    add_split(str(store), "human", "other_fold", ["train", "train", "val", "test"], description="Another fold.")
    changed = zarr.open_group(store).attrs[VALIDATION_ATTR]
    assert changed["state"] == "mutable" and changed["id"] != version["id"]
    with patch.object(
        sequence_integrity, "_iter_stored_sequence_hashes", wraps=sequence_integrity._iter_stored_sequence_hashes
    ) as scan:
        _module(store).setup("train")
        assert scan.call_count == 1


@pytest.mark.parametrize("contents", ["not json", "{}", '{"state": null}', '{"state": []}'])
def test_invalid_certificate_falls_back_to_fresh_check(tmp_path, contents):
    store = _store(tmp_path / "data.zarr")
    certificate = store.with_name(store.name + ".validation.json")
    certificate.write_text(contents)
    with patch.object(
        sequence_integrity, "_iter_stored_sequence_hashes", wraps=sequence_integrity._iter_stored_sequence_hashes
    ) as scan:
        module = _module(store)
        module.setup("train")
        assert scan.call_count == 1
        assert module.validation_report.validation_source == "fresh"


def test_legacy_store_is_verified_once_per_run_not_once_per_stage(tmp_path):
    store = _store(tmp_path / "data.zarr")
    module = _module(store)
    with (
        patch.object(
            sequence_integrity, "_iter_stored_sequence_hashes", wraps=sequence_integrity._iter_stored_sequence_hashes
        ) as scan,
        patch.object(annotation_storage, "_load_checked", wraps=annotation_storage._load_checked) as checks,
    ):
        module.setup("fit")
        module.teardown("fit")
        module.setup("test")
        assert scan.call_count == 1
        assert checks.call_count == 2
        assert module.validation_report.validation_source == "run"
        assert module.validation_report.statuses == ()
        assert len(module.validation_report.reused_annotations) == 2
        module.setup("fit")
        assert scan.call_count == 2
        assert checks.call_count == 4


def test_changed_legacy_store_cannot_reuse_run_receipt(tmp_path):
    store = _store(tmp_path / "data.zarr")
    module = _module(store)
    module.setup("fit")
    seq = zarr.open_group(store)["human/seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        module.setup("test")


def test_uncertified_setup_walks_store_files_only_to_bracket_validation(tmp_path):
    store = _store(tmp_path / "data.zarr")
    module = _module(store)
    with patch.object(validation, "_file_fingerprint", wraps=validation._file_fingerprint) as walk:
        module.model_metadata()
        assert walk.call_count == 0
        module.setup("fit")
    assert walk.call_count == 2


def test_model_discovery_does_not_hash_dna(tmp_path):
    store = _store(tmp_path / "data.zarr")
    with patch.object(sequence_integrity, "_iter_stored_sequence_hashes", side_effect=AssertionError("DNA scanned")):
        names, length = _module(store).model_metadata()
    assert names and length == 12


@pytest.mark.parametrize("species", [("human",), ("human", "mouse")])
@pytest.mark.parametrize("verify", [False, True])
def test_model_discovery_honors_annotation_verification(tmp_path, species, verify):
    store = _store(tmp_path / "data.zarr", species)
    root = zarr.open_group(store, mode="a")
    expected = {}
    for name in species:
        entry = dataset_store.read_inventory(root).entry_for(name, "tracks")
        ids = root[f"{entry.path}/{TRACKS.dim}"]
        ids[0] = "changed-track"
        expected[name] = ids[:].tolist()
    module = _module(store, species, verify_annotations=verify)
    if verify:
        with pytest.raises(InvalidAnnotationError, match="digest"):
            module.model_metadata()
    else:
        with (
            patch.object(validation, "_file_fingerprint", side_effect=AssertionError("Certificate discovery")),
            patch.object(annotation_storage, "_load_checked", side_effect=AssertionError("Integrity verification")),
        ):
            names, length = module.model_metadata()
        assert names == (expected[species[0]] if len(species) == 1 else expected)
        assert length == 12


def test_failed_finalization_publishes_no_certificate(tmp_path):
    store = _store(tmp_path / "data.zarr")
    seq = zarr.open_group(store)["human/seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    with pytest.raises(InvalidAnnotationError):
        finalize_dataset(store)
    assert not store.with_name(store.name + ".validation.json").exists()
    assert zarr.open_group(store).attrs[VALIDATION_ATTR]["state"] == "mutable"


def test_unfingerprintable_store_never_reuses_run_receipt(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    monkeypatch.setattr(validation, "_file_fingerprint", lambda root: None)
    module = _module(store)
    module.setup("fit")
    seq = zarr.open_group(store)["human/seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        module.setup("test")
    assert module.test_dataset is None


def test_fingerprint_traversal_errors_are_not_silently_ignored(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")

    def walk(path, *, onerror=None):
        if onerror is not None:
            onerror(PermissionError("unreadable subtree"))
        return iter(())

    monkeypatch.setattr(validation.os, "walk", walk)
    with pytest.raises(PermissionError, match="unreadable subtree"):
        finalize_dataset(store)


def test_explicit_run_shares_verification_across_fits_but_not_next_run(tmp_path):
    module = _module(_store(tmp_path / "data.zarr"))
    with patch.object(
        sequence_integrity, "_iter_stored_sequence_hashes", wraps=sequence_integrity._iter_stored_sequence_hashes
    ) as scan:
        module.begin_validation_run()
        module.setup("fit")
        module.teardown("fit")
        module.setup("fit")
        assert scan.call_count == 1
        assert module.validation_report.validation_source == "run"
        module.end_validation_run()
        module.setup("fit")
        assert scan.call_count == 2


def test_certificate_can_cover_a_superset_of_selected_species(tmp_path):
    store = _store(tmp_path / "data.zarr", ("human", "mouse"))
    finalize_dataset(store)
    with patch.object(sequence_integrity, "_iter_stored_sequence_hashes", side_effect=AssertionError("DNA scanned")):
        module = _module(store, ("mouse",))
        module.setup("train")
    assert module.validation_report.validation_source == "certificate"


def test_copying_store_and_certificate_requires_fresh_verification(tmp_path):
    store = _store(tmp_path / "data.zarr")
    certificate = finalize_dataset(store)
    copied = tmp_path / "copy.zarr"
    shutil.copytree(store, copied)
    shutil.copy2(certificate, copied.with_name(copied.name + ".validation.json"))
    with patch.object(
        sequence_integrity, "_iter_stored_sequence_hashes", wraps=sequence_integrity._iter_stored_sequence_hashes
    ) as scan:
        module = _module(copied)
        module.setup("train")
        assert scan.call_count == 1
    assert module.validation_report.validation_source == "fresh"


def test_corrupt_tracks_cannot_be_hidden_by_certificate(tmp_path):
    store = _store(tmp_path / "data.zarr")
    finalize_dataset(store)
    root = zarr.open_group(store)
    entry = dataset_store.read_inventory(root).entry_for("human", "tracks")
    root[f"{entry.path}/{TRACKS.dim}"][0] = "changed-track"
    with pytest.raises(InvalidAnnotationError, match="digest"):
        _module(store).setup("train")


@pytest.mark.parametrize("read_only", [False, True])
def test_certificate_cannot_be_written_inside_store(tmp_path, read_only):
    store = _store(tmp_path / "data.zarr")
    before = _files(store)
    with pytest.raises(ValueError, match="outside"):
        finalize_dataset(store, certificate_path=store / "certificate.json", read_only=read_only)
    assert _files(store) == before


@pytest.mark.parametrize("change", ["id", "role", "shape", "validator"])
def test_changed_certified_integrity_is_never_reused(tmp_path, change):
    store = _store(tmp_path / "data.zarr")
    certificate = finalize_dataset(store)
    root = zarr.open_group(store)
    if change == "id":
        root["human/id"][0] = "changed-id"
    elif change == "role":
        entry = dataset_store.read_inventory(root).entry_for("human", "sequences")
        root[f"{entry.path}/split"].attrs["role"] = "not-a-role"
    elif change == "shape":
        root["human/target"].resize((4, 2, 3))
    else:
        payload = json.loads(certificate.read_text())
        payload["state"]["validator"] = validation.VALIDATOR_VERSION + 1
        certificate.write_text(json.dumps(payload))
    with patch.object(annotation_storage, "_load_checked", wraps=annotation_storage._load_checked) as checks:
        module = _module(store)
        if change == "validator":
            module.setup("train")
            assert module.validation_report.validation_source == "fresh"
        else:
            with pytest.raises(InvalidAnnotationError):
                module.setup("train")
            assert module.train_dataset is None and module.val_dataset is None
        assert checks.call_count > 0


def test_certified_dataset_still_checks_requested_split(tmp_path):
    store = _store(tmp_path / "data.zarr")
    finalize_dataset(store)
    module = _module(store)
    module.split_config = {"method": "annotation", "column": "missing_split"}
    with pytest.raises(ValueError, match="missing_split"):
        module.setup("train")
    assert module.train_dataset is None and module.val_dataset is None


def test_reused_annotation_read_failure_is_not_hidden(tmp_path, monkeypatch):
    store = _store(tmp_path / "data.zarr")
    finalize_dataset(store)
    module = _module(store)

    def fail(*args, **kwargs):
        raise OSError("annotation read failed")

    monkeypatch.setattr(annotation_storage, "_read_annotation", fail)
    with pytest.raises(OSError, match="annotation read failed"):
        module.setup("train")
    assert module.train_dataset is None and module.val_dataset is None
    assert not module.validation_report.completed


def test_certified_annotation_decoding_preserves_values_dtypes_and_metadata(tmp_path):
    store = _store(tmp_path / "data.zarr")
    values = {
        "note": np.array(["", "\u03b1", "two", "three"], dtype=object),
        "score": np.array([0.0, np.nan, 2.0, 3.0], dtype=np.float32),
        "count": np.array([0, 1, 2, 3], dtype=np.int16),
        "flag": np.array([True, False, False, True]),
    }
    set_annotation_variables(
        store,
        "human",
        "sequences",
        {name: AnnotationVariable(array, description=name) for name, array in values.items()},
        produced_by="test",
    )
    expected = annotation_storage.resolve(store, "human", "sequences").dataset()
    finalize_dataset(store)
    module = _module(store)
    with patch.object(annotations, "validate", side_effect=AssertionError("Schema checked")):
        module.setup("train")
    xr.testing.assert_identical(module.train_dataset._sequences_ref.dataset(), expected)


def _bump_ctime(store):
    """Change every file's ctime and nothing else, as Lustre does seconds after a write."""
    before = validation._file_fingerprint(dataset_store.open_store(store))
    for _attempt in range(2):
        for path in store.rglob("*"):
            if path.is_file():
                os.chmod(path, path.stat().st_mode)
        after = validation._file_fingerprint(dataset_store.open_store(store))
        if after["identity"] != before["identity"]:
            break
        time.sleep(1.1)  # filesystems with whole-second ctime
    assert after["contents"] == before["contents"]
    assert after["identity"] != before["identity"]


def _during_validation(action):
    """Patch annotation resolution so `action` runs while validation is in progress."""
    resolve = validation_session.ValidationSession.resolve

    def wrapped(self, *args, **kwargs):
        result = resolve(self, *args, **kwargs)
        action()
        return result

    return patch.object(validation_session.ValidationSession, "resolve", wrapped)


def test_ctime_only_change_during_validation_is_not_a_writer(tmp_path):
    store = _store(tmp_path / "data.zarr")
    module = _module(store)
    with _during_validation(lambda: _bump_ctime(store)):
        module.setup("fit")
    assert module.train_dataset is not None


def test_ctime_only_change_during_finalization_still_certifies(tmp_path):
    store = _store(tmp_path / "data.zarr")
    with _during_validation(lambda: _bump_ctime(store)):
        certificate = finalize_dataset(store)
    module = _module(store)
    module.setup("fit")
    assert certificate.is_file()
    assert module.validation_report.validation_source == "certificate"


def test_rewritten_chunk_during_validation_is_still_detected(tmp_path):
    """Rewriting a chunk with identical bytes changes only its mtime, which only the fingerprint sees."""
    store = _store(tmp_path / "data.zarr")
    seq = zarr.open_group(store, mode="a")["human/seq"]
    before = validation._file_fingerprint(dataset_store.open_store(store))

    def rewrite():
        time.sleep(1.1)  # a new mtime also on filesystems with whole-second timestamps
        seq[0] = np.asarray(seq[0])

    module = _module(store)
    with _during_validation(rewrite), pytest.raises(ValueError, match="Dataset changed during validation"):
        module.setup("fit")
    assert validation._file_fingerprint(dataset_store.open_store(store))["contents"] != before["contents"]
