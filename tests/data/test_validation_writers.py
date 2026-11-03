"""Writer invalidation precedes mutations, but not rejected/no-op operations."""

import importlib.util
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import zarr

from regrex.data.preparation import tfr_to_zarr
from regrex.data.storage.dataset_store import (
    DATASET_SCHEMA_VERSION,
    SCHEMA_VERSION_ATTR,
    stamp_schema_version,
)
from regrex.data.storage.store_arrays import write_species_arrays
from regrex.data.storage.target_storage import TARGET_METADATA_ATTR, publish_target_metadata
from regrex.data.storage.validation import VALIDATION_ATTR
from regrex.utils.sequence_encoding import seq_to_indices

FINALIZED = {"id": "writer-test", "state": "finalized"}


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "data.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION
    group = root.create_group("human")
    group.create_array("seq", shape=(1, 8), dtype="int8")
    group.create_array("target", shape=(1, 2, 1), dtype="float32")
    root.attrs[VALIDATION_ATTR] = FINALIZED
    return path


@pytest.fixture(scope="module")
def converter():
    path = Path(__file__).resolve().parents[2] / "scripts" / "convert_parquet_annotations.py"
    spec = importlib.util.spec_from_file_location("validation_writer_converter", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _marker(store):
    return zarr.open_group(store, mode="r").attrs.get(VALIDATION_ATTR)


def _assert_revoked(store):
    marker = _marker(store)
    assert marker["state"] == "mutable"
    assert marker["id"] != FINALIZED["id"]


@pytest.mark.parametrize("fail", [False, True])
def test_target_metadata_revoked_before_write_even_on_failure(store, monkeypatch, fail):
    attrs_type = type(zarr.open_group(store).attrs)
    original = attrs_type.__setitem__

    def write(attrs, key, value):
        if key == TARGET_METADATA_ATTR:
            _assert_revoked(store)
        original(attrs, key, value)
        if key == TARGET_METADATA_ATTR and fail:
            raise OSError("injected metadata failure")

    monkeypatch.setattr(attrs_type, "__setitem__", write)
    if fail:
        with pytest.raises(OSError, match="injected metadata failure"):
            publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    else:
        publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    _assert_revoked(store)


@pytest.mark.parametrize(
    ("entries", "error", "match"),
    [
        ({}, TypeError, "non-empty mapping"),
        ({"missing": {"kind": "continuous"}}, ValueError, "not target arrays"),
        ({"target": {"kind": "unknown"}}, ValueError, "needs kind"),
    ],
)
def test_target_metadata_preflight_preserves_marker(store, entries, error, match):
    with pytest.raises(error, match=match):
        publish_target_metadata(store, "human", entries)
    assert _marker(store) == FINALIZED


def test_target_metadata_without_marker_does_not_add_one(store):
    root = zarr.open_group(store, mode="a")
    del root.attrs[VALIDATION_ATTR]
    publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
    assert _marker(store) is None


@pytest.mark.parametrize("helper", ["schema", "legacy", "inventory"])
@pytest.mark.parametrize("fail", [False, True])
def test_converter_direct_helpers_revoke_before_write(store, converter, monkeypatch, helper, fail):
    root = zarr.open_group(store, mode="a")
    if helper == "schema":
        root.attrs[SCHEMA_VERSION_ATTR] = 1
        key = SCHEMA_VERSION_ATTR
        method = "__setitem__"
        operation = partial(converter._set_schema_version, str(store))
    elif helper == "legacy":
        root["human"].attrs["celltype_names"] = ["track"]
        key = "celltype_names"
        method = "__delitem__"
        operation = partial(converter._clear_legacy_attrs, str(store), "human")
    else:
        key = "regrex_table_inventory"
        root.attrs[key] = {"version": 1, "tables": []}
        method = "__delitem__"
        operation = partial(converter._remove_table_inventory_attr, str(store))
    attrs_type = type(root.attrs)
    original = getattr(attrs_type, method)

    def write(attrs, attr_key, *args):
        if attr_key == key:
            _assert_revoked(store)
        result = original(attrs, attr_key, *args)
        if attr_key == key and fail:
            raise OSError("injected converter failure")
        return result

    monkeypatch.setattr(attrs_type, method, write)
    if fail:
        with pytest.raises(OSError, match="injected converter failure"):
            operation()
    else:
        operation()
    # Root attr writes must not resurrect the pre-invalidation cached marker.
    _assert_revoked(store)


def test_converter_target_only_legacy_attrs_revoke(store, converter):
    zarr.open_group(store, mode="a")["human/target"].attrs["descriptions"] = ["track"]
    converter._clear_legacy_attrs(str(store), "human")
    _assert_revoked(store)


def test_converter_no_op_helpers_preserve_marker(store, converter):
    converter._set_schema_version(str(store))
    converter._clear_legacy_attrs(str(store), "human")
    converter._remove_table_inventory_attr(str(store))
    assert _marker(store) == FINALIZED


def test_converter_rejected_schema_preserves_marker(store, converter):
    zarr.open_group(store, mode="a").attrs[SCHEMA_VERSION_ATTR] = DATASET_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="unexpected existing schema version"):
        converter._set_schema_version(str(store))
    assert _marker(store) == FINALIZED


def _shard_args(store):
    task = ("unused.tfr", "fold0", 0, ["chr1"], [0], [8], False)
    cfg = {
        "zarr_root": str(store),
        "species": "human",
        "source": "borzoi",
        "fasta_path": None,
        "input_length": 8,
        "tfr_seq_length": 8,
        "target_bins": 2,
        "bin_size": 4,
        "num_targets": 1,
        "target_dtype": "float32",
        "shift_pad": 0,
        "allow_extra": False,
    }
    return task, cfg


@pytest.mark.parametrize("fail", [False, True])
def test_shard_worker_revokes_before_first_array_write(store, monkeypatch, fail):
    seq = seq_to_indices("ACGTACGT")
    target = np.ones((2, 1), dtype=np.float16)
    monkeypatch.setattr(tfr_to_zarr, "_iter_examples", lambda shards: iter([(seq.tobytes(), target.tobytes())]))
    original = zarr.Array.__setitem__

    def write(array, selection, value):
        _assert_revoked(store)
        if array.name.endswith("/target") and fail:
            raise OSError("injected target failure")
        original(array, selection, value)

    monkeypatch.setattr(zarr.Array, "__setitem__", write)
    task, cfg = _shard_args(store)
    if fail:
        with pytest.raises(OSError, match="injected target failure"):
            tfr_to_zarr._process_shard(task, cfg)
    else:
        rows, mismatches = tfr_to_zarr._process_shard(task, cfg)
        assert len(rows) == 1 and mismatches == 0
    _assert_revoked(store)
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["human/seq"][0], seq)


def test_shard_worker_decode_failure_preserves_marker(store, monkeypatch):
    monkeypatch.setattr(tfr_to_zarr, "_iter_examples", lambda shards: iter([(b"", b"")]))
    task, cfg = _shard_args(store)
    with pytest.raises(ValueError, match="target has"):
        tfr_to_zarr._process_shard(task, cfg)
    assert _marker(store) == FINALIZED


def test_current_schema_stamp_is_a_true_no_op(store):
    stamp_schema_version(zarr.open_group(store, mode="a"))
    assert _marker(store) == FINALIZED


def test_repeated_target_declaration_preserves_marker(store):
    declaration = {"target": {"kind": "continuous"}}
    publish_target_metadata(store, "human", declaration)
    zarr.open_group(store).attrs[VALIDATION_ATTR] = FINALIZED
    publish_target_metadata(store, "human", declaration)
    assert _marker(store) == FINALIZED


def test_existing_species_rejection_preserves_marker(store):
    with pytest.raises(ValueError, match="already exists"):
        write_species_arrays(
            store,
            "human",
            seq=seq_to_indices("ACGTACGT")[None],
            targets={"target": np.ones((1, 2, 1), dtype=np.float32)},
            ids=["a"],
        )
    assert _marker(store) == FINALIZED


def test_new_species_revokes_before_creating_group(store, monkeypatch):
    original = zarr.Group.create_group

    def create(group, name, **kwargs):
        _assert_revoked(store)
        return original(group, name, **kwargs)

    monkeypatch.setattr(zarr.Group, "create_group", create)
    write_species_arrays(
        store,
        "mouse",
        seq=seq_to_indices("ACGTACGT")[None],
        targets={"target": np.ones((1, 2, 1), dtype=np.float32)},
        ids=["a"],
    )
    _assert_revoked(store)
