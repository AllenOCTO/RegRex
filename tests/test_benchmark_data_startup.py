"""Exercise the startup measurement script on an unchanged synthetic store."""

import argparse
import json
import logging
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pandas as pd
import pytest
import zarr

from regrex.data.storage import annotation_storage, annotations, sequence_integrity, validation
from regrex.data.storage.validation import finalize_dataset
from scripts import benchmark_data_startup as benchmark
from scripts.benchmark_data_startup import _count_work, _measure, _operations
from tests.data.store_helpers import make_store


@pytest.mark.parametrize("certified", [False, True])
def test_benchmark_counts_real_scans_without_writing_store(tmp_path, certified):
    path = tmp_path / "data.zarr"
    make_store(
        path,
        input_length=12,
        sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["train", "train", "val", "test"]}),
    )
    certificate = finalize_dataset(path, certificate_path=tmp_path / "proof.json") if certified else None
    before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    args = argparse.Namespace(
        store=str(path),
        species="human",
        split_column="split",
        preview_rows=2,
        validation_certificate=certificate,
    )
    measured = {}
    for name, operation in _operations(args).items():
        with _count_work() as counts:
            result = operation()
        measured[name] = counts
        if name == "shared_setup_train":
            assert result["validation_report"]["completed"]
            assert result["validation_report"]["validation_source"] == ("certificate" if certified else "fresh")
        if name == "training_data_projection":
            assert result["partitions"] == {"train": 2, "val": 0, "test": 0}
    baseline = measured["independent_train_val"]
    shared = measured["shared_setup_train"]
    assert (baseline.stored_sequence_hash_calls, baseline.stored_sequence_hash_rows) == (2, 8)
    assert (shared.stored_sequence_hash_calls, shared.stored_sequence_hash_rows) == ((0, 0) if certified else (1, 4))
    assert baseline.stored_sequence_hash_batches == 2
    assert baseline.stored_sequence_hash_peak_batch_rows == 4
    assert shared.stored_sequence_hash_batches == (0 if certified else 1)
    assert shared.stored_sequence_hash_peak_batch_rows == (0 if certified else 4)
    assert shared.file_fingerprint_calls > 0
    assert shared.file_fingerprint_seconds > 0
    assert (baseline.read_annotation_loads, shared.read_annotation_loads) == (4, 2)
    assert (baseline.annotation_digest_calls, shared.annotation_digest_calls) == (4, 0 if certified else 2)
    assert (baseline.annotation_schema_calls, shared.annotation_schema_calls) == (4, 0 if certified else 2)
    assert (baseline.check_store_alignment_calls, shared.check_store_alignment_calls) == (4, 0 if certified else 2)
    assert (baseline.alignment_id_rows, shared.alignment_id_rows) == (8, 0 if certified else 4)
    assert baseline.root_metadata_opens == 2
    assert shared.root_metadata_opens > baseline.root_metadata_opens
    assert shared.layout_species_visits > 0
    assert shared.array_metadata_visits > 0
    assert shared.annotation_presence_checks > 0
    assert measured["positional_preview"].stored_sequence_hash_calls == 0
    assert measured["positional_preview"].read_annotation_loads == 0
    assert measured["training_data_projection"].stored_sequence_hash_calls == 0
    assert measured["training_data_projection"].projection_values == 2
    assert {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()} == before


@pytest.mark.slow
def test_cli_emits_json_measurements(tmp_path):
    path = tmp_path / "data.zarr"
    make_store(path)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.benchmark_data_startup",
            "--store",
            str(path),
            "--species",
            "human",
            "--split-column",
            "split",
            "--preview-rows",
            "2",
            "--scenario",
            "positional_preview",
            "--repeats",
            "2",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [record["repeat"] for record in records] == [1, 2]
    for record in records:
        assert record["benchmark"] == "data_startup_phase3"
        assert record["scenario"] == "positional_preview"
        assert record["store"] == str(path)
        assert record["species"] == "human"
        assert record["preview_rows"] == 2
        assert record["completed"] is True
        assert record["elapsed_seconds"] >= 0
        assert record["peak_traced_python_bytes"] > 0
        assert record["counters"]["stored_sequence_hash_calls"] == 0
        assert record["counters"]["root_metadata_opens"] > 0
        assert "preview" in record["result"]


@pytest.mark.parametrize("later_batch_failure", [False, True])
def test_measure_failure_emits_partial_record_and_restores_instrumentation(
    tmp_path, caplog, monkeypatch, later_batch_failure
):
    path = make_store(tmp_path / "data.zarr")
    args = argparse.Namespace(store=path, species="human", split_column="split", preview_rows=2)
    patched = [
        (annotation_storage, name)
        for name in (
            "_read_annotation",
            "check_store_alignment",
            "_read_partition_column",
            "require_present",
        )
    ] + [
        (sequence_integrity, "_iter_stored_sequence_hashes"),
        (annotations, "annotation_digest"),
        (annotations, "validate"),
        (annotations, "check_alignment"),
        (validation, "_file_fingerprint"),
        (zarr, "open_group"),
        (zarr.Group, "group_keys"),
        (zarr.Group, "arrays"),
    ]
    originals = [getattr(module, name) for module, name in patched]
    failure = RuntimeError("interrupted after sequence verification")
    reads = []
    if later_batch_failure:
        failure = RuntimeError("third DNA batch read failed")
        monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", 1)
        original_read = zarr.Array.__getitem__

        def read(array, selection):
            if array.name == "/human/seq":
                reads.append(selection.start)
                if selection.start == 2:
                    raise failure
            return original_read(array, selection)

        monkeypatch.setattr(zarr.Array, "__getitem__", read)

    def interrupted():
        annotation_storage.resolve(path, "human", "sequences")
        raise failure

    assert not tracemalloc.is_tracing()
    with caplog.at_level(logging.INFO, logger=benchmark.logger.name), pytest.raises(RuntimeError) as caught:
        _measure("interrupted", interrupted, 1, args)
    assert caught.value is failure
    assert not tracemalloc.is_tracing()
    assert all(getattr(module, name) is original for (module, name), original in zip(patched, originals, strict=True))
    records = [json.loads(message) for message in caplog.messages if message.startswith('{"benchmark":')]
    assert len(records) == 1
    record = records[0]
    assert record["completed"] is False
    assert record["result"] == {"error_type": "RuntimeError", "error": str(failure)}
    assert record["counters"]["stored_sequence_hash_calls"] == 1
    assert record["counters"]["stored_sequence_hash_rows"] == (2 if later_batch_failure else 4)
    assert record["counters"]["stored_sequence_hash_batches"] == (2 if later_batch_failure else 1)
    assert record["counters"]["stored_sequence_hash_peak_batch_rows"] == (1 if later_batch_failure else 4)
    if later_batch_failure:
        assert reads == [0, 1, 2]
    assert record["counters"]["read_annotation_loads"] == 1
    assert record["elapsed_seconds"] >= 0
    assert record["peak_traced_python_bytes"] > 0
