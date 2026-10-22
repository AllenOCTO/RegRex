"""Exercise the startup measurement script on an unchanged synthetic store."""

import argparse

import pandas as pd

from scripts.benchmark_data_startup import _count_work, _operations
from tests.data.store_helpers import make_store


def test_benchmark_counts_real_scans_without_writing_store(tmp_path):
    path = tmp_path / "data.zarr"
    make_store(
        path,
        input_length=12,
        sequences=pd.DataFrame({"id": ["a", "b", "c", "d"], "split": ["train", "train", "val", "test"]}),
    )
    before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    args = argparse.Namespace(store=str(path), species="human", split_column="split", preview_rows=2)
    measured = {}
    for name, operation in _operations(args).items():
        with _count_work() as counts:
            result = operation()
        measured[name] = counts
        if name == "shared_setup_train":
            assert result["validation_report"]["completed"]
        if name == "training_data_projection":
            assert result["partitions"] == {"train": 2, "val": 0, "test": 0}
    baseline = measured["independent_train_val"]
    shared = measured["shared_setup_train"]
    assert (baseline.stored_sequence_hash_calls, baseline.stored_sequence_hash_rows) == (2, 8)
    assert (shared.stored_sequence_hash_calls, shared.stored_sequence_hash_rows) == (1, 4)
    assert (baseline.read_annotation_loads, shared.read_annotation_loads) == (4, 2)
    assert (baseline.annotation_digest_calls, shared.annotation_digest_calls) == (4, 2)
    assert (baseline.alignment_id_rows, shared.alignment_id_rows) == (8, 4)
    assert measured["positional_preview"].stored_sequence_hash_calls == 0
    assert measured["positional_preview"].read_annotation_loads == 0
    assert measured["training_data_projection"].stored_sequence_hash_calls == 0
    assert measured["training_data_projection"].projection_values == 2
    assert {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()} == before
