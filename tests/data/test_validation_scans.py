"""Scan buffers and duplicate diagnostics preserve the published integrity contract."""

import hashlib
import io
import sys
import tracemalloc
import weakref
from functools import partial

import numpy as np
import pytest
import torch
import xarray as xr
import zarr

from regrex.data.storage import annotation_storage, sequence_integrity
from regrex.data.storage import annotations as ann
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot
from tests.data.store_helpers import make_store


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("fail_read", [False, True])
def test_dna_progress_counts_completed_rows_and_closes_on_read_failure(tmp_path, monkeypatch, interactive, fail_read):
    root = zarr.open_group(tmp_path / "data.zarr", mode="w")
    root.create_array("seq", data=np.zeros((5, 3), dtype=np.int8), chunks=(2, 3))
    # Force two-row logical batches via the memory budget, independently of storage chunks.
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", 2 * (2 * 3 + np.dtype("<U64").itemsize))
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: interactive)
    monkeypatch.setattr(sys, "stderr", stream)
    original = zarr.Array.__getitem__

    def read(array, selection):
        if fail_read and selection.start == 2:
            raise OSError("test read failure")
        return original(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", read)
    if fail_read:
        with pytest.raises(OSError, match="test read failure"):
            list(sequence_integrity._iter_stored_sequence_hashes(root, label="human sequences"))
    else:
        batches = list(sequence_integrity._iter_stored_sequence_hashes(root, label="human sequences"))
        assert [len(values) for _, values in batches] == [2, 2, 1]
    output = stream.getvalue()
    if interactive:
        assert "Hashing DNA: human sequences" in output
        assert ("2/5" if fail_read else "5/5") in output
        assert output.endswith("\n")
        if fail_read:
            assert "5/5" not in output
    else:
        assert output == ""


@pytest.mark.parametrize("interactive", [False, True])
@pytest.mark.parametrize("fail_hash", [False, True])
def test_annotation_progress_counts_columns_and_closes_on_failure(monkeypatch, interactive, fail_hash):
    ds = xr.Dataset({"value": (ann.SEQUENCES.dim, [1, 2])}, coords={ann.SEQUENCES.dim: ["a", "b"]})
    # Keep the column label visible regardless of the invoking terminal's width.
    monkeypatch.setattr(ann, "tqdm", partial(ann.tqdm, ncols=160))
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: interactive)
    monkeypatch.setattr(sys, "stderr", stream)
    original = ann._hash_values

    def hashed(hasher, values):
        if interactive:
            current_column = "value" if values.dtype.kind == "i" else ann.SEQUENCES.dim
            assert current_column in stream.getvalue().split("\r")[-1]
        if fail_hash and values.dtype.kind == "i":
            raise OSError("test hash failure")
        return original(hasher, values)

    monkeypatch.setattr(ann, "_hash_values", hashed)
    if fail_hash:
        with pytest.raises(OSError, match="test hash failure"):
            ann.annotation_digest(ds, ann.SEQUENCES)
    else:
        assert ann.annotation_digest(ds, ann.SEQUENCES).n_rows == 2
    output = stream.getvalue()
    if interactive:
        assert "Hashing sequences annotations" in output
        assert ("1/2" if fail_hash else "2/2") in output
        assert "value" in output
        assert output.endswith("\n")
        if fail_hash:
            assert "2/2" not in output
    else:
        assert output == ""


@pytest.mark.parametrize("dtype", ["<i2", ">i4", "<u8", "<f4", ">f8", "bool"])
def test_numeric_digest_serialization_uses_bounded_buffers(monkeypatch, dtype):
    budget = 32
    values = np.arange(85).astype(dtype)[::2]
    if values.dtype.kind == "f":
        values[:5] = [np.nan, -0.0, np.inf, -np.inf, 1.0]
    canonical = np.where(np.isnan(values), np.nan, values) if values.dtype.kind == "f" else values
    expected = hashlib.sha256(canonical.astype(values.dtype.newbyteorder("<")).tobytes()).hexdigest()
    monkeypatch.setattr(ann, "ANNOTATION_HASH_BATCH_BYTES", budget)

    class RecordingHash:
        def __init__(self):
            self.digest = hashlib.sha256()
            self.sizes = []

        def update(self, value):
            self.sizes.append(memoryview(value).nbytes)
            self.digest.update(value)

    actual = RecordingHash()
    ann._hash_values(actual, values)
    assert actual.digest.hexdigest() == expected
    assert max(actual.sizes) <= budget


@pytest.mark.parametrize("dtype", ["<i1", ">i2", "<f4", ">f8"])
@pytest.mark.parametrize("n_rows", [0, 11])
def test_sequence_hash_batch_budget_includes_hash_output(tmp_path, monkeypatch, dtype, n_rows):
    indices = np.arange(n_rows * 5).reshape(n_rows, 5) % NUM_BASES
    values = indices_to_onehot(torch.as_tensor(indices)).numpy() if np.dtype(dtype).kind == "f" else indices
    values = values.astype(dtype)
    root = zarr.open_group(tmp_path / "seq.zarr", mode="w")
    root.create_array("seq", data=values, chunks=(7, *values.shape[1:]))
    row_bytes = int(np.prod(values.shape[1:])) * values.dtype.itemsize
    hash_bytes = np.dtype("<U64").itemsize
    budget = 2 * (row_bytes + hash_bytes)
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", budget)
    reads = []
    original = zarr.Array.__getitem__

    def read(array, selection):
        if array.name == "/seq":
            reads.append((selection.stop - selection.start) * (row_bytes + hash_bytes))
        return original(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", read)
    hashes = sequence_integrity._stored_sequence_hashes(root, label="test")
    canonical_dtype = values.dtype.newbyteorder("<")
    shape = ",".join(map(str, values.shape[1:]))
    header = b"regrex-sequence-sha256-v1\0" + f"{canonical_dtype.str}\0{shape}\0".encode()
    expected = [hashlib.sha256(header + row.astype(canonical_dtype).tobytes()).hexdigest() for row in values]
    assert hashes.tolist() == expected
    assert max(reads, default=0) <= budget


@pytest.mark.parametrize("n_rows", [64, 256])
def test_verification_does_not_materialize_all_computed_hashes(tmp_path, monkeypatch, n_rows):
    path = make_store(tmp_path / "data.zarr", species="human", n_sequences=n_rows)
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", 1)
    original = sequence_integrity._iter_stored_sequence_hashes
    batches = []
    peak_bytes = 0

    def bounded_batches(*args, **kwargs):
        nonlocal peak_bytes
        for start, batch in original(*args, **kwargs):
            batches.append(weakref.ref(batch))
            # Only the previous consumer batch and current producer batch may be live.
            # Weak references observe retained array bytes without retaining the arrays.
            live_bytes = sum(array.nbytes for ref in batches if (array := ref()) is not None)
            peak_bytes = max(peak_bytes, live_bytes)
            assert live_bytes <= 2 * np.dtype("<U64").itemsize
            yield start, batch

    def fail(*args, **kwargs):
        raise AssertionError("Computed a full dataset hash array")

    monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", bounded_batches)
    monkeypatch.setattr(sequence_integrity, "_stored_sequence_hashes", fail)
    annotation_storage.resolve(path, "human", "sequences")
    assert len(batches) == n_rows
    assert peak_bytes > 0
    assert all(ref() is None for ref in batches)


def test_hash_mismatch_diagnostic_counts_every_batch(tmp_path, monkeypatch):
    path = make_store(tmp_path / "data.zarr", species="human", n_sequences=7)
    sequence = zarr.open_group(path)["human/seq"]
    for row in (1, 5):
        sequence[row] = (np.asarray(sequence[row]) + 1) % NUM_BASES
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", 1)
    with pytest.raises(InvalidAnnotationError, match=r"row 1 .*2 mismatch"):
        annotation_storage.resolve(path, "human", "sequences")


@pytest.mark.parametrize("policy", ["auto", "reject"])
def test_duplicate_diagnostics_keep_digest_then_coordinate_insertion_order(tmp_path, policy):
    root = zarr.open_group(tmp_path / "data.zarr", mode="w")
    hashes = np.array(["a", "b", "b", "a", "a", "a", "a"], dtype=object)
    starts = [0, 10, 10, 20, 30, 30, 20]
    ds = xr.Dataset(
        {
            sequence_integrity.SEQUENCE_HASH_VARIABLE: (ann.SEQUENCES.dim, hashes),
            "chromosome": (ann.SEQUENCES.dim, ["chr1"] * len(hashes)),
            "start": (ann.SEQUENCES.dim, starts),
            "end": (ann.SEQUENCES.dim, np.asarray(starts) + 8),
        },
        coords={ann.SEQUENCES.dim: [f"r{i}" for i in range(len(hashes))]},
        attrs={sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR: policy},
    )
    expected_ids = ["r3", "r6"] if policy == "auto" else ["r0", "r3", "r4", "r5", "r6"]
    with pytest.raises(InvalidAnnotationError) as exc:
        sequence_integrity._verify_sequence_integrity(ds, root, label="test", required=True, expected_hashes=hashes)
    assert repr(expected_ids) in str(exc.value)
    if policy == "auto":
        assert "('chr1', 20, 28)" in str(exc.value)


def test_duplicate_check_auxiliary_memory_stays_below_regression_budget(tmp_path):
    n_rows = 20_000
    hashes = np.array([hashlib.sha256(str(index // 2).encode()).hexdigest() for index in range(n_rows)], dtype=object)
    ds = xr.Dataset(
        {
            sequence_integrity.SEQUENCE_HASH_VARIABLE: (ann.SEQUENCES.dim, hashes),
            "chromosome": (ann.SEQUENCES.dim, np.full(n_rows, "chr1", dtype=object)),
            "start": (ann.SEQUENCES.dim, np.arange(n_rows)),
            "end": (ann.SEQUENCES.dim, np.arange(n_rows) + 10),
        },
        coords={ann.SEQUENCES.dim: [f"row-{index}" for index in range(n_rows)]},
        attrs={sequence_integrity.DUPLICATE_SEQUENCE_POLICY_ATTR: "auto"},
    )
    root = zarr.open_group(tmp_path / "data.zarr", mode="w")
    tracemalloc.start()
    try:
        sequence_integrity._verify_sequence_integrity(ds, root, label="test", required=True, expected_hashes=hashes)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Excludes preloaded annotations and DNA reads; per-row Python dictionaries would exceed 8 MiB.
    assert peak < 4 * 1024 * 1024
