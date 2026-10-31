"""Scalar-equivalence and bounded-read regressions for construction preparation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import zarr

from regrex.data.preparation.zarr_build import _prepare_windows
from regrex.data.storage import annotation_storage, sequence_integrity
from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.data.targets.target_geometry import TargetAlignment, compute_target_windows
from regrex.utils.crop_geometry import clip_window_to_chromosome
from regrex.utils.sequence_encoding import seq_to_indices, to_one_hot
from regrex.utils.sequence_utils import adjust_sequence_to_length
from tests.data.store_helpers import make_store


def _scalar_windows(windows: pd.DataFrame, lengths: dict[str, int], L: int, shift: int) -> pd.DataFrame:
    """The construction loop's original scalar operations, including equal-length bypass."""
    rows = []
    for chrom, start, end in windows[["chrom", "start", "end"]].itertuples(index=False, name=None):
        chrom, start, end = str(chrom), int(start), int(end)
        if chrom not in lengths:
            chrom = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
            if chrom not in lengths:
                continue
        s, e, lp, rp, success = adjust_sequence_to_length(chrom, start, end, L, lengths[chrom])
        if not success:
            continue
        ws, we, wlp, wrp = clip_window_to_chromosome(s - lp - shift, s - lp + L + shift, lengths[chrom])
        rows.append(
            {
                "chrom": chrom,
                "start": s,
                "end": e,
                "left_pad": lp,
                "right_pad": rp,
                "wide_start": ws,
                "wide_end": we,
                "wide_left_pad": wlp,
                "wide_right_pad": wrp,
                "orig_start": start,
                "orig_end": end,
            }
        )
    if not rows:
        raise ValueError("no valid windows after adjustment")
    return pd.DataFrame(rows)


def _assert_preparation_matches(windows: pd.DataFrame, lengths: dict[str, int], L: int, shift: int) -> None:
    try:
        expected = _scalar_windows(windows, lengths, L, shift)
    except ValueError as exc:
        with pytest.raises(ValueError) as actual:
            _prepare_windows(windows, lengths, L, shift, name="test")
        assert str(exc) in str(actual.value)
    else:
        actual = _prepare_windows(windows, lengths, L, shift, name="test")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


@pytest.mark.parametrize("L", [1, 2, 7, 8, 17, 32])
@pytest.mark.parametrize("shift", [0, 1, 13])
def test_randomized_preparation_matches_scalar(L: int, shift: int) -> None:
    rng = np.random.default_rng(20261028)
    lengths = {"chr1": 100, "1": 73, "2": 19, "tiny": 1, "odd": 5}
    starts = rng.integers(0, 150, size=300)
    widths = rng.integers(1, 60, size=300)
    # Exercise filtering without an equal-length, entirely-outside row aborting
    # the whole randomized batch. Those exceptions have dedicated tests below.
    widths[widths == L] += 1
    windows = pd.DataFrame(
        {
            "chrom": rng.choice(["1", "chr1", "2", "chr2", "tiny", "chrtiny", "odd", "missing"], 300),
            "start": starts,
            "end": starts + widths,
        },
        index=np.arange(300)[::-1] // 2,  # Duplicate/non-monotone labels must not align rows differently.
    )
    windows.loc[len(windows) + 1] = ["chr1", 0, L]
    _assert_preparation_matches(windows, lengths, L, shift)


@pytest.mark.parametrize("L", [1, 2, 7, 8, 17])
@pytest.mark.parametrize("shift", [0, 1, 19])
def test_all_short_chromosomes_and_boundary_intervals(L: int, shift: int) -> None:
    # Every short chromosome length, plus exact and longer contigs. Check each
    # interval separately so one intentional exception cannot hide other cases.
    for chrom_length in range(0, L + 3):
        for start in sorted({0, max(0, chrom_length - 1), chrom_length, chrom_length + L}):
            for width in sorted({1, max(1, L - 1), L, L + 1, 2 * L + 1}):
                windows = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [start + width]})
                _assert_preparation_matches(windows, {"chr1": chrom_length}, L, shift)


def test_alias_precedence_filtering_original_coordinates_and_order() -> None:
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "missing", "1", "chr2", "2", "chr1", "tiny"],
            "start": [30, 0, 30, 1, 5, 200, 0],
            "end": [33, 5, 33, 4, 9, 204, 1],
        },
        index=[7, 7, 2, 1, 0, 0, 6],
    )
    lengths = {"chr1": 50, "1": 32, "2": 10, "tiny": 1}
    actual = _prepare_windows(windows, lengths, 7, 3, name="test")
    pd.testing.assert_frame_equal(actual, _scalar_windows(windows, lengths, 7, 3))
    assert actual["chrom"].tolist() == ["chr1", "1", "2", "2", "tiny"]
    assert actual["orig_start"].tolist() == [30, 30, 1, 5, 0]
    assert actual["orig_end"].tolist() == [33, 33, 4, 9, 1]


@pytest.mark.parametrize("start", [0, 2**63 - 5, 2**64 - 20])
def test_large_unsigned_coordinates_do_not_wrap(start: int) -> None:
    windows = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": np.array([0, start], dtype=np.uint64),
            "end": np.array([3, start + 3], dtype=np.uint64),
        }
    )
    _assert_preparation_matches(windows, {"chr1": 100}, 17, 3)


def test_filtered_unsigned_outlier_restores_integer_coordinate_dtypes() -> None:
    windows = pd.DataFrame(
        {
            "chrom": ["chr1"] * 3,
            "start": np.array([40, 2**64 - 20, 0], dtype=np.uint64),
            "end": np.array([43, 2**64 - 17, 3], dtype=np.uint64),
        }
    )
    actual = _prepare_windows(windows, {"chr1": 100}, 17, 3, name="test")
    pd.testing.assert_frame_equal(actual, _scalar_windows(windows, {"chr1": 100}, 17, 3))


def test_surviving_extreme_coordinates_are_not_narrowed() -> None:
    start = 2**63 + 40
    windows = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [start + 3]})
    _assert_preparation_matches(windows, {"chr1": 2**64 - 1}, 17, 3)


@pytest.mark.parametrize("chroms", [["missing"], ["chr1"], ["missing", "chr1"]])
def test_all_filtered_rows_raise(chroms: list[str]) -> None:
    windows = pd.DataFrame({"chrom": chroms, "start": [100] * len(chroms), "end": [102] * len(chroms)})
    _assert_preparation_matches(windows, {"chr1": 5}, 7, 0)


def _scalar_target_window(
    start: int,
    end: int,
    left_pad: int,
    right_pad: int,
    seq_length: int,
    target_length: int,
    bin_size: int,
    alignment: TargetAlignment,
) -> tuple[int, int, int, int]:
    """Independent Python-integer reference; deliberately uses no production geometry helpers."""
    assert end - start + left_pad + right_pad == seq_length
    if alignment == "bin_grid":
        offset = ((seq_length // bin_size - target_length // bin_size) // 2) * bin_size
    else:
        offset = (seq_length - target_length) // 2
    nominal_start = start - left_pad + offset
    nominal_end = nominal_start + target_length
    real_start = max(start, nominal_start)
    real_end = min(end, nominal_end)
    return real_start, real_end, max(0, real_start - nominal_start), max(0, nominal_end - real_end)


@pytest.mark.parametrize(
    ("L", "target_length", "bin_size", "alignment"),
    [
        (32, 12, 4, "bin_grid"),
        (32, 12, 4, "bp_centered"),
        (17, 6, 3, "bp_centered"),
        (7, 7, 1, "bin_grid"),
        (8, 1, 1, "bp_centered"),
        (2114, 500, 500, "bp_centered"),
        (2048, 896, 128, "bin_grid"),
        (2048, 896, 128, "bp_centered"),
    ],
)
def test_vector_targets_match_scalar(L: int, target_length: int, bin_size: int, alignment: TargetAlignment) -> None:
    rng = np.random.default_rng(31)
    starts = rng.integers(0, 100, size=100)
    windows = pd.DataFrame({"chrom": ["chr1"] * 100, "start": starts, "end": starts + 1})
    windows.loc[100] = ["tiny", 0, 1]
    windows.loc[101] = ["short", 0, 3]
    windows.loc[102] = ["short", 4, 5]
    prepared = _prepare_windows(windows, {"chr1": 103, "tiny": 1, "short": 5}, L, 3, name="test")
    arrays = [prepared[column].to_numpy() for column in ("start", "end", "left_pad", "right_pad")]
    actual = compute_target_windows(*arrays, L, target_length, bin_size, alignment)
    expected = [
        _scalar_target_window(*(int(value) for value in row), L, target_length, bin_size, alignment)
        for row in zip(*arrays, strict=True)
    ]
    np.testing.assert_array_equal(np.column_stack(actual), expected)


@pytest.mark.parametrize("alignment", ["bin_grid", "bp_centered"])
@pytest.mark.parametrize(
    "dtype,start",
    [(dtype, start) for dtype in (np.int64, np.uint64, object) for start in (0, 100, 2**63 - 9)]
    + [(np.uint64, 2**64 - 9), (object, 2**64 - 9), (object, 2**64 + 100)],
)
def test_target_padding_and_integer_boundaries_match_scalar(alignment: TargetAlignment, dtype, start: int) -> None:
    L = 8
    # Include every pad combination, targets entirely in padding, and both edges.
    rows = [(start, start + L - lp - rp, lp, rp) for lp in range(L) for rp in range(L - lp)]
    arrays = np.array(rows, dtype=dtype).T
    for target_length, bin_size in [(8, 2), (6, 2), (2, 2), (1, 1)]:
        actual = compute_target_windows(*arrays, L, target_length, bin_size, alignment)
        expected = [_scalar_target_window(*row, L, target_length, bin_size, alignment) for row in rows]
        np.testing.assert_array_equal(np.column_stack(actual), np.array(expected, dtype=object))
        np.testing.assert_array_equal(actual[1] - actual[0] + actual[2] + actual[3], target_length)


def test_vector_targets_reject_inconsistent_geometry() -> None:
    with pytest.raises(AssertionError, match="Inconsistent window geometry"):
        compute_target_windows(np.array([0]), np.array([5]), np.array([0]), np.array([0]), 7, 3, 1)


def _scalar_hashes(values: np.ndarray) -> np.ndarray:
    """Original row serialization, intentionally independent of batching/layout."""
    dtype = values.dtype.newbyteorder("<")
    header = b"regrex-sequence-sha256-v1\0" + f"{dtype.str}\0{','.join(map(str, values.shape[1:]))}\0".encode()
    hashes = []
    for row in values:
        hasher = hashlib.sha256(header)
        hasher.update(np.ascontiguousarray(row, dtype=dtype))
        hashes.append(hasher.hexdigest())
    return np.asarray(hashes, dtype="<U64")


@pytest.mark.parametrize("onehot", [False, True])
@pytest.mark.parametrize("chunk_rows", [1, 5])
def test_hash_batches_cross_small_chunks_and_respect_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, onehot: bool, chunk_rows: int
) -> None:
    indices = np.stack([np.roll(seq_to_indices("ACGTN.ACGTN."), i) for i in range(11)])
    values = np.stack([to_one_hot(row) for row in indices]) if onehot else indices
    group = zarr.open_group(str(tmp_path / "hashes.zarr"), mode="w")
    sequence = group.create_array("seq", data=values, chunks=(chunk_rows, *values.shape[1:]))
    row_bytes = values[0].nbytes
    bytes_per_row = 2 * row_bytes + np.dtype("<U64").itemsize
    budget = 3 * bytes_per_row + bytes_per_row // 2
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", budget)
    reads = []
    original_getitem = zarr.Array.__getitem__

    def record_read(array: zarr.Array, key: object) -> np.ndarray:
        if array.path == sequence.path:
            assert isinstance(key, slice)
            reads.append((key.start, key.stop))
        return original_getitem(array, key)

    monkeypatch.setattr(zarr.Array, "__getitem__", record_read)
    batches = list(sequence_integrity._iter_stored_sequence_hashes(group, label="test"))
    assert reads == [(0, 3), (3, 6), (6, 9), (9, 11)]
    assert [start for start, _ in batches] == [start for start, _ in reads]
    assert all((stop - start) * bytes_per_row <= budget for start, stop in reads)
    np.testing.assert_array_equal(np.concatenate([batch for _, batch in batches]), _scalar_hashes(values))


@pytest.mark.parametrize("budget_rows", [0, 3])
def test_hash_canonical_endian_layout_and_single_row_minimum(monkeypatch: pytest.MonkeyPatch, budget_rows: int) -> None:
    values = np.arange(35, dtype=np.int16).reshape(5, 7).astype(">i2")
    reads = []

    class Sequence:
        shape = values.shape
        dtype = values.dtype
        chunks = (1, 7)

        def __getitem__(self, key: slice) -> np.ndarray:
            reads.append((key.start, key.stop))
            return values[key].copy(order="F")

    bytes_per_row = 2 * values[0].nbytes + np.dtype("<U64").itemsize
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", max(1, budget_rows * bytes_per_row))
    group = cast(zarr.Group, {"seq": Sequence()})
    actual = sequence_integrity._stored_sequence_hashes(group, label="test")
    assert reads == ([(0, 3), (3, 5)] if budget_rows else [(i, i + 1) for i in range(5)])
    np.testing.assert_array_equal(actual, _scalar_hashes(values))


@pytest.mark.parametrize("onehot", [False, True])
def test_full_verification_detects_changed_dna_in_later_hash_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, onehot: bool
) -> None:
    store = make_store(tmp_path / "integrity.zarr", n_sequences=11, input_length=12, annotations=False)
    root = zarr.open_group(store, mode="a")
    group = root["human"]
    indices = np.stack([np.roll(seq_to_indices("ACGTN.ACGTN."), i) for i in range(11)])
    values = np.stack([to_one_hot(row) for row in indices]) if onehot else indices
    sequence = group.create_array("seq", data=values, chunks=(1, *values.shape[1:]), overwrite=True)
    bytes_per_row = 2 * values[0].nbytes + np.dtype("<U64").itemsize
    monkeypatch.setattr(sequence_integrity, "SEQUENCE_HASH_BATCH_BYTES", 3 * bytes_per_row)
    publish_frame(
        store,
        "human",
        "sequences",
        pd.DataFrame({"id": [f"human_{i}" for i in range(11)]}),
        description="Hash integrity fixture.",
        produced_by="test",
        duplicate_sequence_policy="allow",
    )
    annotation = annotation_storage.resolve(store, "human", "sequences", verify=True).dataset()
    np.testing.assert_array_equal(annotation[sequence_integrity.SEQUENCE_HASH_VARIABLE].values, _scalar_hashes(values))
    changed = indices[-1].copy()
    changed[0] = (int(changed[0]) + 1) % 4
    sequence[-1] = to_one_hot(changed) if onehot else changed
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq at row 10"):
        annotation_storage.resolve(store, "human", "sequences", verify=True)
