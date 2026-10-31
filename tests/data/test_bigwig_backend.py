"""Exact construction reads against an independent interval reference, with bounded resources."""

from pathlib import Path

import numpy as np
import pybigtools
import pyBigWig
import pytest

from regrex.data.preparation import bigwig_backend as backend
from regrex.data.preparation.bigwig_signal import bigwig_bins_intervals
from regrex.data.preparation.zarr_build import read_bigwig_for_windows


def interval_reference(path, chroms, starts, ends, left_pads, right_pads, bins, length, agg):
    """Integrate intervals per biological bin without using the construction adapter or geometry."""
    targets = np.zeros((len(chroms), bins), dtype=np.float32)
    mask = np.zeros_like(targets, dtype=bool)
    with pyBigWig.open(str(path)) as bw:
        for row, (chrom, start, end, left, right) in enumerate(
            zip(chroms, starts, ends, left_pads, right_pads, strict=True)
        ):
            width = (end - start) // bins if left == right == 0 else length // bins
            origin = start - left
            for index in range(bins):
                lo, hi = origin + index * width, origin + (index + 1) * width
                if lo >= start and hi <= end:
                    mask[row, index] = True
                    targets[row, index] = bigwig_bins_intervals(
                        bw,
                        chrom,
                        lo,
                        hi,
                        1,
                        agg,
                        require_chrom=False,
                    )[0]
    return targets, mask


@pytest.fixture
def signal(tmp_path):
    path = tmp_path / "sparse.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 128), ("2", 64), ("empty", 32)])
        bw.addEntries(["chr1"] * 4, [3, 11, 40, 100], ends=[9, 23, 72, 128], values=[1.25, 2.5, -0.5, 3.0])
        bw.addEntries(["2"], [0], ends=[64], values=[4.0])
    return path


@pytest.fixture
def header_only_signal(tmp_path):
    path = tmp_path / "header-only.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 128)])
    return path


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("bins", [1, 4])
def test_header_only_track_returns_zeros_with_geometric_masks(header_only_signal, agg, bins):
    args = (header_only_signal, ["1", "chr1", "absent"], [0, 0, 0], [32, 22, 32], [0, 10, 0], [0] * 3, bins, 32, agg)
    expected, expected_mask = interval_reference(*args)
    actual, mask = read_bigwig_for_windows(*args)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, np.zeros((3, bins), dtype=np.float32))
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(mask, expected_mask)
    assert mask[0].all() and not mask[1].all()


def test_header_only_track_still_validates_coordinates(header_only_signal):
    with pytest.raises(RuntimeError, match="Invalid interval"):
        read_bigwig_for_windows(header_only_signal, ["chr1"], [0], [129], [0], [0], 1, 32, "mean")


@pytest.mark.parametrize("bins", [1, 4])
def test_corrupt_track_is_not_treated_as_empty(tmp_path, bins):
    path = tmp_path / "corrupt.bw"
    path.write_bytes(b"not a bigWig")
    with pytest.raises(RuntimeError, match="BigWig query failed"):
        read_bigwig_for_windows(path, ["chr1"], [0], [32], [0], [0], bins, 32, "mean")


@pytest.mark.parametrize("bins", [1, 4])
@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("signal_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_records_are_rejected_not_filled_as_uncovered(tmp_path, bins, agg, signal_value):
    path = tmp_path / "nonfinite.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 200)])
        bw.addEntries(["chr1", "chr1"], [0, 50], ends=[50, 100], values=[signal_value, 2.0])
    with pytest.raises(RuntimeError, match="Nonfinite stored signal") as caught:
        read_bigwig_for_windows(path, ["1"], [0], [100], [0], [0], bins, 100, agg)
    assert str(path) in str(caught.value)
    assert "chr1:0-50" in str(caught.value)
    # Validate selected biological intervals, not unrelated parts of the track.
    actual, mask = read_bigwig_for_windows(path, ["chr1"], [100], [200], [0], [0], bins, 100, agg)
    np.testing.assert_array_equal(actual, 0)
    assert mask.all()


@pytest.mark.parametrize("bins", [1, 4])
@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("missing_contig", [False, True])
def test_bigbed_is_rejected_before_querying(tmp_path, bins, agg, missing_contig):
    path = tmp_path / "intervals.bb"
    writer = pybigtools.open(str(path), "w")
    writer.write({"chr1": 100}, iter([("chr1", 0, 50, "feature\t2\t+")]))
    with pytest.raises(RuntimeError, match="Expected a BigWig") as caught:
        read_bigwig_for_windows(path, ["absent" if missing_contig else "chr1"], [0], [100], [0], [0], bins, 100, agg)
    assert str(path) in str(caught.value)


@pytest.mark.parametrize("bins", [1, 4])
@pytest.mark.parametrize("agg", ["mean", "sum"])
def test_zero_total_signal_does_not_mean_empty_track(tmp_path, bins, agg):
    path = tmp_path / "cancelling.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 128)])
        bw.addEntries(["chr1", "chr1"], [0, 32], ends=[32, 64], values=[2.0, -2.0])
    args = (path, ["chr1"], [0], [32], [0], [0], bins, 32, agg)
    actual, mask = read_bigwig_for_windows(*args)
    np.testing.assert_array_equal(actual, interval_reference(*args)[0])
    assert (actual > 0).all() and mask.all()


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("bins", [1, 4])
def test_sparse_full_empty_alias_missing_and_input_order(signal, agg, bins):
    chroms = ["chr1", "1", "chr2", "empty", "absent", "chr1"]
    starts = [96, 0, 0, 0, 0, 72]
    ends = [128, 32, 32, 32, 32, 96]
    if bins == 1:
        ends = [121, 23, 17, 7, 13, 99]  # BED widths need not equal conceptual L.
    args = (signal, chroms, starts, ends, [0] * 6, [0] * 6, bins, 32, agg)
    expected, expected_mask = interval_reference(*args)
    actual, mask = read_bigwig_for_windows(*args)
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.dtype == np.float32
    assert mask.all()
    np.testing.assert_array_equal(actual[3:], np.zeros((3, bins)))
    assert actual[1].sum() > 0
    np.testing.assert_allclose(actual[2], 4.0 if agg == "mean" else 4.0 * (ends[2] // bins))


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("bins", [1, 4])
def test_only_fully_valid_conceptual_bins_are_queried(signal, agg, bins):
    args = (
        signal,
        ["chr1"] * 4,
        [0, 106, 0, 128],
        [22, 128, 2, 128],
        [10, 0, 15, 0],
        [0, 10, 15, 32],
        bins,
        32,
        agg,
    )
    expected, expected_mask = interval_reference(*args)
    actual, mask = read_bigwig_for_windows(*args)
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert not mask[2:].any()
    assert not actual[~mask].any()
    if bins == 4:
        np.testing.assert_array_equal(mask[:2], [[False, False, True, True], [True, True, False, False]])
        # Left valid bins are [6,14), [14,22), not a compressed [0,22) window.
        np.testing.assert_allclose(actual[0, 2:], np.array([11.25, 20]) / (8 if agg == "mean" else 1))
    else:
        assert not mask.any()


@pytest.mark.parametrize(
    "start,end,bins,error",
    [
        (-1, 8, 1, "Invalid interval"),
        (0, 129, 1, "Invalid interval"),
        (8, 8, 1, "Invalid interval"),
        (0, 13, 4, "not divisible"),
    ],
)
def test_invalid_coordinates_keep_path_and_window_diagnostics(signal, start, end, bins, error):
    with pytest.raises(RuntimeError, match=error) as caught:
        read_bigwig_for_windows(signal, ["1"], [start], [end], [0], [0], bins, 32, "mean")
    assert str(signal) in str(caught.value)
    assert f"1:{start}-{end}" in str(caught.value)


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("cap", [3, 8, 11])
def test_raw_reads_are_bounded_even_with_bins_larger_than_cap(signal, monkeypatch, agg, cap):
    opened = pybigtools.open
    calls = []

    class ObservedReader:
        def __init__(self, path):
            self.reader = opened(path)

        @property
        def is_bigwig(self):
            return self.reader.is_bigwig

        def records(self, *args):
            return self.reader.records(*args)

        def chroms(self):
            return self.reader.chroms()

        def info(self):
            return self.reader.info()

        def values(self, chrom, start, end, **kwargs):
            assert kwargs == {"missing": 0.0}  # No zoom summaries or approximate binning.
            calls.append(end - start)
            return self.reader.values(chrom, start, end, **kwargs)

        def close(self):
            self.reader.close()

    monkeypatch.setattr(pybigtools, "open", ObservedReader)
    queries, _ = backend.prepare_window_queries(["1"], [0], [32], [0], [0], 4, 32)
    actual = backend.read_pybigtools_queries(signal, queries, 1, 4, agg, max_raw_query_bases=cap)
    expected, _ = interval_reference(signal, ["1"], [0], [32], [0], [0], 4, 32, agg)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert max(calls) <= cap
    assert sum(calls) == 32


@pytest.mark.parametrize("fail", [False, True])
def test_construction_batch_bed_and_reader_are_cleaned_up_even_on_lazy_failure(signal, monkeypatch, fail):
    opened = pybigtools.open
    paths, closed, sizes = [], [], []

    class ObservedReader:
        def __init__(self, path):
            self.reader = opened(path)

        @property
        def is_bigwig(self):
            return self.reader.is_bigwig

        def records(self, *args):
            return self.reader.records(*args)

        def chroms(self):
            return self.reader.chroms()

        def info(self):
            return self.reader.info()

        def average_over_bed(self, path, **kwargs):
            paths.append(Path(path))
            sizes.append(len(Path(path).read_text().splitlines()))
            values = self.reader.average_over_bed(path, **kwargs)
            yield next(values)
            if fail:
                raise OSError("synthetic lazy read failure")
            yield from values

        def close(self):
            self.reader.close()
            closed.append(True)

    monkeypatch.setattr(pybigtools, "open", ObservedReader)
    args = (signal, ["chr1"] * 5, [100, 0, 40, 80, 12], [110, 8, 60, 90, 15], [0] * 5, [0] * 5, 1, 32, "mean")
    if fail:
        with pytest.raises(RuntimeError, match="synthetic lazy read failure"):
            read_bigwig_for_windows(*args)
    else:
        actual, _ = read_bigwig_for_windows(*args)
        expected, _ = interval_reference(*args)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        assert sizes == [5]
    assert closed == [True]
    assert paths and all(not path.exists() for path in paths)
    assert max(sizes) == 5


def test_default_reader_closes_handle_on_query_failure(signal, monkeypatch):
    opened = pybigtools.open
    closed = []

    class FailingReader:
        def __init__(self, path):
            self.reader = opened(str(path))

        @property
        def is_bigwig(self):
            return self.reader.is_bigwig

        def records(self, *args):
            return self.reader.records(*args)

        def chroms(self):
            return self.reader.chroms()

        def info(self):
            return self.reader.info()

        def values(self, *args, **kwargs):
            raise OSError("synthetic raw read failure")

        def close(self):
            self.reader.close()
            closed.append(True)

    monkeypatch.setattr(pybigtools, "open", FailingReader)
    with pytest.raises(RuntimeError, match="synthetic raw read failure"):
        read_bigwig_for_windows(signal, ["chr1"], [0], [32], [0], [0], 4, 32, "mean")
    assert closed == [True]


@pytest.mark.parametrize("agg", ["mean", "sum"])
@pytest.mark.parametrize("bins", [1, 5])
def test_100bp_signal10_in_500bp_window_and_uncovered_zero(tmp_path, agg, bins):
    path = tmp_path / "hundred-bases.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 1000)])
        bw.addEntries(["chr1"], [100], ends=[200], values=[10.0])
    args = (path, ["chr1", "chr1"], [0, 500], [500, 1000], [0, 0], [0, 0], bins, 500, agg)
    actual, mask = read_bigwig_for_windows(*args)
    expected = [[2.0], [0.0]] if bins == 1 else [[0.0, 10.0, 0.0, 0.0, 0.0], [0.0] * 5]
    expected = np.array(expected, dtype=np.float32) * (500 // bins if agg == "sum" else 1)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, interval_reference(*args)[0])
    assert mask.all()  # Uncovered biological bases are valid zeros, not synthetic padding.


@pytest.mark.parametrize("agg", ["mean", "sum"])
def test_padding_invalidates_partial_bins_but_not_uncovered_biological_bins(signal, agg):
    actual, mask = read_bigwig_for_windows(
        signal,
        ["chr1", "chr1"],
        [72, 72],
        [96, 96],
        [4, 0],
        [4, 8],
        4,
        32,
        agg,
    )
    np.testing.assert_array_equal(actual, np.zeros((2, 4), dtype=np.float32))
    np.testing.assert_array_equal(mask, [[False, True, True, False], [True, True, True, False]])
