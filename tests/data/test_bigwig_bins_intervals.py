"""
Comprehensive tests for interval-based bigWig binning.

These tests ensure the new bigwig_bins_intervals() function:
1. Correctly handles sparse bigWig files (the main issue with bw.stats())
2. Treats missing data as 0
3. Accurately computes sum/mean/max/min/cov aggregations
4. Handles edge cases (bin boundaries, missing chromosomes, etc.)
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyBigWig
import pytest

from enhancerdesigner.data.zarr_build import bigwig_bins_intervals


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files"""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


class TestIntervalBasedBinning:
    """Core tests for interval-based binning logic"""

    @pytest.fixture
    def simple_bigwig(self, temp_dir):
        """Create a simple test BigWig with known values"""
        bw_path = temp_dir / "simple.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        # 0-300: value 1.0, 300-600: value 2.0, 600-900: value 3.0
        bw.addEntries(
            ["chr1", "chr1", "chr1"],
            [0, 300, 600],
            ends=[300, 600, 900],
            values=[1.0, 2.0, 3.0],
        )
        bw.close()
        return bw_path

    def test_mean_aggregation(self, simple_bigwig):
        """Test mean aggregation produces correct values"""
        bw = pyBigWig.open(str(simple_bigwig))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=900, T=3, agg_name="mean")

        # Each bin is 300bp: bin0=1.0, bin1=2.0, bin2=3.0
        expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()

    def test_sum_aggregation(self, simple_bigwig):
        """Test sum aggregation (area under curve)"""
        bw = pyBigWig.open(str(simple_bigwig))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=900, T=3, agg_name="sum")

        # Each bin is 300bp: sum = value * 300bp
        expected = np.array([300.0, 600.0, 900.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()

    def test_max_aggregation(self, temp_dir):
        """Test max aggregation"""
        bw_path = temp_dir / "max_test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Multiple intervals per bin with different values
        bw.addEntries(
            ["chr1", "chr1", "chr1", "chr1"],
            [0, 100, 200, 600],
            ends=[50, 150, 250, 700],
            values=[1.0, 5.0, 2.0, 3.0],
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="max")

        # Bin 0 (0-200): max(1.0, 5.0) = 5.0
        # Bin 1 (200-400): max(2.0) = 2.0
        # Bin 2 (400-600): no data = 0.0
        # Bin 3 (600-800): max(3.0) = 3.0
        # Bin 4 (800-1000): no data = 0.0
        expected = np.array([5.0, 2.0, 0.0, 3.0, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_min_aggregation(self, temp_dir):
        """Test min aggregation"""
        bw_path = temp_dir / "min_test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        bw.addEntries(
            ["chr1", "chr1", "chr1"],
            [0, 100, 600],
            ends=[50, 150, 700],
            values=[5.0, 1.0, 3.0],
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="min")

        # Bin 0 (0-200): min(5.0, 1.0) = 1.0
        # Bin 1 (200-400): no data = 0.0
        # Bin 2 (400-600): no data = 0.0
        # Bin 3 (600-800): min(3.0) = 3.0
        # Bin 4 (800-1000): no data = 0.0
        expected = np.array([1.0, 0.0, 0.0, 3.0, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_cov_aggregation(self, temp_dir):
        """Test coverage aggregation (fraction of bin covered)"""
        bw_path = temp_dir / "cov_test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Bin 0 (0-200): 150bp covered (0-50, 100-200) = 75%
        # Bin 1 (200-400): 200bp covered (full) = 100%
        # Bin 2 (400-600): 100bp covered (500-600) = 50%
        bw.addEntries(
            ["chr1", "chr1", "chr1", "chr1"],
            [0, 100, 200, 500],
            ends=[50, 200, 400, 600],
            values=[1.0, 1.0, 1.0, 1.0],
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="cov")

        # Bin size = 200bp
        expected = np.array([0.75, 1.0, 0.5, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()


class TestSparseDataHandling:
    """Critical tests for sparse bigWig handling - the main motivation for this change"""

    @pytest.fixture
    def sparse_bigwig(self, temp_dir):
        """Create a sparse bigWig like the problematic cutsite files"""
        bw_path = temp_dir / "sparse.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr15", 50000000)])
        # Only a small region has signal (like cutsite data)
        # chr15:44711469-44711500 area
        bw.addEntries(
            ["chr15"],
            [44711469],
            ends=[44711500],
            values=[5.0],
        )
        bw.close()
        return bw_path

    def test_sparse_region_with_signal(self, sparse_bigwig):
        """Test that signal is correctly captured in sparse regions"""
        bw = pyBigWig.open(str(sparse_bigwig))

        # Window that contains the signal
        # Use 128bp bins (matching your production setup)
        window_start = 44711400
        window_end = 44711400 + 1536  # 1536bp window
        T = 1536 // 128  # 12 bins of 128bp each

        vals = bigwig_bins_intervals(bw=bw, chrom="chr15", start=window_start, end=window_end, T=T, agg_name="mean")

        # Signal is at 44711469-44711500 (31bp)
        # That's in bin 0 (44711400-44711528)
        # Should see non-zero signal in at least one bin
        assert np.any(vals > 0), "Expected non-zero signal in sparse region"
        assert vals[0] > 0, "Signal should be in first bin"

        bw.close()

    def test_sparse_region_without_signal(self, sparse_bigwig):
        """Test that regions without signal correctly return zeros"""
        bw = pyBigWig.open(str(sparse_bigwig))

        # Window far from the signal
        vals = bigwig_bins_intervals(bw=bw, chrom="chr15", start=1000000, end=1000000 + 1536, T=12, agg_name="mean")

        # Should be all zeros
        expected = np.zeros(12, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)

        bw.close()

    def test_completely_empty_bigwig(self, temp_dir):
        """Test bigWig with header but no data"""
        bw_path = temp_dir / "empty.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        # No data added
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="mean")

        # Should return all zeros, not None
        expected = np.zeros(10, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()


class TestBinBoundaryHandling:
    """Test correct handling of intervals crossing bin boundaries"""

    def test_interval_spans_single_bin(self, temp_dir):
        """Test interval completely within one bin"""
        bw_path = temp_dir / "single_bin.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # 50-150 fully in bin 0 (0-200)
        bw.addEntries(["chr1"], [50], ends=[150], values=[2.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="sum")

        # Bin 0 should have sum = 2.0 * 100bp = 200.0
        assert vals[0] == 200.0
        assert np.all(vals[1:] == 0.0)
        bw.close()

    def test_interval_spans_multiple_bins(self, temp_dir):
        """Test interval crossing multiple bin boundaries"""
        bw_path = temp_dir / "multi_bin.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Interval from 150-450 spans bins 0,1,2 (200bp each)
        # Bin 0 (0-200): 50bp
        # Bin 1 (200-400): 200bp (full)
        # Bin 2 (400-600): 50bp
        bw.addEntries(["chr1"], [150], ends=[450], values=[1.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="sum")

        expected = np.array([50.0, 200.0, 50.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()

    def test_interval_at_bin_boundary(self, temp_dir):
        """Test interval that exactly aligns with bin boundaries"""
        bw_path = temp_dir / "boundary.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Exactly bin 1 (200-400)
        bw.addEntries(["chr1"], [200], ends=[400], values=[3.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="sum")

        expected = np.array([0.0, 600.0, 0.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()


class TestChromosomeHandling:
    """Test chromosome name handling and missing chromosome cases"""

    def test_missing_chromosome_require_false(self, temp_dir):
        """Test missing chromosome returns zeros when require_chrom=False"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(
            bw=bw,
            chrom="chr99",
            start=0,
            end=1000,
            T=10,
            agg_name="mean",
            require_chrom=False,
        )

        expected = np.zeros(10, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_missing_chromosome_require_true(self, temp_dir):
        """Test missing chromosome raises error when require_chrom=True"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        with pytest.raises(ValueError, match="bigWig missing contig"):
            bigwig_bins_intervals(
                bw=bw,
                chrom="chr99",
                start=0,
                end=1000,
                T=10,
                agg_name="mean",
                require_chrom=True,
            )
        bw.close()

    def test_chr_nochr_variant_remapping(self, temp_dir):
        """Test automatic chr/nochr remapping"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.addEntries(["chr1"], [0], ends=[1000], values=[2.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="1", start=0, end=1000, T=10, agg_name="mean")

        # Should have remapped "1" to "chr1" and found data
        expected = np.full(10, 2.0, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()


class TestInputValidation:
    """Test input validation and error handling"""

    def test_invalid_aggregation_method(self, temp_dir):
        """Test invalid aggregation method raises error"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        with pytest.raises(ValueError, match="Unsupported agg_name"):
            bigwig_bins_intervals(
                bw=bw,
                chrom="chr1",
                start=0,
                end=1000,
                T=10,
                agg_name="invalid",  # type: ignore
            )
        bw.close()

    def test_window_not_divisible_by_bins(self, temp_dir):
        """Test error when window length not divisible by T"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        with pytest.raises(ValueError, match="not divisible"):
            bigwig_bins_intervals(
                bw=bw,
                chrom="chr1",
                start=0,
                end=1000,
                T=7,
                agg_name="mean",  # 1000/7 not clean
            )
        bw.close()

    def test_invalid_interval_coordinates(self, temp_dir):
        """Test error for invalid start/end coordinates"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.close()

        bw = pyBigWig.open(str(bw_path))

        # End > chromosome length
        with pytest.raises(ValueError, match="Invalid interval"):
            bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=20000, T=10, agg_name="mean")

        # Start >= end
        with pytest.raises(ValueError, match="Invalid interval"):
            bigwig_bins_intervals(bw=bw, chrom="chr1", start=1000, end=1000, T=10, agg_name="mean")

        bw.close()


class TestProduction128bpBins:
    """Test with production settings: 196,608bp windows, 128bp bins"""

    def test_production_scale_binning(self, temp_dir):
        """Test binning at production scale (L=196608, bin_size=128)"""
        L = 196608
        bin_size = 128
        T = L // bin_size  # 1536 bins

        bw_path = temp_dir / "production.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000000)])

        # Add some signal in the middle
        signal_start = L // 2
        signal_end = signal_start + 1000
        bw.addEntries(["chr1"], [signal_start], ends=[signal_end], values=[10.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=L, T=T, agg_name="mean")

        # Verify shape
        assert vals.shape == (T,)

        # Verify signal is present
        assert np.any(vals > 0), "Expected signal in production-scale binning"

        # Verify most bins are zero (sparse)
        zero_bins = np.sum(vals == 0)
        assert zero_bins > T * 0.9, "Most bins should be zero in sparse data"

        bw.close()

    def test_multiple_signals_128bp_bins(self, temp_dir):
        """Test multiple signal regions with 128bp binning"""
        L = 196608
        bin_size = 128
        T = L // bin_size

        bw_path = temp_dir / "multi_signal.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000000)])

        # Add multiple signal regions
        bw.addEntries(
            ["chr1", "chr1", "chr1"],
            [1000, 50000, 150000],
            ends=[1500, 50500, 150500],
            values=[5.0, 10.0, 15.0],
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=L, T=T, agg_name="mean")

        # All three signal regions should be present
        signal_bins = np.sum(vals > 0)
        assert signal_bins >= 3, "Should detect at least 3 bins with signal"

        bw.close()


class TestComparisonWithStats:
    """Compare interval-based binning with stats() where stats() works"""

    def test_dense_region_comparison(self, temp_dir):
        """Compare with bw.stats() in a dense region where both should work"""
        bw_path = temp_dir / "dense.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Dense coverage
        bw.addEntries(
            ["chr1", "chr1", "chr1", "chr1", "chr1"],
            [0, 200, 400, 600, 800],
            ends=[200, 400, 600, 800, 1000],
            values=[1.0, 2.0, 3.0, 4.0, 5.0],
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))

        # Get results from both methods
        vals_intervals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="mean")

        vals_stats = bw.stats("chr1", 0, 1000, nBins=5, type="mean")
        vals_stats = np.array([0.0 if v is None else v for v in vals_stats], dtype=np.float32)

        # Results should be very close (allowing for minor floating point differences)
        np.testing.assert_allclose(vals_intervals, vals_stats, rtol=1e-5)

        bw.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
