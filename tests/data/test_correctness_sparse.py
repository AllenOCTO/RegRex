"""
Correctness tests for very sparse data with 1bp signals.
These tests verify exact mathematical correctness.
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


class TestSingleBasePairSignals:
    """Test correctness with 1bp signals (most sparse case)"""

    def test_single_bp_in_single_bin(self, temp_dir):
        """Test 1bp signal fully within one bin"""
        bw_path = temp_dir / "1bp.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # 1bp at position 150 (within bin 1: 100-200)
        bw.addEntries(["chr1"], [150], ends=[151], values=[10.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        # Bin size = 100bp
        # Bin 1 (100-200) should have: 10.0 * 1bp = 10.0
        expected = np.zeros(10, dtype=np.float32)
        expected[1] = 10.0
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_single_bp_mean_calculation(self, temp_dir):
        """Verify mean is calculated correctly for 1bp signals"""
        bw_path = temp_dir / "1bp_mean.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # 1bp signal with value 128.0 at position 50
        bw.addEntries(["chr1"], [50], ends=[51], values=[128.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1280, T=10, agg_name="mean")

        # Bin size = 128bp
        # Bin 0 (0-128): has 1bp with value 128.0
        # Mean = (128.0 * 1bp) / 128bp = 1.0
        expected = np.zeros(10, dtype=np.float32)
        expected[0] = 1.0
        np.testing.assert_allclose(vals, expected, rtol=1e-6)
        bw.close()

    def test_multiple_1bp_signals_same_bin(self, temp_dir):
        """Test multiple 1bp signals in the same bin"""
        bw_path = temp_dir / "multi_1bp.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Three 1bp signals in bin 0 (0-100)
        bw.addEntries(["chr1", "chr1", "chr1"], [10, 50, 90], ends=[11, 51, 91], values=[5.0, 10.0, 15.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        # Bin 0 should have: (5.0 + 10.0 + 15.0) * 1bp = 30.0
        expected = np.zeros(10, dtype=np.float32)
        expected[0] = 30.0
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_1bp_at_bin_boundary(self, temp_dir):
        """Test 1bp signal exactly at bin boundary"""
        bw_path = temp_dir / "boundary_1bp.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # 1bp at position 100 (start of bin 1)
        bw.addEntries(["chr1"], [100], ends=[101], values=[7.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        # Should be in bin 1 (100-200)
        expected = np.zeros(10, dtype=np.float32)
        expected[1] = 7.0
        np.testing.assert_array_equal(vals, expected)
        bw.close()


class TestVerySparseDistributed:
    """Test very sparse data distributed across many bins"""

    def test_one_bp_per_bin_distributed(self, temp_dir):
        """Test 1bp signal in every other bin"""
        bw_path = temp_dir / "distributed.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 100000)])

        # 1bp in bins 0, 2, 4, 6, 8 (every other bin)
        starts = [50, 250, 450, 650, 850]  # Middle of bins 0,2,4,6,8
        ends = [51, 251, 451, 651, 851]
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        bw.addEntries(["chr1"] * 5, starts, ends=ends, values=values)
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        # Each bin is 100bp, so sum = value * 1bp
        expected = np.array([1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_production_scale_very_sparse(self, temp_dir):
        """Test at production scale with very sparse 1bp signals"""
        L = 196608
        T = 1536
        bin_size = 128

        bw_path = temp_dir / "prod_sparse.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000000)])

        # Only 10 single-bp signals across entire 196kb window
        # Place them at specific positions we can verify
        positions = [100, 5000, 10000, 50000, 100000, 120000, 150000, 180000, 190000, 196000]
        values = [float(i + 1) for i in range(len(positions))]
        ends = [p + 1 for p in positions]

        bw.addEntries(["chr1"] * len(positions), positions, ends=ends, values=values)
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=L, T=T, agg_name="sum")

        # Verify specific bins contain expected values
        # Position 100 -> bin 0 (0-128)
        assert vals[100 // bin_size] == 1.0, f"Expected signal at bin {100 // bin_size}"

        # Position 5000 -> bin 39 (5000//128 = 39)
        assert vals[5000 // bin_size] == 2.0, f"Expected signal at bin {5000 // bin_size}"

        # Total signal should equal sum of all values
        assert np.sum(vals) == sum(values), "Total signal should match sum of inputs"

        # Should have exactly 10 non-zero bins
        assert np.sum(vals > 0) == len(positions), f"Should have {len(positions)} non-zero bins"

        bw.close()


class TestDenseDataCorrectness:
    """Test correctness with dense/overlapping signals"""

    def test_adjacent_intervals_same_bin(self, temp_dir):
        """Test adjacent (non-overlapping) intervals within one bin"""
        bw_path = temp_dir / "adjacent.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Two adjacent intervals in bin 0 (bigWig doesn't allow overlaps)
        # Interval 1: 10-50 (40bp) with value 2.0
        # Interval 2: 50-90 (40bp) with value 3.0
        bw.addEntries(["chr1", "chr1"], [10, 50], ends=[50, 90], values=[2.0, 3.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        # Bin 0 (0-100): 10-50 (40bp * 2.0) + 50-90 (40bp * 3.0)
        # Sum = 80 + 120 = 200
        expected = np.zeros(10, dtype=np.float32)
        expected[0] = 200.0
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()

    def test_dense_continuous_coverage(self, temp_dir):
        """Test dense continuous coverage (no gaps)"""
        bw_path = temp_dir / "dense.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Continuous coverage 0-1000 with value 5.0
        bw.addEntries(["chr1"], [0], ends=[1000], values=[5.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="mean")

        # All bins should have mean = 5.0
        expected = np.full(10, 5.0, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_varying_density_per_bin(self, temp_dir):
        """Test bins with different signal densities"""
        bw_path = temp_dir / "varying.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Bin 0: 1bp signal (very sparse)
        # Bin 1: 50bp signal (half)
        # Bin 2: 100bp signal (full)
        bw.addEntries(["chr1", "chr1", "chr1"], [50, 150, 200], ends=[51, 200, 300], values=[100.0, 2.0, 5.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="mean")

        # Bin 0 (0-100): 1bp * 100.0 / 100bp = 1.0
        # Bin 1 (100-200): 50bp * 2.0 / 100bp = 1.0
        # Bin 2 (200-300): 100bp * 5.0 / 100bp = 5.0
        expected = np.zeros(10, dtype=np.float32)
        expected[0] = 1.0
        expected[1] = 1.0
        expected[2] = 5.0
        np.testing.assert_allclose(vals, expected, rtol=1e-6)
        bw.close()


class TestEdgeCasesCorrectness:
    """Test mathematical correctness for edge cases"""

    def test_interval_partial_overlap_left(self, temp_dir):
        """Test interval that partially overlaps left edge of bin"""
        bw_path = temp_dir / "partial_left.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Interval 150-250 spans end of bin 1 and start of bin 2
        # Bin 1 (100-200): gets 150-200 (50bp)
        # Bin 2 (200-300): gets 200-250 (50bp)
        bw.addEntries(["chr1"], [150], ends=[250], values=[4.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        expected = np.zeros(10, dtype=np.float32)
        expected[1] = 50 * 4.0  # 200bp
        expected[2] = 50 * 4.0  # 200bp
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_interval_spans_three_bins(self, temp_dir):
        """Test interval spanning exactly 3 bins with partial overlaps"""
        bw_path = temp_dir / "three_bins.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Interval 150-450 spans bins 1, 2, 3
        # Bin 1 (100-200): gets 150-200 (50bp)
        # Bin 2 (200-300): gets 200-300 (100bp, full)
        # Bin 3 (300-400): gets 300-400 (100bp, full)
        # Bin 4 (400-500): gets 400-450 (50bp)
        bw.addEntries(["chr1"], [150], ends=[450], values=[2.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="sum")

        expected = np.zeros(10, dtype=np.float32)
        expected[1] = 50 * 2.0  # 100
        expected[2] = 100 * 2.0  # 200
        expected[3] = 100 * 2.0  # 200
        expected[4] = 50 * 2.0  # 100
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_max_min_with_sparse_signals(self, temp_dir):
        """Test max/min aggregation with sparse 1bp signals"""
        bw_path = temp_dir / "max_min_sparse.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Multiple 1bp signals with different values in bin 0
        bw.addEntries(
            ["chr1", "chr1", "chr1", "chr1"], [10, 30, 50, 70], ends=[11, 31, 51, 71], values=[5.0, 10.0, 3.0, 8.0]
        )
        bw.close()

        bw = pyBigWig.open(str(bw_path))

        # Max should be 10.0
        vals_max = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="max")
        expected_max = np.zeros(10, dtype=np.float32)
        expected_max[0] = 10.0
        np.testing.assert_array_equal(vals_max, expected_max)

        # Min should be 3.0
        vals_min = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=1000, T=10, agg_name="min")
        expected_min = np.zeros(10, dtype=np.float32)
        expected_min[0] = 3.0
        np.testing.assert_array_equal(vals_min, expected_min)

        bw.close()


class TestGroundTruthComparison:
    """Compare against manually calculated ground truth"""

    def test_known_region_ground_truth(self, temp_dir):
        """Test against manually calculated expected values"""
        bw_path = temp_dir / "ground_truth.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])

        # Create known pattern:
        # 0-50: value 2.0
        # 100-180: value 5.0
        # 300-320: value 10.0
        bw.addEntries(["chr1", "chr1", "chr1"], [0, 100, 300], ends=[50, 180, 320], values=[2.0, 5.0, 10.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))

        # Window 0-400, 4 bins of 100bp each
        vals = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=400, T=4, agg_name="sum")

        # Manual calculation:
        # Bin 0 (0-100): 0-50 contributes 50bp * 2.0 = 100
        # Bin 1 (100-200): 100-180 contributes 80bp * 5.0 = 400
        # Bin 2 (200-300): no signal = 0
        # Bin 3 (300-400): 300-320 contributes 20bp * 10.0 = 200
        expected = np.array([100.0, 400.0, 0.0, 200.0], dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)

        # Also test mean
        vals_mean = bigwig_bins_intervals(bw=bw, chrom="chr1", start=0, end=400, T=4, agg_name="mean")
        expected_mean = np.array([1.0, 4.0, 0.0, 2.0], dtype=np.float32)
        np.testing.assert_array_equal(vals_mean, expected_mean)

        bw.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
