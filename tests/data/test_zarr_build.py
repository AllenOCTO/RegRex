"""
Focused unit tests for zarr_build.py
Tests cover critical functionality without excessive edge cases.
"""

import shutil
import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyBigWig
import pytest
import zarr
from pyfaidx import Fasta

from enhancerdesigner.data.zarr_build import (
    adjust_window_to_length,
    bigwig_bins_strict,
    choose_agg,
    seq_to_indices,
    to_one_hot,
    write_species,
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files"""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


class TestSequenceEncoding:
    """Test sequence encoding and one-hot conversion"""

    def test_seq_to_indices_basic(self):
        """Test basic ACGT encoding"""
        assert np.array_equal(seq_to_indices("ACGT"), [0, 1, 2, 3])
        assert np.array_equal(seq_to_indices("acgt"), [0, 1, 2, 3])

    def test_seq_to_indices_special_chars(self):
        """Test N and padding character encoding"""
        assert seq_to_indices("N")[0] == 4  # N -> 4
        assert seq_to_indices(".")[0] == 5  # . -> 5 (padding)

    def test_one_hot_acgt(self):
        """Test one-hot encoding for standard bases"""
        indices = np.array([0, 1, 2, 3], dtype=np.uint8)
        result = to_one_hot(indices)
        expected = np.eye(4, dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_one_hot_padding(self):
        """Test that padding becomes uniform distribution"""
        indices = np.array([5], dtype=np.uint8)  # Padding character
        result = to_one_hot(indices)
        np.testing.assert_allclose(result[0], [0.25, 0.25, 0.25, 0.25])

    def test_one_hot_n(self):
        """Test that N becomes all zeros"""
        indices = np.array([4], dtype=np.uint8)  # N
        result = to_one_hot(indices)
        np.testing.assert_array_equal(result[0], [0, 0, 0, 0])


class TestWindowAdjustment:
    """Test window adjustment and padding logic"""

    def test_no_adjustment_needed(self):
        """Test window that's already the correct length"""
        start, end, lpad, rpad, success = adjust_window_to_length("chr1", 1000, 2000, 1000, 10000)
        assert success
        assert (start, end, lpad, rpad) == (1000, 2000, 0, 0)

    def test_extend_and_center(self):
        """Test extending a window while maintaining center"""
        start, end, lpad, rpad, success = adjust_window_to_length("chr1", 1000, 1500, 1000, 10000)
        assert success
        assert end - start == 1000
        assert lpad == 0 and rpad == 0
        assert (start + end) // 2 == 1250  # Original center preserved

    def test_boundary_padding(self):
        """Test padding when window extends beyond chromosome"""
        start, end, lpad, rpad, success = adjust_window_to_length("chr1", 100, 600, 1000, 10000)
        assert success
        assert (end - start) + lpad + rpad == 1000
        assert lpad > 0 and start == 0

    def test_short_chromosome(self):
        """Test handling chromosomes shorter than window size"""
        start, end, lpad, rpad, success = adjust_window_to_length("chr1", 10, 20, 1000, 100)
        assert success
        assert (end - start) + lpad + rpad == 1000
        assert start == 0 and end == 100


class TestBigWigBinning:
    """Test BigWig binning logic"""

    def test_missing_chromosome_handling(self):
        """Test graceful handling of missing chromosomes"""
        mock_bw = Mock()
        mock_bw.chroms.return_value = {"chr1": 10000}

        vals, mask = bigwig_bins_strict(mock_bw, "chr2", 0, 1000, 10, np.nanmean, require_chrom=False)

        assert len(vals) == 10
        assert np.all(np.isnan(vals))
        assert np.all(mask == 0)

    def test_chr_variant_remapping(self):
        """Test automatic chr/nochr remapping"""
        mock_bw = Mock()
        mock_bw.chroms.return_value = {"chr1": 10000}
        mock_bw.stats.return_value = [1.0] * 10

        vals, mask = bigwig_bins_strict(mock_bw, "1", 0, 1000, 10, np.nanmean)

        # Should have remapped "1" to "chr1"
        mock_bw.stats.assert_called_once_with("chr1", 0, 1000, nBins=10, type="mean")

    def test_nan_handling(self):
        """Test that NaN values are masked correctly"""
        mock_bw = Mock()
        mock_bw.chroms.return_value = {"chr1": 10000}
        mock_bw.stats.return_value = [1.0, None, 3.0]

        vals, mask = bigwig_bins_strict(mock_bw, "chr1", 0, 1000, 3, np.nanmean)

        assert vals[1] == 0.0  # NaN converted to 0
        assert mask[1] == 0.0  # Masked as missing

    def test_aggregation_functions(self):
        """Test different aggregation function selection"""
        assert choose_agg("mean") == np.nanmean
        assert choose_agg("sum") == np.nansum
        assert choose_agg("MEDIAN") == np.nanmedian

        with pytest.raises(ValueError, match="Unsupported agg"):
            choose_agg("invalid")


class TestBigWigBinningAccuracy:
    """Test binning accuracy with real BigWig files"""

    @pytest.fixture
    def test_bigwig(self, temp_dir):
        """Create a test BigWig with known values"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # 0-300: value 1.0, 300-600: value 2.0, 600-1000: value 3.0
        bw.addEntries(
            ["chr1", "chr1", "chr1", "chr1"],
            [0, 150, 300, 600],
            ends=[150, 300, 600, 1000],
            values=[7.0, 1.0, 2.0, 3.0],
        )
        bw.close()
        return bw_path

    def test_mean_binning(self, test_bigwig):
        """Test mean aggregation produces correct values"""
        bw = pyBigWig.open(str(test_bigwig))
        vals, mask = bigwig_bins_strict(bw, "chr1", 0, 900, 3, np.nanmean)

        # Each bin is 300bp: bin0=4.0, bin1=2.0, bin2=3.0
        expected = np.array([4.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        np.testing.assert_array_equal(mask, [1.0, 1.0, 1.0])
        bw.close()

    def test_sparse_data(self, temp_dir):
        """Test handling of sparse data with gaps"""
        bw_path = temp_dir / "sparse.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Only 0-200 has data, rest is gaps
        bw.addEntries(["chr1"], [0], ends=[200], values=[5.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals, mask = bigwig_bins_strict(bw, "chr1", 0, 1000, 5, np.nanmean)

        # First bin should have data, rest should be masked
        assert vals[0] == 5.0 and mask[0] == 1.0
        assert np.all(vals[1:] == 0.0) and np.all(mask[1:] == 0.0)
        bw.close()


class TestWriteSpeciesIntegration:
    """Integration test for full pipeline"""

    @pytest.fixture
    def test_files(self, temp_dir):
        """Create test FASTA, BED, and BigWig files"""
        # FASTA
        fasta_path = temp_dir / "test.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n")
            f.write("ACGT" * 50000 + "\n")
        fa = Fasta(str(fasta_path))
        fa.close()

        # BED
        bed_path = temp_dir / "test.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")
            f.write("chr1\t5000\t6000\n")

        # BigWig
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 200000)])
        bw.addEntries(["chr1", "chr1"], [0, 5000], ends=[1000, 6000], values=[1.0, 2.0])
        bw.close()

        return fasta_path, bed_path, bw_path

    def test_full_pipeline(self, temp_dir, test_files):
        """Test complete zarr building pipeline"""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        tables_dir = temp_dir / "tables"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"track": str(bw_path)},
            L=1000,
            T=10,
            B=2,
            tables_dir=tables_dir,
            agg="mean",
            store_seq_onehot=False,
        )

        # Verify structure
        assert "test" in root
        test_group = root["test"]
        assert test_group["seq"].shape == (2, 1000)
        assert test_group["target"].shape == (2, 10, 1)
        assert test_group["mask"].shape == (2, 10, 1)

        # Verify coords file
        coords = pd.read_parquet(tables_dir / "test_coords.parquet")
        assert len(coords) == 2
        assert all(col in coords.columns for col in ["chrom", "start", "end", "left_pad", "right_pad"])

    def test_window_filtering(self, temp_dir, test_files):
        """Test that invalid windows are filtered"""
        fasta_path, _, bw_path = test_files

        # BED with invalid chromosome
        bed_path = temp_dir / "bad.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")
            f.write("chr99\t0\t1000\n")

        zarr_path = temp_dir / "test.zarr"
        tables_dir = temp_dir / "tables"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"track": str(bw_path)},
            L=1000,
            T=10,
            B=2,
            tables_dir=tables_dir,
        )

        # Should only have 1 valid window
        assert root["test"]["seq"].shape[0] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
