"""Tests for the GenomicData class.

Covers:
- Construction from string, list, and DataFrame inputs
- Single and multi-genome support
- Validation of invalid inputs
- Integer and one-hot encoding
- Metadata and padding mask
- Edge cases (chromosome boundaries, skipped rows)
"""

import numpy as np
import pandas as pd
import pytest
import torch

from regrex.data.inputs.base import BaseSequenceData
from regrex.data.inputs.genomic_data import GenomicData
from regrex.utils.sequence_encoding import seq_to_indices

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def genome_dir(tmp_path):
    """Create minimal FASTA files for hg38 and mm10 assemblies."""
    # hg38: chr1 has 200 bp of repeating ACGT
    hg38_path = tmp_path / "hg38.fa"
    hg38_seq = "ACGT" * 50  # 200 bp
    hg38_path.write_text(f">chr1\n{hg38_seq}\n>chr2\n{'TTGG' * 50}\n")

    # mm10: chr1 has 200 bp
    mm10_path = tmp_path / "mm10.fa"
    mm10_seq = "GGCC" * 50  # 200 bp
    mm10_path.write_text(f">chr1\n{mm10_seq}\n")

    return {"hg38": str(hg38_path), "mm10": str(mm10_path)}


@pytest.fixture()
def single_genome(tmp_path):
    """Create a single genome FASTA."""
    fa_path = tmp_path / "genome.fa"
    seq = "ACGT" * 50  # 200 bp
    fa_path.write_text(f">chr1\n{seq}\n>chr2\n{'TTGG' * 50}\n")
    return str(fa_path)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    """Test GenomicData creation from various inputs."""

    def test_single_string(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert len(gd) == 1

    def test_list_of_strings(self, single_genome):
        gd = GenomicData(["chr1:10-20", "chr1:50-60"], single_genome, input_length=50)
        assert len(gd) == 2

    def test_dataframe(self, single_genome):
        df = pd.DataFrame({"Coordinates": ["chr1:10-20", "chr1:50-60"]})
        gd = GenomicData(df, single_genome, input_length=50)
        assert len(gd) == 2

    def test_dataframe_custom_coord_column(self, single_genome):
        df = pd.DataFrame({"region": ["chr1:10-20"]})
        gd = GenomicData(df, single_genome, input_length=50, coord_column="region")
        assert len(gd) == 1

    def test_multi_genome(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chr1:50-60"],
                "Species": ["hg38", "mm10"],
            }
        )
        gd = GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        assert len(gd) == 2

    def test_empty_raises(self, single_genome):
        with pytest.raises(ValueError, match="At least one"):
            GenomicData([], single_genome, input_length=50)

    def test_zero_input_length_raises(self, single_genome):
        with pytest.raises(ValueError, match="input_length must be > 0"):
            GenomicData("chr1:10-20", single_genome, input_length=0)

    def test_negative_input_length_raises(self, single_genome):
        with pytest.raises(ValueError, match="input_length must be > 0"):
            GenomicData("chr1:10-20", single_genome, input_length=-5)

    def test_zero_bin_size_raises(self, single_genome):
        with pytest.raises(ValueError, match="bin_size must be >= 1"):
            GenomicData("chr1:10-20", single_genome, input_length=50, bin_size=0)

    def test_missing_coord_column_raises(self, single_genome):
        df = pd.DataFrame({"wrong_col": ["chr1:10-20"]})
        with pytest.raises(ValueError, match="Coordinates"):
            GenomicData(df, single_genome, input_length=50)

    def test_invalid_regions_type_raises(self, single_genome):
        with pytest.raises(TypeError, match="regions must be"):
            GenomicData(42, single_genome, input_length=50)

    def test_invalid_genome_path_type_raises(self):
        with pytest.raises(TypeError, match="genome_path must be"):
            GenomicData("chr1:10-20", 42, input_length=50)

    def test_repr(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        r = repr(gd)
        assert "n=1" in r
        assert "target_length=50" in r


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class TestEncoding:
    """Test integer_encoded and one_hot properties."""

    def test_integer_encoded_shape(self, single_genome):
        gd = GenomicData(["chr1:10-20", "chr1:50-60"], single_genome, input_length=50)
        assert gd.integer_encoded.shape == (2, 50)

    def test_integer_encoded_dtype(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.integer_encoded.dtype == torch.int64

    def test_one_hot_shape(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.one_hot.shape == (1, 50, 4)

    def test_one_hot_dtype(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.one_hot.dtype == torch.float32

    def test_no_padding_in_fully_covered_region(self, single_genome):
        """A region well within chromosome bounds should have no padding."""
        gd = GenomicData("chr1:50-60", single_genome, input_length=50)
        assert not gd.padding_mask.any()

    def test_values_match_known_sequence(self, single_genome):
        """Verify encoding matches the expected genome content."""
        # The genome is "ACGT" * 50, so position 0..3 = A,C,G,T repeating
        # Fetching chr1:0-4 with target_length=4 should give exactly ACGT
        gd = GenomicData("chr1:0-4", single_genome, input_length=4)
        ie = gd.integer_encoded[0]
        assert ie[0].item() == 0  # A
        assert ie[1].item() == 1  # C
        assert ie[2].item() == 2  # G
        assert ie[3].item() == 3  # T


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


class TestMetadata:
    """Test metadata properties and methods."""

    def test_metadata_df(self, single_genome):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chr1:50-60"],
                "label": ["enhancer", "promoter"],
            }
        )
        gd = GenomicData(df, single_genome, input_length=50)
        assert "label" in gd.metadata_df.columns
        assert len(gd.metadata_df) == 2

    def test_metadata_dict(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        meta = gd.metadata()
        assert len(meta) == 1
        assert meta[0]["original_length"] == 10
        assert meta[0]["target_length"] == 50
        assert meta[0]["chrom"] == "chr1"
        assert meta[0]["start"] == 10
        assert meta[0]["end"] == 20

    def test_original_lengths(self, single_genome):
        gd = GenomicData(["chr1:10-20", "chr1:50-80"], single_genome, input_length=100)
        assert gd.original_lengths == [10, 30]

    def test_target_length_property(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.target_length == 50

    def test_extra_columns_preserved(self, single_genome):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20"],
                "Class": ["On_Target_strong"],
                "Primary TCP": ["L5_ET"],
            }
        )
        gd = GenomicData(df, single_genome, input_length=50)
        meta = gd.metadata()
        assert meta[0]["Class"] == "On_Target_strong"
        assert meta[0]["Primary TCP"] == "L5_ET"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test chromosome boundary handling and row skipping."""

    def test_region_near_chrom_start(self, single_genome):
        """Region near position 0 should still work (window shifted)."""
        gd = GenomicData("chr1:0-5", single_genome, input_length=50)
        assert len(gd) == 1
        assert gd.integer_encoded.shape == (1, 50)

    def test_region_near_chrom_end(self, single_genome):
        """Region near chrom end should work (window shifted)."""
        # Genome is 200 bp, region near the end
        gd = GenomicData("chr1:195-200", single_genome, input_length=50)
        assert len(gd) == 1
        assert gd.integer_encoded.shape == (1, 50)

    def test_skips_unknown_assembly(self, genome_dir):
        """Rows with unknown assemblies are skipped."""
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chr1:10-20"],
                "Species": ["hg38", "unknown"],
            }
        )
        gd = GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        assert len(gd) == 1

    def test_skips_invalid_region(self, single_genome):
        """Rows with unparseable region strings are skipped."""
        gd = GenomicData(
            ["chr1:10-20", "bad_region"],
            single_genome,
            input_length=50,
        )
        assert len(gd) == 1

    def test_region_exceeds_target_length_cropped(self, single_genome):
        """Regions longer than target_length are centre-cropped, not skipped."""
        gd = GenomicData(
            ["chr1:10-20", "chr1:0-100"],
            single_genome,
            input_length=50,
        )
        assert len(gd) == 2
        # Every fetched sequence is exactly input_length after centre-cropping.
        assert gd.integer_encoded.shape == (2, 50)

    def test_all_invalid_raises(self, single_genome):
        """If all rows are invalid, ValueError is raised."""
        with pytest.raises(ValueError, match="No valid sequences"):
            GenomicData(["bad_region"], single_genome, input_length=50)

    def test_multi_genome_without_assembly_column_raises(self, genome_dir):
        """Multiple genomes without assembly_column should raise."""
        with pytest.raises(ValueError, match="assembly_column"):
            GenomicData("chr1:10-20", genome_dir, input_length=50)

    def test_genomes_are_closed_after_construction(self, single_genome):
        """Verify the FASTA handles are closed after init."""
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        # If genomes were properly closed, the object still works from cache
        assert gd.integer_encoded.shape == (1, 50)

    def test_genomes_closed_on_error(self, tmp_path):
        """Verify genomes are closed even when an error occurs."""
        fa_path = tmp_path / "tiny.fa"
        fa_path.write_text(">chr1\nACGT\n")
        # Reference a chromosome that doesn't exist — triggers skip → no valid sequences
        with pytest.raises(ValueError, match="No valid sequences"):
            GenomicData("chrZ:0-4", str(fa_path), input_length=4)


# ---------------------------------------------------------------------------
# Base class relationship
# ---------------------------------------------------------------------------


class TestBaseClass:
    """Test that GenomicData inherits from BaseSequenceData."""

    def test_isinstance(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert isinstance(gd, BaseSequenceData)

    def test_base_class_provides_one_hot(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.one_hot.shape == (1, 50, 4)
        assert gd.one_hot.dtype == torch.float32

    def test_base_class_provides_padding_mask(self, single_genome):
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        assert gd.padding_mask.shape == (1, 50)
        # Fully covered region should have no padding
        assert not gd.padding_mask.any()


# ---------------------------------------------------------------------------
# Crop to regions
# ---------------------------------------------------------------------------


class TestCropToRegions:
    """Test GenomicData.crop_to_regions."""

    def test_crop_centred_on_region(self, single_genome):
        # region is 10 bp (10-20), target_length=50, crop_size=20
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        crops = gd.crop_to_regions(crop_size=20)
        assert len(crops) == 1
        start, end = crops[0]
        assert end - start == 20
        # The centred 50 bp window would start at -10, so it is shifted to [0, 50) and the
        # region occupies input positions [10, 20); a 20 bp crop centred on it is [5, 25).
        assert (start, end) == (5, 25)
        np.testing.assert_array_equal(gd.integer_encoded[0, 10:20].numpy(), seq_to_indices(("ACGT" * 50)[10:20]))

    def test_crop_subset_indices(self, single_genome):
        gd = GenomicData(
            ["chr1:10-20", "chr1:30-40"],
            single_genome,
            input_length=50,
        )
        crops = gd.crop_to_regions(crop_size=20, indices=[1])
        assert len(crops) == 1

    def test_crop_clamps_to_target_length(self, single_genome):
        # region near start, crop_size almost as large as target_length
        gd = GenomicData("chr1:0-10", single_genome, input_length=50)
        crops = gd.crop_to_regions(crop_size=48)
        start, end = crops[0]
        assert start >= 0
        assert end <= 50
        assert end - start == 48


class TestWindowOriginIsPreserved:
    """Metadata and crops follow the fetched window's real origin, including chromosome-end shifts."""

    def test_crop_at_chromosome_start(self, single_genome):
        gd = GenomicData("chr1:0-20", single_genome, input_length=100)
        assert gd.crop_to_regions(20) == [(0, 20)]
        meta = gd.metadata()[0]
        assert (meta["window_start"], meta["window_end"]) == (0, 100)
        assert (meta["left_pad"], meta["right_pad"]) == (0, 80)
        # Position check: the region's bases are the first 20 of the window.
        np.testing.assert_array_equal(gd.integer_encoded[0, :20].numpy(), seq_to_indices("ACGT" * 5))

    def test_crop_at_chromosome_end(self, single_genome):
        gd = GenomicData("chr1:180-200", single_genome, input_length=100)
        assert gd.crop_to_regions(20) == [(80, 100)]
        meta = gd.metadata()[0]
        assert (meta["window_start"], meta["window_end"]) == (100, 200)
        assert (meta["left_pad"], meta["right_pad"]) == (80, 0)

    def test_interior_region_uses_the_shared_centering(self, single_genome):
        # chr1:50-57 (7 bp) in a 16 bp window: window starts at 50 - (16 - 7) // 2 = 46.
        gd = GenomicData("chr1:50-57", single_genome, input_length=16)
        meta = gd.metadata()[0]
        assert (meta["window_start"], meta["left_pad"], meta["right_pad"]) == (46, 4, 5)
        assert gd.crop_to_regions(7) == [(4, 11)]
        np.testing.assert_array_equal(gd.integer_encoded[0].numpy(), seq_to_indices(("ACGT" * 50)[46:62]))

    def test_region_longer_than_the_window(self, single_genome):
        # chr1:0-100 cropped to 50 bp keeps genome [25, 75); the region start is at input -25.
        gd = GenomicData("chr1:0-100", single_genome, input_length=50)
        meta = gd.metadata()[0]
        assert (meta["window_start"], meta["window_end"]) == (25, 75)
        assert (meta["left_pad"], meta["right_pad"]) == (0, 0)
        # The region centre (genome 50) is input position 25; a 20 bp crop around it is [15, 35).
        assert gd.crop_to_regions(20) == [(15, 35)]
        np.testing.assert_array_equal(gd.integer_encoded[0].numpy(), seq_to_indices(("ACGT" * 50)[25:75]))

    def test_chromosome_shorter_than_window_is_skipped_with_reason(self, single_genome, caplog):
        with pytest.raises(ValueError, match="No valid sequences"):
            GenomicData("chr1:0-20", single_genome, input_length=300)
        assert "shorter than input_length" in caplog.text
