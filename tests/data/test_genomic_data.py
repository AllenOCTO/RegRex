"""Tests for the GenomicData class.

Covers:
- Construction from string, list, and DataFrame inputs
- Single and multi-genome support
- Validation of invalid inputs
- Integer and one-hot encoding
- Metadata and padding mask
- Edge cases (chromosome boundaries, unfetchable rows raise with row context)
"""

import numpy as np
import pandas as pd
import pytest
import torch

import regrex.data.inputs.genomic_data as genomic_data_module
from regrex.data.inputs.base import BaseSequenceData
from regrex.data.inputs.genomic_data import GenomicData, GenomicRegionError, unfetchable_rows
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
    """Test chromosome boundary handling."""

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

    def test_region_exceeds_target_length_cropped(self, single_genome):
        """Regions longer than target_length are centre-cropped, not rejected."""
        gd = GenomicData(
            ["chr1:10-20", "chr1:0-100"],
            single_genome,
            input_length=50,
        )
        assert len(gd) == 2
        # Every fetched sequence is exactly input_length after centre-cropping.
        assert gd.integer_encoded.shape == (2, 50)

    def test_region_overlapping_chrom_end_is_shifted_not_rejected(self, single_genome):
        """A region that runs past the chromosome end is shifted inside the chromosome, not rejected."""
        gd = GenomicData("chr1:190-260", single_genome, input_length=50)
        assert len(gd) == 1
        meta = gd.metadata()[0]
        assert (meta["window_start"], meta["window_end"]) == (150, 200)
        np.testing.assert_array_equal(gd.integer_encoded[0].numpy(), seq_to_indices(("ACGT" * 50)[150:200]))

    def test_multi_genome_without_assembly_column_raises(self, genome_dir):
        """Multiple genomes without assembly_column should raise."""
        with pytest.raises(ValueError, match="assembly_column"):
            GenomicData("chr1:10-20", genome_dir, input_length=50)

    def test_assembly_column_missing_from_frame_raises(self, genome_dir):
        df = pd.DataFrame({"Coordinates": ["chr1:10-20"]})
        with pytest.raises(ValueError, match="assembly_column 'Species'"):
            GenomicData(df, genome_dir, input_length=50, assembly_column="Species")

    def test_assembly_column_ignored_for_single_genome_path(self, single_genome):
        """With one FASTA path there is nothing to map assemblies to, as documented."""
        df = pd.DataFrame({"Coordinates": ["chr1:10-20"], "Species": ["hg38"]})
        gd = GenomicData(df, single_genome, input_length=50, assembly_column="Species")
        assert len(gd) == 1

    def test_empty_dataframe_raises(self, single_genome):
        with pytest.raises(ValueError, match="At least one region"):
            GenomicData(pd.DataFrame({"Coordinates": []}), single_genome, input_length=50)

    def test_genomes_are_closed_after_construction(self, single_genome):
        """Verify the FASTA handles are closed after init."""
        gd = GenomicData("chr1:10-20", single_genome, input_length=50)
        # If genomes were properly closed, the object still works from cache
        assert gd.integer_encoded.shape == (1, 50)

    def test_genomes_closed_on_error(self, tmp_path):
        """Verify genomes are closed even when construction raises."""
        fa_path = tmp_path / "tiny.fa"
        fa_path.write_text(">chr1\nACGT\n")
        with pytest.raises(GenomicRegionError, match="chromosome 'chrZ' is not in"):
            GenomicData("chrZ:0-4", str(fa_path), input_length=4)
        # pyfaidx holds no open handle once closed: the file can be removed and re-indexed.
        fa_path.unlink()
        (tmp_path / "tiny.fa.fai").unlink()


# ---------------------------------------------------------------------------
# Row preservation: unfetchable rows raise instead of being dropped
# ---------------------------------------------------------------------------


class TestRowPreservation:
    """Every requested row is fetched, or construction raises naming each failing row."""

    def test_unknown_assembly_raises_naming_the_row(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chr1:10-20", "chr1:10-20"],
                "Species": ["hg38", "unknown", "mm10"],
            },
            index=["a", "b", "c"],
        )
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        message = str(excinfo.value)
        assert "cannot fetch 1 of 3 requested rows" in message
        assert "row 1 (index 'b'), region 'chr1:10-20', assembly 'unknown'" in message
        assert "assembly 'unknown' is not in the provided genomes ['hg38', 'mm10']" in message
        assert "row 0" not in message
        assert "row 2" not in message

    def test_nullable_index_with_valid_regions_constructs(self, single_genome):
        """A nullable-string index with ``pd.NA`` labels never enters a boolean comparison."""
        df = pd.DataFrame(
            {"Coordinates": ["chr1:0-10", "chr1:1-11"]},
            index=pd.Index([pd.NA, "ok"], dtype="string"),
        )
        gd = GenomicData(df, single_genome, input_length=10)
        assert len(gd) == 2
        assert gd.names == ["<NA>", "ok"]
        genome = "ACGT" * 50
        np.testing.assert_array_equal(gd.integer_encoded[0].numpy(), seq_to_indices(genome[0:10]))
        np.testing.assert_array_equal(gd.integer_encoded[1].numpy(), seq_to_indices(genome[1:11]))

    def test_unparseable_region_raises_naming_the_row(self, single_genome):
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(["chr1:10-20", "bad_region", "chr2:10-20"], single_genome, input_length=50)
        message = str(excinfo.value)
        assert "cannot fetch 1 of 3 requested rows" in message
        assert "row 1, region 'bad_region': could not parse region" in message

    def test_non_string_region_raises_naming_the_row(self, single_genome):
        df = pd.DataFrame({"Coordinates": ["chr1:10-20", float("nan")]})
        with pytest.raises(GenomicRegionError, match="row 1, region nan: region must be a 'chr:start-end' string"):
            GenomicData(df, single_genome, input_length=50)

    def test_missing_chromosome_raises_with_fasta_path(self, single_genome):
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(["chrZ:10-20", "chr1:10-20"], single_genome, input_length=50)
        assert f"row 0, region 'chrZ:10-20': chromosome 'chrZ' is not in {single_genome}" in str(excinfo.value)

    def test_inverted_region_raises(self, single_genome):
        with pytest.raises(GenomicRegionError, match=r"region 'chr1:20-10': region end \(10\) must be greater"):
            GenomicData("chr1:20-10", single_genome, input_length=50)

    def test_empty_region_raises(self, single_genome):
        with pytest.raises(GenomicRegionError, match=r"region end \(10\) must be greater than its start \(10\)"):
            GenomicData("chr1:10-10", single_genome, input_length=50)

    def test_region_beyond_chromosome_end_raises(self, single_genome):
        """A region that starts past the chromosome end is not silently fetched from the last window."""
        with pytest.raises(GenomicRegionError, match="starts at or beyond the end of chromosome 'chr1' \\(200 bp\\)"):
            GenomicData("chr1:300-310", single_genome, input_length=50)

    def test_chromosome_shorter_than_window_raises_with_reason(self, single_genome):
        with pytest.raises(
            GenomicRegionError, match=r"chromosome 'chr1' \(200 bp\) is shorter than input_length \(300 bp\)"
        ):
            GenomicData("chr1:0-20", single_genome, input_length=300)

    def test_error_is_a_value_error(self, single_genome):
        with pytest.raises(ValueError):
            GenomicData("bad_region", single_genome, input_length=50)

    def test_all_failing_rows_listed_in_one_error(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chrZ:10-20", "chr1:10-20", "nope", "chr1:10-20", "chr1:50-40"],
                "Species": ["hg38", "hg38", "unknown", "mm10", "mm10", "hg38"],
            }
        )
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        message = str(excinfo.value)
        assert "cannot fetch 4 of 6 requested rows" in message
        listed = [line for line in message.splitlines() if line.startswith("  - row")]
        assert [line.split(",")[0] for line in listed] == ["  - row 1", "  - row 2", "  - row 3", "  - row 5"]
        assert "chromosome 'chrZ' is not in" in listed[0]
        assert "assembly 'unknown' is not in" in listed[1]
        assert "could not parse region" in listed[2]
        assert "region end (40) must be greater than its start (50)" in listed[3]

    def test_long_failure_list_is_capped_with_a_count(self, single_genome):
        regions = ["chr1:10-20"] + [f"chrZ:{i}-{i + 5}" for i in range(25)]
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(regions, single_genome, input_length=50)
        message = str(excinfo.value)
        assert "cannot fetch 25 of 26 requested rows" in message
        assert sum(line.startswith("  - row") for line in message.splitlines()) == 20
        assert "... and 5 more rows" in message

    def test_valid_rows_keep_count_order_names_and_sequences(self, single_genome):
        """Mixed valid geometry (interior, chromosome ends, longer and shorter than the window, duplicates)."""
        hg = "ACGT" * 50
        chr2 = "TTGG" * 50
        df = pd.DataFrame(
            {
                "Coordinates": ["chr2:10-20", "chr1:0-100", "chr1:195-200", "chr1:60-70", "chr1:0-100"],
                "Label": ["near-start", "long", "near-end", "interior", "long-again"],
            },
            index=["e1", "e2", "e3", "e4", "e5"],
        )
        gd = GenomicData(df, single_genome, input_length=50)

        assert len(gd) == 5
        assert gd.names == ["e1", "e2", "e3", "e4", "e5"]
        assert gd.metadata_df.index.tolist() == ["e1", "e2", "e3", "e4", "e5"]
        assert gd.metadata_df["Label"].tolist() == df["Label"].tolist()
        assert gd.original_lengths == [10, 100, 5, 10, 100]
        # Window origins: shifted to 0 at the start, centre-cropped to [25, 75), shifted to 150 at the
        # end, centred [40, 90) in the interior, and the duplicate reproduces its twin.
        assert [m["window_start"] for m in gd.metadata()] == [0, 25, 150, 40, 25]
        expected = [chr2[0:50], hg[25:75], hg[150:200], hg[40:90], hg[25:75]]
        for row, seq in zip(gd.integer_encoded, expected, strict=True):
            np.testing.assert_array_equal(row.numpy(), seq_to_indices(seq))
        # Fetched windows hold only real genomic bases: no fill anywhere.
        assert gd.integer_encoded.shape == (5, 50)
        assert not gd.padding_mask.any()
        assert gd.one_hot.sum().item() == 5 * 50

    def test_multi_genome_rows_stay_aligned_to_their_assembly(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chr1:10-20", "chr1:10-20", "chr1:10-20"],
                "Species": ["mm10", "hg38", "mm10"],
            },
            index=[7, 3, 9],
        )
        gd = GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        assert gd.names == ["7", "3", "9"]
        mm10, hg38 = ("GGCC" * 50)[0:50], ("ACGT" * 50)[0:50]
        for row, seq in zip(gd.integer_encoded, [mm10, hg38, mm10], strict=True):
            np.testing.assert_array_equal(row.numpy(), seq_to_indices(seq))

    def test_short_fetch_raises_with_row_context(self, single_genome, monkeypatch):
        """A fetch that returns fewer bases than input_length is an error, not a dropped row."""
        real_fetch = genomic_data_module.fetch_sequence

        def short_for_chr2(genome, chrom, start, end):
            seq = real_fetch(genome, chrom, start, end)
            return seq[:-1] if chrom == "chr2" else seq

        monkeypatch.setattr(genomic_data_module, "fetch_sequence", short_for_chr2)
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(["chr1:10-20", "chr2:10-20", "chr1:30-40"], single_genome, input_length=50)
        message = str(excinfo.value)
        assert "cannot fetch 1 of 3 requested rows" in message
        assert "row 1, region 'chr2:10-20': fetched 49 bp instead of input_length 50 bp" in message
        assert [position for position, _ in excinfo.value.failures] == [1]

    def test_fetch_error_raises_with_row_context(self, single_genome, monkeypatch):
        def failing_fetch(genome, chrom, start, end):
            msg = "simulated read failure"
            raise ValueError(msg)

        monkeypatch.setattr(genomic_data_module, "fetch_sequence", failing_fetch)
        with pytest.raises(
            GenomicRegionError, match="row 0, region 'chr1:10-20': fetch failed: simulated read failure"
        ):
            GenomicData("chr1:10-20", single_genome, input_length=50)

    def test_fetch_oserror_raises_with_row_context_and_cause(self, single_genome, monkeypatch):
        """An I/O failure while reading the FASTA is part of the same error contract."""
        real_fetch = genomic_data_module.fetch_sequence

        def failing_for_chr2(genome, chrom, start, end):
            if chrom == "chr2":
                msg = "simulated I/O failure"
                raise OSError(msg)
            return real_fetch(genome, chrom, start, end)

        monkeypatch.setattr(genomic_data_module, "fetch_sequence", failing_for_chr2)
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(["chr1:10-20", "chr2:10-20", "chr1:30-40"], single_genome, input_length=50)
        assert "row 1, region 'chr2:10-20': fetch failed: simulated I/O failure" in str(excinfo.value)
        assert excinfo.value.failures == [(1, "row 1, region 'chr2:10-20': fetch failed: simulated I/O failure")]
        assert isinstance(excinfo.value.__cause__, OSError)

    def test_failures_attribute_lists_resolution_failures_by_position(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chrZ:10-20", "chr1:10-20", "chr1:10-20", "chr1:20-10"],
                "Species": ["hg38", "unknown", "mm10", "mm10"],
            },
            index=["w", "x", "y", "z"],
        )
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(df, genome_dir, input_length=50, assembly_column="Species")
        failures = excinfo.value.failures
        assert [position for position, _ in failures] == [0, 1, 3]
        for _, reason in failures:
            assert f"  - {reason}" in str(excinfo.value)
        assert failures == unfetchable_rows(df, genome_dir, input_length=50, assembly_column="Species")


class TestUnfetchableRows:
    """The pre-check reports exactly the rows the constructor would refuse."""

    def test_empty_for_valid_input(self, single_genome):
        assert unfetchable_rows(["chr1:10-20", "chr1:0-100"], single_genome, input_length=50) == []

    def test_reports_positions_and_reasons_in_row_order(self, genome_dir):
        df = pd.DataFrame(
            {
                "Coordinates": ["chrZ:10-20", "chr1:10-20", "chr1:10-20", "chr1:20-10"],
                "Species": ["hg38", "unknown", "mm10", "mm10"],
            },
            index=["w", "x", "y", "z"],
        )
        failures = unfetchable_rows(df, genome_dir, input_length=50, assembly_column="Species")
        assert [position for position, _ in failures] == [0, 1, 3]
        assert "row 0 (index 'w')" in failures[0][1] and "chromosome 'chrZ' is not in" in failures[0][1]
        assert "row 1 (index 'x')" in failures[1][1] and "assembly 'unknown' is not in" in failures[1][1]
        assert "row 3 (index 'z')" in failures[2][1] and "region end (10) must be greater" in failures[2][1]

    def test_matches_the_constructor_error(self, single_genome):
        regions = ["chr1:10-20", "chrZ:10-20", "bad", "chr1:300-310"]
        failures = unfetchable_rows(regions, single_genome, input_length=50)
        with pytest.raises(GenomicRegionError) as excinfo:
            GenomicData(regions, single_genome, input_length=50)
        assert excinfo.value.failures == failures
        assert len(failures) == 3

    def test_removing_reported_rows_makes_construction_succeed(self, single_genome):
        df = pd.DataFrame({"Coordinates": ["chr1:10-20", "chrZ:10-20", "chr1:30-40"]}, index=["a", "b", "c"])
        keep = np.ones(len(df), dtype=bool)
        keep[[position for position, _ in unfetchable_rows(df, single_genome, input_length=50)]] = False
        gd = GenomicData(df.iloc[keep], single_genome, input_length=50)
        assert gd.names == ["a", "c"]

    def test_duplicate_index_labels_are_removed_by_position(self, single_genome):
        """The documented removal pattern keeps a valid row that shares its label with a bad one."""
        df = pd.DataFrame(
            {"Coordinates": ["chr1:0-10", "chrZ:0-10", "chr1:1-11"]},
            index=["dup", "dup", "keep"],
        )
        failures = unfetchable_rows(df, single_genome, input_length=10)
        assert [position for position, _ in failures] == [1]
        keep = np.ones(len(df), dtype=bool)
        keep[[position for position, _ in failures]] = False
        gd = GenomicData(df.iloc[keep], single_genome, input_length=10)
        assert gd.names == ["dup", "keep"]
        genome = "ACGT" * 50
        np.testing.assert_array_equal(gd.integer_encoded[0].numpy(), seq_to_indices(genome[0:10]))
        np.testing.assert_array_equal(gd.integer_encoded[1].numpy(), seq_to_indices(genome[1:11]))

    def test_nullable_index_label_is_reported(self, single_genome):
        df = pd.DataFrame(
            {"Coordinates": ["chrZ:0-10", "chr1:0-10"]},
            index=pd.Index([pd.NA, "ok"], dtype="string"),
        )
        failures = unfetchable_rows(df, single_genome, input_length=10)
        assert len(failures) == 1
        assert failures[0][0] == 0
        assert "row 0 (index <NA>), region 'chrZ:0-10': chromosome 'chrZ' is not in" in failures[0][1]
        with pytest.raises(GenomicRegionError, match="row 0 \\(index <NA>\\), region 'chrZ:0-10'"):
            GenomicData(df, single_genome, input_length=10)

    def test_input_validation_matches_constructor(self, genome_dir, single_genome):
        with pytest.raises(ValueError, match="assembly_column"):
            unfetchable_rows("chr1:10-20", genome_dir, input_length=50)
        with pytest.raises(ValueError, match="input_length must be > 0"):
            unfetchable_rows("chr1:10-20", single_genome, input_length=0)
        with pytest.raises(ValueError, match="At least one region"):
            unfetchable_rows([], single_genome, input_length=50)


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
