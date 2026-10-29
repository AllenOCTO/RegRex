"""
Unit tests for zarr_build.py
"""

import shutil
import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pyBigWig
import pytest
import zarr
from pyfaidx import Fasta

from regrex.data.preparation import zarr_build as zarr_build_module
from regrex.data.preparation.zarr_build import (
    bigwig_bins_strict,
    build_from_cfg,
    compute_target_window,
    load_chromosome_mapping,
    read_bigwig_for_windows,
    seq_to_indices,
    to_one_hot,
    translate_chromosome_name,
    write_species,
)
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.storage.dataset_store import DATASET_SCHEMA_VERSION, SCHEMA_VERSION_ATTR
from regrex.utils.sequence_encoding import PADDING_INDEX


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
        assert seq_to_indices(".")[0] == -1  # . -> -1 (padding)

    def test_one_hot_acgt(self):
        """Test one-hot encoding for standard bases"""
        indices = np.array([0, 1, 2, 3], dtype=np.uint8)
        result = to_one_hot(indices)
        expected = np.eye(4, dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_one_hot_padding(self):
        """Test that padding becomes uniform distribution"""
        indices = np.array([5], dtype=np.uint8)  # Padding character (5 or -1)
        result = to_one_hot(indices)
        np.testing.assert_allclose(result[0], [0.25, 0.25, 0.25, 0.25])

    def test_one_hot_n(self):
        """Test that N becomes all zeros"""
        indices = np.array([4], dtype=np.uint8)  # N
        result = to_one_hot(indices)
        np.testing.assert_array_equal(result[0], [0, 0, 0, 0])


class TestChromosomeMapping:
    """Test chromosome name mapping functionality"""

    def test_load_chromosome_mapping(self, temp_dir):
        """Test loading chromosome mapping from TSV"""
        mapping_file = temp_dir / "mapping.tsv"
        with open(mapping_file, "w") as f:
            f.write("chr1\t1\n")
            f.write("chr2\t2\n")

        mapping = load_chromosome_mapping(str(mapping_file))
        assert mapping["chr1"] == "1"
        assert mapping["chr2"] == "2"
        # Should have identity mappings too
        assert mapping["1"] == "1"
        assert mapping["2"] == "2"

    def test_load_chromosome_mapping_none(self):
        """Test that None returns empty dict"""
        mapping = load_chromosome_mapping(None)
        assert mapping == {}

    def test_translate_chromosome_name(self):
        """Test chromosome name translation"""
        mapping = {"chr1": "1", "chr2": "2", "1": "1", "2": "2"}

        assert translate_chromosome_name("chr1", mapping) == "1"
        assert translate_chromosome_name("1", mapping) == "1"
        assert translate_chromosome_name("chr3", mapping) == "chr3"  # No mapping

    def test_translate_with_variants(self):
        """Test chr/nochr variant handling"""
        mapping = {"chr1": "1", "1": "1"}

        # Should find mapping through variant
        assert translate_chromosome_name("1", mapping, try_variants=True) == "1"
        assert translate_chromosome_name("chr1", mapping, try_variants=True) == "1"


class TestBigWigBinning:
    """Test BigWig binning logic"""

    def test_missing_chromosome_handling(self):
        """Test graceful handling of missing chromosomes"""
        mock_bw = Mock()
        mock_bw.chroms.return_value = {"chr1": 10000}

        vals = bigwig_bins_strict(
            bw=mock_bw, chrom="chr2", start=0, end=1000, T=10, agg_name="mean", require_chrom=False
        )

        assert len(vals) == 10
        # New behavior: missing chromosomes return zeros, not NaNs
        assert np.all(vals == 0.0)

    def test_chr_variant_remapping(self, temp_dir):
        """Test automatic chr/nochr remapping"""
        # Create a real bigWig with chr1
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.addEntries(["chr1"], [0], ends=[1000], values=[2.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        # Query with "1" instead of "chr1"
        vals = bigwig_bins_strict(bw=bw, chrom="1", start=0, end=1000, T=10, agg_name="mean")

        # Should have remapped "1" to "chr1" and found data
        expected = np.full(10, 2.0, dtype=np.float32)
        np.testing.assert_array_equal(vals, expected)
        bw.close()

    def test_sparse_region_handling(self, temp_dir):
        """Test that sparse regions (gaps) are treated as 0"""
        bw_path = temp_dir / "sparse.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        # Only bins 0 and 2 have data, bin 1 is sparse
        bw.addEntries(["chr1", "chr1"], [0, 600], ends=[300, 900], values=[1.0, 3.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_strict(bw, chrom="chr1", start=0, end=900, T=3, agg_name="mean")

        # Bin 1 (300-600) has no data, should be 0
        assert vals[0] == 1.0
        assert vals[1] == 0.0  # Gap treated as 0
        assert vals[2] == 3.0
        bw.close()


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
        vals = bigwig_bins_strict(bw=bw, chrom="chr1", start=0, end=900, T=3, agg_name="mean")

        # Each bin is 300bp: bin0=4.0, bin1=2.0, bin2=3.0
        expected = np.array([4.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_allclose(vals, expected, rtol=1e-5)
        bw.close()

    # def test_sparse_data(self, temp_dir):
    #     The mapability data can be added to mask the signal, but lack of signal should not be masked;
    #     potentially calculated across all celltypes; lack of signal IS signal here
    #     """Test handling of sparse data with gaps"""
    #     bw_path = temp_dir / "sparse.bw"
    #     bw = pyBigWig.open(str(bw_path), "w")
    #     bw.addHeader([("chr1", 1000)])
    #     # Only 0-200 has data, rest is gaps
    #     bw.addEntries(["chr1"], [0], ends=[200], values=[5.0])
    #     bw.close()

    #     bw = pyBigWig.open(str(bw_path))
    #     vals, mask = bigwig_bins_strict(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="mean")

    #     # First bin should have data, rest should be masked
    #     assert vals[0] == 5.0 and mask[0] == 1.0
    #     assert np.all(vals[1:] == 0.0) and np.all(mask[1:] == 0.0)
    #     bw.close()

    def test_no_signal_vs_missing_data(self, temp_dir):
        """Test that regions with no signal get value=0"""
        bw_path = temp_dir / "no_signal.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        # Only 200-400 has signal, rest has no coverage (should be 0)
        bw.addEntries(["chr1"], [200], ends=[400], values=[5.0])
        bw.close()

        bw = pyBigWig.open(str(bw_path))
        vals = bigwig_bins_strict(bw=bw, chrom="chr1", start=0, end=1000, T=5, agg_name="mean")

        # Bin breakdown (each bin is 200bp):
        # Bin 0 (0-200):     no coverage → value=0
        # Bin 1 (200-400):   has signal → value=5.0
        # Bin 2 (400-600):   no coverage → value=0
        # Bin 3 (600-800):   no coverage → value=0
        # Bin 4 (800-1000):  no coverage → value=0

        expected_vals = np.array([0.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32)

        np.testing.assert_array_equal(vals, expected_vals)
        bw.close()


class TestReadBigWigForWindows:
    """Test parallel bigwig reading"""

    @pytest.fixture
    def test_bigwig(self, temp_dir):
        """Create a test BigWig"""
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 10000)])
        bw.addEntries(["chr1"], [0], ends=[10000], values=[2.0])
        bw.close()
        return str(bw_path)

    def test_read_multiple_windows(self, test_bigwig):
        """Test reading multiple windows"""
        chroms = ["chr1", "chr1"]
        starts = [0, 1000]
        ends = [1000, 2000]
        left_pads = [0, 0]
        right_pads = [0, 0]

        targets, target_mask = read_bigwig_for_windows(
            test_bigwig, chroms, starts, ends, left_pads, right_pads, T=10, L=1000, agg_name="mean"
        )

        assert targets.shape == (2, 10)
        assert np.all(targets == 2.0)
        assert target_mask.shape == (2, 10)
        assert np.all(target_mask)

    def test_padding_handling(self, test_bigwig):
        """Test that padded regions are zeroed out"""
        chroms = ["chr1"]
        starts = [100]
        ends = [900]
        left_pads = [100]  # 100bp left padding
        right_pads = [100]  # 100bp right padding
        L = 1000
        T = 10

        targets, target_mask = read_bigwig_for_windows(
            test_bigwig, chroms, starts, ends, left_pads, right_pads, T=T, L=L, agg_name="mean"
        )

        # First and last bins should be zeroed/invalid due to padding
        assert targets[0, 0] == 0.0
        assert targets[0, -1] == 0.0
        assert not target_mask[0, 0]
        assert not target_mask[0, -1]


class TestWriteSpeciesIntegration:
    """Integration test for full pipeline"""

    @pytest.fixture
    def declared_cfg(self, temp_dir, test_files):
        fasta, bed, bigwig = test_files
        return {
            "out_zarr": str(temp_dir / "declared.zarr"),
            "sequence_length": 2114,
            "target_length": 500,
            "bin_size": 500,
            "target_alignment": "bp_centered",
            "species": {
                "human": {
                    "fasta": str(fasta),
                    "bed": str(bed),
                    "bigwigs": {"B": str(bigwig), "A": str(bigwig)},
                    "target_metadata": {"target": {"kind": "continuous"}},
                    "track_strands": {"A": ".", "B": "."},
                }
            },
        }

    @pytest.mark.parametrize("strands", [None, {"A": ".", "B": "."}, {"A": "-", "B": "+"}])
    def test_build_declarations_reach_training(self, declared_cfg, strands, caplog):
        from regrex import Data
        from regrex._config.facts import data_facts
        from regrex._config.requirements import evaluate_training

        declared_cfg["species"]["human"]["track_strands"] = strands
        if strands is None:
            del declared_cfg["species"]["human"]["target_metadata"]
            del declared_cfg["species"]["human"]["track_strands"]
        build_from_cfg(declared_cfg)
        data = Data(declared_cfg["out_zarr"])
        assert data.tracks["track_id"].tolist() == ["B", "A"]
        if strands is None:
            species = data.preview()["species"]["human"]
            assert species["target_metadata"]["target"]["kind"] is None
            assert species["stranded"] is None
            assert "strand" not in data.tracks
            assert "target_metadata" in caplog.text and "track_strands" in caplog.text
            assert "unknown" in caplog.text
        else:
            assert data.target_metadata["target"]["kind"] == "continuous"
            assert data.tracks["strand"].tolist() == [strands["B"], strands["A"]]
            assert data.stranded is (strands["A"] != ".")
        results = evaluate_training(
            {"data": {"target_kind": ["continuous"]}, "augment": {"reverse_complement": {"stranded": False}}},
            target_array="target",
            data=data_facts(data.preview(), {"human": ["B", "A"]}),
            augment={"reverse_complement": True, "strand_pairing_verified": None},
        )
        expected = ["UNKNOWN", "UNKNOWN"] if strands is None else ["PASS", "FAIL" if data.stranded else "PASS"]
        assert [result.outcome for result in results] == expected

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("target_metadata", {}),
            ("target_metadata", {"target": {"kind": "unknown"}}),
            ("target_metadata", {"target__other": {"kind": "continuous"}}),
            ("target_metadata", {"target": {"kind": "categorical"}}),
            ("track_strands", [".", "."]),
            ("track_strands", {"A": "."}),
            ("track_strands", {"A": ".", "B": ".", "extra": "."}),
            ("track_strands", {"A": ".", "B": "unknown"}),
        ],
    )
    def test_invalid_declarations_fail_before_any_species_write(self, declared_cfg, field, value):
        spec = declared_cfg["species"]["human"]
        declared_cfg["species"]["mouse"] = {**spec, field: value}
        with pytest.raises((ValueError, TypeError)):
            build_from_cfg(declared_cfg)
        assert not Path(declared_cfg["out_zarr"]).exists()

    def test_rebuild_preserves_matching_declarations(self, declared_cfg):
        from regrex import Data

        build_from_cfg(declared_cfg)
        build_from_cfg(declared_cfg)
        data = Data(declared_cfg["out_zarr"])
        assert data.target_metadata["target"]["kind"] == "continuous"
        assert data.stranded is False

    def test_direct_writer_validates_before_reading_inputs(self, temp_dir):
        root = zarr.open_group(str(temp_dir / "direct.zarr"), mode="w")
        with pytest.raises(ValueError, match="track_strands"):
            write_species(
                root,
                "human",
                "missing.fa",
                "missing.bed",
                {"A": "missing.bw"},
                L=2114,
                bin_size=500,
                B=2,
                track_strands={"A": "unknown"},
            )
        assert "human" not in root

    def test_direct_rebuild_with_shared_root_rejects_conflicting_strands(self, declared_cfg):
        path = Path(declared_cfg["out_zarr"])
        root = zarr.open_group(str(path), mode="w")
        spec = declared_cfg["species"]["human"]
        kwargs = {
            "root": root,
            "name": "human",
            "fasta_path": spec["fasta"],
            "bed_path": spec["bed"],
            "bigwigs": spec["bigwigs"],
            "L": declared_cfg["sequence_length"],
            "target_length": declared_cfg["target_length"],
            "bin_size": declared_cfg["bin_size"],
            "target_alignment": declared_cfg["target_alignment"],
            "B": 2,
            "target_metadata": spec["target_metadata"],
        }
        write_species(**kwargs, track_strands=spec["track_strands"])
        before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

        with pytest.raises(ValueError, match="track_strands differs"):
            write_species(**kwargs, track_strands={"A": "+", "B": "-"})

        assert {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()} == before

    @pytest.mark.parametrize("field", ["target_metadata", "track_strands"])
    @pytest.mark.parametrize("omit", [False, True])
    def test_rebuild_rejects_changed_or_omitted_declarations(self, declared_cfg, field, omit):
        if omit:
            declared_cfg["species"]["human"][field] = (
                {"target": {"kind": "counts"}} if field == "target_metadata" else {"A": "+", "B": "-"}
            )
        build_from_cfg(declared_cfg)
        path = Path(declared_cfg["out_zarr"])
        before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
        spec = declared_cfg["species"]["human"]
        if omit:
            del spec[field]
        elif field == "target_metadata":
            spec[field] = {"target": {"kind": "counts"}}
        else:
            spec[field] = {"A": "+", "B": "-"}
        with pytest.raises(ValueError, match="new output"):
            build_from_cfg(declared_cfg)
        assert {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()} == before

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

    def test_format2_rejected_before_creating_species(self, temp_dir, test_files):
        from regrex.data.storage.dataset_store import UnsupportedDatasetError

        fasta_path, bed_path, bw_path = test_files
        path = temp_dir / "format2.zarr"
        root = zarr.open_group(str(path), mode="w", zarr_format=2)
        before = {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}
        with pytest.raises(UnsupportedDatasetError, match="Zarr format 3; found format 2"):
            write_species(
                root=root,
                name="test",
                fasta_path=str(fasta_path),
                bed_path=str(bed_path),
                bigwigs={"test": str(bw_path)},
                L=1000,
                bin_size=100,
                B=2,
                agg_name="mean",
                store_seq_onehot=False,
            )
        assert {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()} == before

    def test_full_pipeline(self, temp_dir, test_files):
        """Test complete zarr building pipeline"""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            agg_name="mean",
            store_seq_onehot=False,
        )

        # Verify structure
        assert "test" in root
        # The builder stamps the dataset schema version on the store root.
        assert root.attrs[SCHEMA_VERSION_ATTR] == DATASET_SCHEMA_VERSION
        test_group = root["test"]
        assert test_group["seq"].shape == (2, 1000)
        assert test_group["target"].shape == (2, 10, 1)

        # Verify cell type metadata is the tracks annotation, not group/array attrs.
        assert "celltype_names" not in test_group.attrs
        assert "celltype_names" not in test_group["target"].attrs
        tracks = resolve(str(zarr_path), "test", "tracks").read()
        assert tracks["track_id"].tolist() == ["Astrocyte"]
        assert "strand" not in tracks
        assert "regrex_target_metadata" not in test_group.attrs

        # Verify sequence annotation
        coords = resolve(str(zarr_path), "test", "sequences").read()
        assert len(coords) == 2
        assert all(
            col in coords.columns
            for col in ["chromosome", "start", "end", "left_pad", "right_pad", "wide_left_pad", "wide_right_pad"]
        )
        # Without a shift_pad flank the stored-window padding equals the central padding.
        assert coords["wide_left_pad"].tolist() == coords["left_pad"].tolist()
        assert coords["wide_right_pad"].tolist() == coords["right_pad"].tolist()

    def test_multiple_cell_types(self, temp_dir, test_files):
        """Test with multiple cell types"""
        fasta_path, bed_path, bw_path = test_files

        # Create second bigwig
        bw_path2 = temp_dir / "test2.bw"
        bw = pyBigWig.open(str(bw_path2), "w")
        bw.addHeader([("chr1", 200000)])
        bw.addEntries(["chr1"], [0], ends=[10000], values=[3.0])
        bw.close()

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path), "L5_ET": str(bw_path2)},
            L=1000,
            bin_size=100,
            B=2,
            agg_name="mean",
            store_seq_onehot=False,
        )

        test_group = root["test"]
        assert test_group["target"].shape == (2, 10, 2)  # 2 cell types
        tracks = resolve(str(zarr_path), "test", "tracks").read()
        assert tracks["track_id"].tolist() == ["Astrocyte", "L5_ET"]
        tracks_ds = resolve(str(zarr_path), "test", "tracks").dataset()
        assert tracks_ds.attrs[PROVENANCE_ATTR]["track_sources"] == [
            {"track_id": "Astrocyte", "bigwig": str(bw_path)},
            {"track_id": "L5_ET", "bigwig": str(bw_path2)},
        ]

    def test_window_filtering(self, temp_dir, test_files):
        """Test that invalid windows are filtered"""
        fasta_path, _, bw_path = test_files

        # BED with invalid chromosome
        bed_path = temp_dir / "bad.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")
            f.write("chr99\t0\t1000\n")  # Invalid chromosome

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
        )

        # Should only have 1 valid window
        assert root["test"]["seq"].shape[0] == 1

    def test_duplicate_window_ids_fail_before_writing(self, temp_dir, test_files):
        """Peaks sharing a midpoint map to one window ID; the build fails before touching arrays."""
        fasta_path, _, bw_path = test_files
        bed_path = temp_dir / "dup.bed"
        bed_path.write_text("chr1\t200\t800\nchr1\t300\t700\n")

        root = zarr.open_group(str(temp_dir / "test.zarr"), mode="w")
        existing = root.require_group("test").create_array("seq", data=np.zeros((1, 1), dtype=np.int8))

        with pytest.raises(ValueError, match="occur more than once"):
            write_species(
                root=root,
                name="test",
                fasta_path=str(fasta_path),
                bed_path=str(bed_path),
                bigwigs={"Astrocyte": str(bw_path)},
                L=1000,
                bin_size=100,
                B=2,
            )
        assert root["test"]["seq"].shape == existing.shape

    def test_onehot_storage(self, temp_dir, test_files):
        """Test one-hot encoding storage"""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            agg_name="mean",
            store_seq_onehot=True,  # One-hot encoding
        )

        test_group = root["test"]
        # One-hot shape: (N, L, 4)
        assert test_group["seq"].shape == (2, 1000, 4)
        assert test_group["seq"].dtype == np.float32

    def test_chunk_size_decoupled_from_batch_size(self, temp_dir, test_files):
        """Chunk shape should use chunk_size, not processing batch size."""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=64,
            chunk_size=8,
            agg_name="mean",
            store_seq_onehot=False,
        )

        test_group = root["test"]
        assert test_group["seq"].chunks[0] == 8
        assert test_group["target"].chunks[0] == 8
        assert test_group["id"].chunks[0] == 8

    def test_data_integrity_with_decoupled_batch_and_chunk(self, temp_dir, test_files):
        """Data should still be written correctly when B != chunk_size."""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=64,
            chunk_size=8,
            agg_name="mean",
            store_seq_onehot=False,
        )

        target = root["test"]["target"][:]
        assert target.shape == (2, 10, 1)
        np.testing.assert_array_equal(target[0, :, 0], np.ones(10, dtype=np.float32))
        np.testing.assert_array_equal(target[1, :, 0], np.full(10, 2.0, dtype=np.float32))

    def test_data_integrity_with_chunk_size_larger_than_batch(self, temp_dir, test_files):
        """Data should be correct when chunk_size > processing batch size."""
        fasta_path, bed_path, bw_path = test_files

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=1,
            chunk_size=8,
            agg_name="mean",
            store_seq_onehot=False,
        )

        target = root["test"]["target"][:]
        assert target.shape == (2, 10, 1)
        np.testing.assert_array_equal(target[0, :, 0], np.ones(10, dtype=np.float32))
        np.testing.assert_array_equal(target[1, :, 0], np.full(10, 2.0, dtype=np.float32))

    def test_written_coords_are_registered(self, temp_dir, test_files):
        """The builder publishes the sequences/tracks annotations to the annotation inventory."""
        from regrex.data.storage.annotations import SEQUENCES, annotation_digest
        from regrex.data.storage.dataset_store import read_inventory

        fasta_path, bed_path, bw_path = test_files
        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
        )

        entry = read_inventory(zarr.open_group(str(zarr_path), mode="r")).entry_for("test", "sequences")
        assert entry is not None
        assert entry.produced_by == "regrex.data.preparation.zarr_build.write_species"
        ref = resolve(str(zarr_path), "test", "sequences")
        digest = annotation_digest(ref.dataset(), SEQUENCES)
        assert (entry.sha256, entry.n_rows) == (digest.sha256, digest.n_rows)

    def test_sequences_and_tracks_have_descriptions(self, temp_dir, test_files):
        """Annotation and column descriptions are built from the build's own inputs."""
        fasta_path, bed_path, bw_path = test_files
        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
        )

        sequences_ds = resolve(str(zarr_path), "test", "sequences").dataset()
        assert str(bed_path) in sequences_ds.attrs["description"]
        for name in ("left_pad", "right_pad", "tgt_n_left_invalid", "tgt_n_right_invalid"):
            assert sequences_ds[name].attrs["description"]
        tracks_ds = resolve(str(zarr_path), "test", "tracks").dataset()
        assert "1 bigWig" in tracks_ds.attrs["description"]


class TestBuildFromCfgChunkSize:
    """Tests for chunk_size config behavior in build_from_cfg."""

    def test_build_from_cfg_defaults_chunk_size(self, monkeypatch, temp_dir):
        """Missing chunk_size should fall back to default value."""
        captured_kwargs = {}

        def fake_write_species(**kwargs):
            captured_kwargs.update(kwargs)

        monkeypatch.setattr(zarr_build_module, "write_species", fake_write_species)

        cfg = {
            "out_zarr": str(temp_dir / "dataset.zarr"),
            "sequence_length": 1000,
            "bin_size": 100,
            "batch_size": 64,
            "species": {
                "test_species": {
                    "fasta": str(temp_dir / "test.fa"),
                    "bed": str(temp_dir / "test.bed"),
                    "chrom_mapping": None,
                    "bigwigs": {"Astrocyte": str(temp_dir / "test.bw")},
                }
            },
        }

        build_from_cfg(cfg)
        assert captured_kwargs["B"] == 64
        assert captured_kwargs["chunk_size"] == 8

    def test_build_from_cfg_default_chunk_size_applied_to_arrays(self, temp_dir):
        """Missing chunk_size should produce zarr arrays chunked with default first dim."""
        fasta_path = temp_dir / "test.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n")
            f.write("ACGT" * 50000 + "\n")
        fa = Fasta(str(fasta_path))
        fa.close()

        bed_path = temp_dir / "test.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")
            f.write("chr1\t5000\t6000\n")

        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 200000)])
        bw.addEntries(["chr1", "chr1"], [0, 5000], ends=[1000, 6000], values=[1.0, 2.0])
        bw.close()

        zarr_path = temp_dir / "dataset.zarr"
        cfg = {
            "out_zarr": str(zarr_path),
            "sequence_length": 1000,
            "bin_size": 100,
            "batch_size": 64,
            "species": {
                "test_species": {
                    "fasta": str(fasta_path),
                    "bed": str(bed_path),
                    "chrom_mapping": None,
                    "bigwigs": {"Astrocyte": str(bw_path)},
                }
            },
        }

        build_from_cfg(cfg)

        group = zarr.open_group(str(zarr_path), mode="r")["test_species"]
        assert group["seq"].chunks[0] == 8
        assert group["target"].chunks[0] == 8
        assert group["id"].chunks[0] == 8

    def test_build_from_cfg_respects_explicit_chunk_size(self, monkeypatch, temp_dir):
        """Provided chunk_size in config should be forwarded to write_species."""
        captured_kwargs = {}

        def fake_write_species(**kwargs):
            captured_kwargs.update(kwargs)

        monkeypatch.setattr(zarr_build_module, "write_species", fake_write_species)

        cfg = {
            "out_zarr": str(temp_dir / "dataset.zarr"),
            "sequence_length": 1000,
            "bin_size": 100,
            "batch_size": 64,
            "chunk_size": 16,
            "species": {
                "test_species": {
                    "fasta": str(temp_dir / "test.fa"),
                    "bed": str(temp_dir / "test.bed"),
                    "chrom_mapping": None,
                    "bigwigs": {"Astrocyte": str(temp_dir / "test.bw")},
                }
            },
        }

        build_from_cfg(cfg)
        assert captured_kwargs["B"] == 64
        assert captured_kwargs["chunk_size"] == 16


class TestChromosomeMappingInZarr:
    """Tests that chromosome mapping is applied only to stored IDs/coords, not to FASTA/bigwig lookup."""

    @pytest.fixture
    def test_files_with_mapping(self, temp_dir):
        """Create test files where FASTA/bigwig use original names and mapping translates them."""
        # FASTA uses accession-style names (the "original" names)
        fasta_path = temp_dir / "test.fa"
        with open(fasta_path, "w") as f:
            f.write(">NC_000001.1\n")
            f.write("ACGT" * 50000 + "\n")
        fa = Fasta(str(fasta_path))
        fa.close()

        # BED also uses the original names
        bed_path = temp_dir / "test.bed"
        with open(bed_path, "w") as f:
            f.write("NC_000001.1\t0\t1000\n")
            f.write("NC_000001.1\t5000\t6000\n")

        # BigWig uses the original names
        bw_path = temp_dir / "test.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("NC_000001.1", 200000)])
        bw.addEntries(["NC_000001.1", "NC_000001.1"], [0, 5000], ends=[1000, 6000], values=[1.0, 2.0])
        bw.close()

        # Mapping: original accession -> UCSC name
        chrom_mapping = {"NC_000001.1": "chr1"}

        return fasta_path, bed_path, bw_path, chrom_mapping

    def test_mapping_applied_to_stored_ids(self, temp_dir, test_files_with_mapping):
        """Stored IDs in zarr should use mapped chromosome names."""
        fasta_path, bed_path, bw_path, chrom_mapping = test_files_with_mapping

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            chrom_mapping=chrom_mapping,
        )

        # IDs should use mapped name "chr1", not original "NC_000001.1"
        id_arr = root["test"]["id"][:]
        assert all("chr1" in str(id_val) for id_val in id_arr)
        assert not any("NC_000001.1" in str(id_val) for id_val in id_arr)

    def test_mapping_applied_to_coords_table(self, temp_dir, test_files_with_mapping):
        """Coordinates table should use mapped chromosome names."""
        fasta_path, bed_path, bw_path, chrom_mapping = test_files_with_mapping

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            chrom_mapping=chrom_mapping,
        )

        coords = resolve(str(zarr_path), "test", "sequences").read()
        assert all(coords["chromosome"] == "chr1")

    def test_data_correct_with_mapping(self, temp_dir, test_files_with_mapping):
        """Sequence and target data should be correctly read using original names."""
        fasta_path, bed_path, bw_path, chrom_mapping = test_files_with_mapping

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            chrom_mapping=chrom_mapping,
        )

        # Data should be read correctly despite mapping
        target = root["test"]["target"][:]
        assert target.shape == (2, 10, 1)
        np.testing.assert_array_equal(target[0, :, 0], np.ones(10, dtype=np.float32))
        np.testing.assert_array_equal(target[1, :, 0], np.full(10, 2.0, dtype=np.float32))

    def test_no_mapping_uses_original_names_in_ids(self, temp_dir, test_files_with_mapping):
        """Without mapping, stored IDs should use original chromosome names."""
        fasta_path, bed_path, bw_path, _ = test_files_with_mapping

        zarr_path = temp_dir / "test.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")

        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"Astrocyte": str(bw_path)},
            L=1000,
            bin_size=100,
            B=2,
            chrom_mapping=None,
        )

        # Without mapping, IDs should use the original accession names
        id_arr = root["test"]["id"][:]
        assert all("NC_000001.1" in str(id_val) for id_val in id_arr)


class TestComputeTargetWindow:
    """Unit tests for the central-target-window helper."""

    def test_full_window_is_identity(self):
        """target_length == seq_length returns the unchanged full window."""
        assert compute_target_window(1000, 2000, 0, 0, 1000, 1000, 100) == (1000, 2000, 0, 0)

    def test_full_window_identity_with_padding(self):
        """Even with edge padding, target_length == L round-trips the window."""
        assert compute_target_window(0, 100, 400, 0, 500, 500, 100) == (0, 100, 400, 0)

    def test_central_slice_interior(self):
        """A central slice of an interior window is symmetric about the center."""
        assert compute_target_window(1000, 2000, 0, 0, 1000, 200, 100) == (1400, 1600, 0, 0)

    def test_central_slice_clamps_to_real_bases(self):
        """The slice is clamped to real bases and reports the padded remainder."""
        # Left-padded window: real bases [0, 800), 200 bp of left padding.
        tgt_start, tgt_end, lpad, rpad = compute_target_window(0, 800, 200, 0, 1000, 200, 100)
        assert tgt_start >= 0 and tgt_end <= 800
        assert lpad == 0 and rpad == 0

    def test_target_window_is_cropped_on_the_bin_grid(self):
        """16 input bins -> 7 target bins keeps bins [4, 11): the window starts 512 bp in, not 576."""
        assert compute_target_window(10_000, 12_048, 0, 0, 2048, 896, 128) == (10_512, 11_408, 0, 0)

    def test_target_window_padding_follows_the_bin_grid(self):
        """Left padding up to the grid-aligned target start reaches the target by its true overlap."""
        # Real bases [0, 1498), 550 bp of left padding: the target starts at stored index 512,
        # so 38 bp of its first bin are padding.
        assert compute_target_window(0, 1498, 550, 0, 2048, 896, 128) == (0, 896 - 38, 38, 0)

    def test_target_length_must_be_a_bin_multiple(self):
        with pytest.raises(ValueError, match="not divisible by bin_size"):
            compute_target_window(0, 2048, 0, 0, 2048, 900, 128)


class TestTargetLengthBinning:
    """Integration: bigWig is binned over the central target region only."""

    @pytest.fixture
    def center_signal_files(self, temp_dir):
        """One 1000 bp window whose central 200 bp carries a distinct value."""
        fasta_path = temp_dir / "t.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "ACGT" * 50000 + "\n")
        Fasta(str(fasta_path)).close()

        bed_path = temp_dir / "t.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")

        bw_path = temp_dir / "t.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 200000)])
        # 1.0 on the flanks, 5.0 over the central 200 bp [400, 600).
        bw.addEntries(
            ["chr1", "chr1", "chr1"],
            [0, 400, 600],
            ends=[400, 600, 1000],
            values=[1.0, 5.0, 1.0],
        )
        bw.close()
        return fasta_path, bed_path, bw_path

    def _build(self, temp_dir, files, *, target_length):
        fasta_path, bed_path, bw_path = files
        root = zarr.open_group(str(temp_dir / f"t_{target_length}.zarr"), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"L5_ET": str(bw_path)},
            L=1000,
            bin_size=target_length,  # single mean over the scored region
            target_length=target_length,
            B=1,
            agg_name="mean",
        )
        return root["test"]

    def test_central_region_excludes_flanks(self, temp_dir, center_signal_files):
        """Scoring the central 200 bp yields the center value, not the window mean."""
        grp = self._build(temp_dir, center_signal_files, target_length=200)
        assert grp["seq"].shape == (1, 1000)  # full sequence still stored
        assert grp["target"].shape == (1, 1, 1)  # one bin over the central region
        np.testing.assert_allclose(grp["target"][0, 0, 0], 5.0, rtol=1e-5)
        assert grp["target"].attrs["target_length"] == 200

    def test_full_window_includes_flanks(self, temp_dir, center_signal_files):
        """Default full-window scoring averages flanks and center: (800+1000)/1000."""
        grp = self._build(temp_dir, center_signal_files, target_length=1000)
        np.testing.assert_allclose(grp["target"][0, 0, 0], 1.8, rtol=1e-5)

    def test_target_length_not_divisible_raises(self, temp_dir, center_signal_files):
        fasta_path, bed_path, bw_path = center_signal_files
        root = zarr.open_group(str(temp_dir / "bad.zarr"), mode="w")
        with pytest.raises(ValueError, match="not divisible by bin_size"):
            write_species(
                root=root,
                name="test",
                fasta_path=str(fasta_path),
                bed_path=str(bed_path),
                bigwigs={"L5_ET": str(bw_path)},
                L=1000,
                bin_size=300,
                target_length=500,
                B=1,
            )


class TestBedRegionMode:
    """Integration: with no bin_size/target_length, score one bin per BED region."""

    @pytest.fixture
    def variable_region_files(self, temp_dir):
        """Two BED regions of different widths, each with a distinct bigWig value."""
        fasta_path = temp_dir / "v.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "ACGT" * 50000 + "\n")
        Fasta(str(fasta_path)).close()

        bed_path = temp_dir / "v.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")  # width 1000
            f.write("chr1\t5000\t7000\n")  # width 2000

        bw_path = temp_dir / "v.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 200000)])
        bw.addEntries(["chr1", "chr1"], [0, 5000], ends=[1000, 7000], values=[1.0, 2.0])
        bw.close()
        return fasta_path, bed_path, bw_path

    def test_one_bin_per_region(self, temp_dir, variable_region_files):
        """Target is a single bin per region; sequence still spans L."""
        fasta_path, bed_path, bw_path = variable_region_files
        root = zarr.open_group(str(temp_dir / "bed.zarr"), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"L5_ET": str(bw_path)},
            L=3000,
            bin_size=None,
            target_length=None,
            B=2,
            agg_name="mean",
        )
        grp = root["test"]
        assert grp["seq"].shape == (2, 3000)  # sequence controlled by L
        assert grp["target"].shape == (2, 1, 1)  # one bin per region
        # Mean accessibility over each original BED region, regardless of region width.
        np.testing.assert_allclose(grp["target"][0, 0, 0], 1.0, rtol=1e-5)
        np.testing.assert_allclose(grp["target"][1, 0, 0], 2.0, rtol=1e-5)
        assert grp["target"].attrs["target_mode"] == "bed_region"
        assert grp["target"].attrs["target_length"] is None
        assert grp["target"].attrs["bin_size"] is None
        assert grp["target"].attrs["target_alignment"] is None

    def test_sum_aggregation_over_region(self, temp_dir, variable_region_files):
        """Sum aggregation returns area (value * region width)."""
        fasta_path, bed_path, bw_path = variable_region_files
        root = zarr.open_group(str(temp_dir / "bed_sum.zarr"), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"L5_ET": str(bw_path)},
            L=3000,
            bin_size=None,
            target_length=None,
            B=2,
            agg_name="sum",
        )
        grp = root["test"]
        np.testing.assert_allclose(grp["target"][0, 0, 0], 1.0 * 1000, rtol=1e-5)
        np.testing.assert_allclose(grp["target"][1, 0, 0], 2.0 * 2000, rtol=1e-5)

    def test_target_length_without_bin_size_raises(self, temp_dir, variable_region_files):
        fasta_path, bed_path, bw_path = variable_region_files
        root = zarr.open_group(str(temp_dir / "bad_bed.zarr"), mode="w")
        with pytest.raises(ValueError, match="bin_size is required"):
            write_species(
                root=root,
                name="test",
                fasta_path=str(fasta_path),
                bed_path=str(bed_path),
                bigwigs={"L5_ET": str(bw_path)},
                L=3000,
                bin_size=None,
                target_length=1000,
                B=2,
            )

    def test_build_from_cfg_defaults_to_bed_region(self, temp_dir, variable_region_files):
        """build_from_cfg with no bin_size/target_length uses BED-region mode."""
        fasta_path, bed_path, bw_path = variable_region_files
        zarr_path = temp_dir / "cfg_bed.zarr"
        cfg = {
            "out_zarr": str(zarr_path),
            "sequence_length": 3000,
            "species": {
                "test_species": {
                    "fasta": str(fasta_path),
                    "bed": str(bed_path),
                    "chrom_mapping": None,
                    "bigwigs": {"L5_ET": str(bw_path)},
                }
            },
        }
        build_from_cfg(cfg)
        grp = zarr.open_group(str(zarr_path), mode="r")["test_species"]
        assert grp["seq"].shape == (2, 3000)
        assert grp["target"].shape == (2, 1, 1)
        assert grp["target"].attrs["target_mode"] == "bed_region"
        np.testing.assert_allclose(grp["target"][0, 0, 0], 1.0, rtol=1e-5)
        np.testing.assert_allclose(grp["target"][1, 0, 0], 2.0, rtol=1e-5)


class TestShiftPad:
    """Integration tests for shift_pad build-time window widening (issue #72)."""

    @pytest.fixture
    def shift_pad_files(self, temp_dir):
        """A single window comfortably interior to a large chromosome."""
        fasta_path = temp_dir / "sp.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "ACGT" * 50000 + "\n")
        Fasta(str(fasta_path)).close()

        bed_path = temp_dir / "sp.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t100000\t101000\n")

        bw_path = temp_dir / "sp.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 200000)])
        bw.addEntries(["chr1"], [0], ends=[200000], values=[1.0])
        bw.close()
        return fasta_path, bed_path, bw_path

    def _build(self, temp_dir, files, *, shift_pad, tag):
        fasta_path, bed_path, bw_path = files
        zarr_path = temp_dir / f"sp_{tag}.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"L5_ET": str(bw_path)},
            L=1000,
            bin_size=100,
            B=1,
            shift_pad=shift_pad,
        )
        return root["test"], zarr_path

    def test_stored_width_and_attr(self, temp_dir, shift_pad_files):
        """Stored seq width is L + 2*shift_pad, and shift_pad is recorded as an attr."""
        grp, _ = self._build(temp_dir, shift_pad_files, shift_pad=10, tag="width")
        assert grp["seq"].shape == (1, 1020)
        assert grp["seq"].attrs["shift_pad"] == 10

    def test_default_shift_pad_is_backward_compatible(self, temp_dir, shift_pad_files):
        """shift_pad=0 (the default) reproduces the pre-#72 stored width exactly."""
        grp, _ = self._build(temp_dir, shift_pad_files, shift_pad=0, tag="default")
        assert grp["seq"].shape == (1, 1000)
        assert grp["seq"].attrs["shift_pad"] == 0

    def test_coords_describe_central_window_not_widened_extent(self, temp_dir, shift_pad_files):
        """Coords keep meaning the central-L window, not the widened storage extent."""
        _, zarr_path = self._build(temp_dir, shift_pad_files, shift_pad=10, tag="coords")
        coords = resolve(str(zarr_path), "test", "sequences").read()
        assert coords.loc[0, "start"] == 100000
        assert coords.loc[0, "end"] == 101000

    def test_central_slice_matches_unwidened_sequence(self, temp_dir, shift_pad_files):
        """The central L slice of a widened build equals the sequence from a shift_pad=0 build."""
        shift_pad = 15
        grp_wide, _ = self._build(temp_dir, shift_pad_files, shift_pad=shift_pad, tag="wide")
        grp_narrow, _ = self._build(temp_dir, shift_pad_files, shift_pad=0, tag="narrow")
        central = grp_wide["seq"][0, shift_pad : shift_pad + 1000]
        np.testing.assert_array_equal(central, grp_narrow["seq"][0])

    def test_chromosome_end_window_still_gets_full_width(self, temp_dir):
        """A window at a chromosome end still comes out L_wide wide via the existing pad fill."""
        fasta_path = temp_dir / "end.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "ACGT" * 500 + "\n")  # 2000bp chromosome
        Fasta(str(fasta_path)).close()

        bed_path = temp_dir / "end.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t1000\n")

        bw_path = temp_dir / "end.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 2000)])
        bw.addEntries(["chr1"], [0], ends=[2000], values=[1.0])
        bw.close()

        root = zarr.open_group(str(temp_dir / "end.zarr"), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"L5_ET": str(bw_path)},
            L=1000,
            bin_size=100,
            B=1,
            shift_pad=10,
        )
        assert root["test"]["seq"].shape == (1, 1020)

    def test_negative_shift_pad_raises(self, temp_dir, shift_pad_files):
        fasta_path, bed_path, bw_path = shift_pad_files
        root = zarr.open_group(str(temp_dir / "neg.zarr"), mode="w")
        with pytest.raises(ValueError, match="shift_pad=-1 must be >= 0"):
            write_species(
                root=root,
                name="test",
                fasta_path=str(fasta_path),
                bed_path=str(bed_path),
                bigwigs={"L5_ET": str(bw_path)},
                L=1000,
                bin_size=100,
                B=1,
                shift_pad=-1,
            )

    def test_build_from_cfg_defaults_shift_pad_to_zero(self, monkeypatch, temp_dir):
        """Missing shift_pad in config should default to 0 (backward compatible)."""
        captured_kwargs = {}

        def fake_write_species(**kwargs):
            captured_kwargs.update(kwargs)

        monkeypatch.setattr(zarr_build_module, "write_species", fake_write_species)

        cfg = {
            "out_zarr": str(temp_dir / "dataset.zarr"),
            "sequence_length": 1000,
            "bin_size": 100,
            "species": {
                "test_species": {
                    "fasta": str(temp_dir / "test.fa"),
                    "bed": str(temp_dir / "test.bed"),
                    "chrom_mapping": None,
                    "bigwigs": {"Astrocyte": str(temp_dir / "test.bw")},
                }
            },
        }

        build_from_cfg(cfg)
        assert captured_kwargs["shift_pad"] == 0
        assert captured_kwargs["target_alignment"] == "bin_grid"

    def test_build_from_cfg_respects_explicit_shift_pad(self, monkeypatch, temp_dir):
        """Provided shift_pad in config should be forwarded to write_species."""
        captured_kwargs = {}

        def fake_write_species(**kwargs):
            captured_kwargs.update(kwargs)

        monkeypatch.setattr(zarr_build_module, "write_species", fake_write_species)

        cfg = {
            "out_zarr": str(temp_dir / "dataset.zarr"),
            "sequence_length": 1000,
            "bin_size": 100,
            "shift_pad": 5,
            "species": {
                "test_species": {
                    "fasta": str(temp_dir / "test.fa"),
                    "bed": str(temp_dir / "test.bed"),
                    "chrom_mapping": None,
                    "bigwigs": {"Astrocyte": str(temp_dir / "test.bw")},
                }
            },
        }

        build_from_cfg(cfg)
        assert captured_kwargs["shift_pad"] == 5


class TestDP05CoordinateCorrection:
    """Regression tests for DP-05: BigWig coordinate compression and error handling."""

    @pytest.fixture
    def gradient_bigwig(self, temp_dir):
        """BigWig with distinct value per 100-bp bin so coordinate compression is detectable."""
        bw_path = temp_dir / "gradient.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 2000)])
        # 10 bins of 100 bp each: bin i has value float(i + 1)
        for i in range(10):
            bw.addEntries(["chr1"], [i * 100], ends=[(i + 1) * 100], values=[float(i + 1)])
        bw.close()
        return str(bw_path)

    def test_no_padding_correct_bin_values(self, gradient_bigwig):
        """Baseline: no padding produces correct per-bin values."""
        targets, mask = read_bigwig_for_windows(
            bw_path=gradient_bigwig,
            chroms=["chr1"],
            starts=[0],
            ends=[1000],
            left_pads=[0],
            right_pads=[0],
            T=10,
            L=1000,
            agg_name="mean",
        )
        assert targets.shape == (1, 10)
        assert mask.shape == (1, 10)
        assert np.all(mask[0])
        # Bin i should have mean = i + 1
        expected = np.arange(1, 11, dtype=np.float32)
        np.testing.assert_allclose(targets[0], expected, rtol=1e-5)

    def test_left_padding_correct_bin_coordinates(self, gradient_bigwig):
        """Left padding: retained bins reflect correct 100-bp-wide genomic intervals.

        A 1000-bp conceptual window with 200 bp of left padding has a real span of
        [200, 1000).  Bins 0-1 are padded/invalid.  Bins 2-9 map to genomic
        [200,300), [300,400), …, [900,1000), which carry values 3, 4, …, 10.
        The old (broken) code would bin [200,1000) into 10 bins of 80 bp each,
        misassigning values and compressing coordinates.
        """
        targets, mask = read_bigwig_for_windows(
            bw_path=gradient_bigwig,
            chroms=["chr1"],
            starts=[200],
            ends=[1000],
            left_pads=[200],
            right_pads=[0],
            T=10,
            L=1000,
            agg_name="mean",
        )
        assert targets.shape == (1, 10)
        # Bins 0-1 are invalid (padded)
        assert not np.any(mask[0, :2]), "Left-padded bins should be invalid"
        assert np.all(mask[0, 2:]), "Non-padded bins should be valid"
        # Bin 2 → genomic [200,300) → value 3; bin 3 → [300,400) → 4; … bin 9 → [900,1000) → 10
        expected_valid = np.arange(3, 11, dtype=np.float32)
        np.testing.assert_allclose(
            targets[0, 2:],
            expected_valid,
            rtol=1e-5,
            err_msg="Bin values must reflect correct 100-bp genomic intervals",
        )

    def test_right_padding_correct_bin_coordinates(self, gradient_bigwig):
        """Right padding: retained bins map to correct genomic intervals."""
        targets, mask = read_bigwig_for_windows(
            bw_path=gradient_bigwig,
            chroms=["chr1"],
            starts=[0],
            ends=[800],
            left_pads=[0],
            right_pads=[200],
            T=10,
            L=1000,
            agg_name="mean",
        )
        # Bins 8-9 are invalid (padded)
        assert np.all(mask[0, :8]), "Non-padded bins should be valid"
        assert not np.any(mask[0, 8:]), "Right-padded bins should be invalid"
        # Bins 0-7 → [0,100), [100,200), …, [700,800) → values 1, 2, …, 8
        np.testing.assert_allclose(targets[0, :8], np.arange(1, 9, dtype=np.float32), rtol=1e-5)

    def test_both_padding_correct_bin_coordinates(self, gradient_bigwig):
        """Both-side padding: middle bins retain correct genomic values."""
        targets, mask = read_bigwig_for_windows(
            bw_path=gradient_bigwig,
            chroms=["chr1"],
            starts=[100],
            ends=[900],
            left_pads=[100],
            right_pads=[100],
            T=10,
            L=1000,
            agg_name="mean",
        )
        # Bin 0 invalid (left pad), bin 9 invalid (right pad)
        assert not mask[0, 0], "Bin 0 should be invalid (left padding)"
        assert not mask[0, 9], "Bin 9 should be invalid (right padding)"
        assert np.all(mask[0, 1:9]), "Middle bins should be valid"
        # Bins 1-8 → [100,200), [200,300), …, [800,900) → values 2, 3, …, 9
        np.testing.assert_allclose(targets[0, 1:9], np.arange(2, 10, dtype=np.float32), rtol=1e-5)

    def test_valid_zero_coverage_is_not_masked(self, temp_dir):
        """Uncovered BigWig regions (genuinely zero signal) remain zero and valid."""
        bw_path = temp_dir / "partial.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        bw.addEntries(["chr1"], [300], ends=[400], values=[5.0])
        bw.close()

        targets, mask = read_bigwig_for_windows(
            bw_path=str(bw_path),
            chroms=["chr1"],
            starts=[0],
            ends=[1000],
            left_pads=[0],
            right_pads=[0],
            T=10,
            L=1000,
            agg_name="mean",
        )
        assert np.all(mask[0]), "All bins valid (no padding)"
        assert targets[0, 3] == pytest.approx(5.0)
        assert targets[0, 0] == 0.0  # uncovered → valid zero
        assert mask[0, 0], "Uncovered bin is still valid (zero signal, not padding)"

    def test_bigwig_query_error_raises_runtime_error(self, temp_dir):
        """A technical BigWig read failure must raise RuntimeError, not silently zero."""
        from unittest.mock import Mock, patch

        import pybigtools

        bw_path = temp_dir / "dummy.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        bw.addEntries(["chr1"], [0], ends=[1000], values=[0.0])
        bw.close()

        reader = Mock(wraps=pybigtools.open(str(bw_path)))
        reader.values.side_effect = OSError("disk I/O error")
        with patch.object(pybigtools, "open", return_value=reader):
            with pytest.raises(RuntimeError, match="BigWig query failed.*disk I/O error"):
                read_bigwig_for_windows(
                    bw_path=str(bw_path),
                    chroms=["chr1"],
                    starts=[0],
                    ends=[1000],
                    left_pads=[0],
                    right_pads=[0],
                    T=10,
                    L=1000,
                    agg_name="mean",
                )
        reader.values.assert_called_once()
        reader.close.assert_called_once()

    def test_target_invalidity_in_sequence_annotation(self, temp_dir):
        """write_species stores tgt_n_left_invalid / tgt_n_right_invalid in the sequence annotation."""
        from pyfaidx import Fasta

        fasta_path = temp_dir / "dp05.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "A" * 1000 + "\n")  # 1000 bp chromosome
        Fasta(str(fasta_path)).close()

        # 600 bp BED entry centered at 700; adjust_sequence_to_length expands to L=1000
        # → conceptual window [200, 1200), chromosome ends at 1000 → right_pad=200 (2 bins).
        # adjust_sequence_to_length(chr1, 400, 1000, 1000, 1000) = (200, 1000, 0, 200).
        bed_path = temp_dir / "dp05.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t400\t1000\n")

        bw_path = temp_dir / "dp05.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 1000)])
        bw.addEntries(["chr1"], [200], ends=[1000], values=[1.0])
        bw.close()

        zarr_path = temp_dir / "dp05.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"CT": str(bw_path)},
            L=1000,
            bin_size=100,
            B=1,
        )

        coords = resolve(str(zarr_path), "test", "sequences").read()
        assert "tgt_n_left_invalid" in coords.columns
        assert "tgt_n_right_invalid" in coords.columns
        # right_pad=200 → 0 left-invalid, 2 right-invalid bins (each 100 bp)
        assert int(coords.loc[0, "tgt_n_left_invalid"]) == 0
        assert int(coords.loc[0, "tgt_n_right_invalid"]) == 2


class TestBuildFromCfgMultiSpeciesInventory:
    """Regression: build_from_cfg reuses one root across species -- earlier registrations
    must survive later species being written (github.com/AllenOCTO/RegRex/pull/431 review)."""

    @staticmethod
    def _write_inputs(temp_dir: Path, name: str, seed: int) -> dict:
        fasta_path = temp_dir / f"{name}.fa"
        fasta_path.write_text(f">chr1\n{'ACGT' * 5000}\n")
        Fasta(str(fasta_path)).close()

        bed_path = temp_dir / f"{name}.bed"
        bed_path.write_text("chr1\t0\t1000\nchr1\t2000\t3000\n")

        bw_path = temp_dir / f"{name}.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 20000)])
        bw.addEntries(["chr1", "chr1"], [0, 2000], ends=[1000, 3000], values=[float(seed), float(seed + 1)])
        bw.close()
        return {
            "fasta": str(fasta_path),
            "bed": str(bed_path),
            "chrom_mapping": None,
            "bigwigs": {"Track": str(bw_path)},
        }

    def test_native_coords_registered_for_every_species_not_just_the_last(self, temp_dir):
        zarr_path = temp_dir / "dataset.zarr"
        species = {name: self._write_inputs(temp_dir, name, seed) for seed, name in enumerate(["sp_a", "sp_b", "sp_c"])}
        cfg = {
            "out_zarr": str(zarr_path),
            "sequence_length": 500,
            "bin_size": 100,
            "batch_size": 64,
            "species": species,
        }

        build_from_cfg(cfg)

        from regrex.data.storage.dataset_store import read_inventory

        inventory = read_inventory(zarr.open_group(str(zarr_path), mode="r"))
        registered_sequences = {e.species for e in inventory.entries if e.axis == "sequences"}
        registered_tracks = {e.species for e in inventory.entries if e.axis == "tracks"}
        assert registered_sequences == set(species), (
            f"expected all 3 species' sequences registered, got {sorted(registered_sequences)} "
            "(a stale root handle re-stamping schema_version wiped earlier registrations)"
        )
        assert registered_tracks == set(species)


class TestStoredWindowPadding:
    """The stored row is the central window plus shift_pad on each side; its fill is published."""

    def test_wide_window_is_derived_from_the_central_window_at_a_contig_start(self, temp_dir):
        fasta_path = temp_dir / "s.fa"
        with open(fasta_path, "w") as f:
            f.write(">chr1\n" + "ACGT" * 1000 + "\n")
        Fasta(str(fasta_path)).close()
        bed_path = temp_dir / "s.bed"
        with open(bed_path, "w") as f:
            f.write("chr1\t0\t100\n")  # at the contig start: the left flank runs off the contig
            f.write("chr1\t1000\t1100\n")  # interior: no fill anywhere
        bw_path = temp_dir / "s.bw"
        bw = pyBigWig.open(str(bw_path), "w")
        bw.addHeader([("chr1", 4000)])
        bw.addEntries(["chr1"], [0], ends=[4000], values=[1.0])
        bw.close()

        zarr_path = temp_dir / "s.zarr"
        root = zarr.open_group(str(zarr_path), mode="w")
        write_species(
            root=root,
            name="test",
            fasta_path=str(fasta_path),
            bed_path=str(bed_path),
            bigwigs={"ct": str(bw_path)},
            L=100,
            bin_size=10,
            B=2,
            agg_name="mean",
            store_seq_onehot=False,
            shift_pad=8,
        )
        coords = resolve(str(zarr_path), "test", "sequences").read()
        assert coords["left_pad"].tolist() == [0, 0]
        assert coords["wide_left_pad"].tolist() == [8, 0]
        assert coords["wide_right_pad"].tolist() == [0, 0]
        seq = root["test"]["seq"]
        assert seq.attrs["shift_pad"] == 8 and seq.shape == (2, 116)
        stored = seq[0]
        # Fill occupies exactly the published stored-window padding; genome bp 0 follows it,
        # and the central L window [8, 108) is genome [0, 100).
        assert set(stored[:8].tolist()) == {PADDING_INDEX}  # '.' fill
        np.testing.assert_array_equal(stored[8:108], seq_to_indices("ACGT" * 25))
        np.testing.assert_array_equal(stored[108:116], seq_to_indices(("ACGT" * 1000)[100:108]))
        # Interior window: the flank is real sequence on both sides.
        np.testing.assert_array_equal(seq[1], seq_to_indices(("ACGT" * 1000)[992:1108]))
