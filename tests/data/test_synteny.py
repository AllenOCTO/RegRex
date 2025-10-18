"""
Tests for conservation.synteny module.
"""

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from enhancerdesigner.data.synteny import (
    analyze_conserved_windows,
    find_all_triplets,
    find_pair_only_relationships,
    load_bidirectional_map,
)


@pytest.fixture
def temp_data_dir():
    """Create a temporary directory with test data."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


def create_alignment_file(path: Path, alignments: list):
    """
    Helper to create test alignment CSV files.

    Args:
        path: Path to CSV file
        alignments: List of (source_window, target_window, aligned_percent) tuples
    """
    df = pd.DataFrame(alignments, columns=["source_window", "target_window", "aligned_percent"])
    df.to_csv(path, index=False)


class TestLoadBidirectionalMap:
    """Tests for load_bidirectional_map function."""

    def test_loads_forward_direction_only(self, temp_data_dir):
        """Test loading when only A→B file exists."""
        create_alignment_file(
            temp_data_dir / "human_to_mouse_paired_aligned_bp_best_only.csv",
            [
                ("chr1:0-1000", "chr1:0-1000", 50.0),
                ("chr1:1000-2000", "chr1:1000-2000", 60.0),
            ],
        )

        result = load_bidirectional_map(temp_data_dir, "human", "mouse")

        assert len(result) == 2
        assert result["chr1:0-1000"] == ["chr1:0-1000"]
        assert result["chr1:1000-2000"] == ["chr1:1000-2000"]

    def test_loads_reverse_direction_only(self, temp_data_dir):
        """Test loading when only B→A file exists."""
        create_alignment_file(
            temp_data_dir / "mouse_to_human_paired_aligned_bp_best_only.csv",
            [
                ("chr1:0-1000", "chr1:0-1000", 50.0),
                ("chr1:1000-2000", "chr1:1000-2000", 60.0),
            ],
        )

        result = load_bidirectional_map(temp_data_dir, "human", "mouse")

        assert len(result) == 2
        assert result["chr1:0-1000"] == ["chr1:0-1000"]

    def test_merges_both_directions(self, temp_data_dir):
        """Test that both A→B and B→A are merged correctly."""
        create_alignment_file(
            temp_data_dir / "human_to_mouse_paired_aligned_bp_best_only.csv",
            [
                ("chr1:0-1000", "chr1:0-1000", 50.0),
            ],
        )
        create_alignment_file(
            temp_data_dir / "mouse_to_human_paired_aligned_bp_best_only.csv",
            [
                ("chr1:1000-2000", "chr1:0-1000", 55.0),
            ],
        )

        result = load_bidirectional_map(temp_data_dir, "human", "mouse")

        assert len(result) == 1
        assert set(result["chr1:0-1000"]) == {"chr1:0-1000", "chr1:1000-2000"}

    def test_respects_threshold(self, temp_data_dir):
        """Test that threshold filtering works."""
        create_alignment_file(
            temp_data_dir / "human_to_mouse_paired_aligned_bp_best_only.csv",
            [
                ("chr1:0-1000", "chr1:0-1000", 50.0),
                ("chr1:1000-2000", "chr1:1000-2000", 25.0),  # Below threshold
            ],
        )

        result = load_bidirectional_map(temp_data_dir, "human", "mouse", threshold=30)

        assert len(result) == 1
        assert "chr1:0-1000" in result
        assert "chr1:1000-2000" not in result

    def test_returns_empty_when_no_files(self, temp_data_dir):
        """Test behavior when no alignment files exist."""
        result = load_bidirectional_map(temp_data_dir, "human", "mouse")
        assert result == {}


class TestFindAllTriplets:
    """Tests for find_all_triplets function."""

    def test_finds_simple_triplet(self):
        """Test finding a single complete triplet."""
        maps = {
            "human__mouse": {"h1": ["m1"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"m1": ["r1"]},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        assert len(triplets) == 1
        assert ("h1", "m1", "r1") in triplets

    def test_finds_multiple_triplets(self):
        """Test finding multiple independent triplets."""
        maps = {
            "human__mouse": {"h1": ["m1"], "h2": ["m2"]},
            "human__rat": {"h1": ["r1"], "h2": ["r2"]},
            "mouse__rat": {"m1": ["r1"], "m2": ["r2"]},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        assert len(triplets) == 2
        assert ("h1", "m1", "r1") in triplets
        assert ("h2", "m2", "r2") in triplets

    def test_no_triplets_when_incomplete(self):
        """Test that incomplete triangles don't form triplets."""
        maps = {
            "human__mouse": {"h1": ["m1"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {},  # Missing m1→r1 connection
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        assert len(triplets) == 0

    def test_handles_one_to_many_relationships(self):
        """Test that one window mapping to multiple creates multiple triplets."""
        maps = {
            "human__mouse": {"h1": ["m1", "m2"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"m1": ["r1"], "m2": ["r1"]},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        assert len(triplets) == 2
        assert ("h1", "m1", "r1") in triplets
        assert ("h1", "m2", "r1") in triplets

    def test_species_order_doesnt_matter(self):
        """Test that different species ordering produces same triplets."""
        maps = {
            "human__mouse": {"h1": ["m1"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"m1": ["r1"]},
        }

        triplets1 = find_all_triplets(maps, ["human", "mouse", "rat"])
        triplets2 = find_all_triplets(maps, ["rat", "human", "mouse"])
        triplets3 = find_all_triplets(maps, ["mouse", "rat", "human"])

        assert triplets1 == triplets2 == triplets3

    def test_raises_error_with_wrong_species_count(self):
        """Test that ValueError is raised if not exactly 3 species."""
        maps = {}

        with pytest.raises(ValueError, match="Expected exactly 3 species"):
            find_all_triplets(maps, ["human", "mouse"])

        with pytest.raises(ValueError, match="Expected exactly 3 species"):
            find_all_triplets(maps, ["human", "mouse", "rat", "dog"])


class TestFindPairOnlyRelationships:
    """Tests for find_pair_only_relationships function."""

    def test_finds_pair_not_in_triplet(self):
        """Test finding a pair that doesn't form a triplet."""
        maps = {
            "human__mouse": {"h1": ["m1"], "h2": ["m2"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"m1": ["r1"]},  # Only h1-m1-r1 forms triplet
        }
        triplets = {("h1", "m1", "r1")}

        pairs = find_pair_only_relationships(maps, ["human", "mouse", "rat"], triplets)

        assert ("h2", "m2") in pairs["human__mouse"]
        assert ("h1", "m1") not in pairs["human__mouse"]  # This is in a triplet

    def test_excludes_all_pairs_in_triplets(self):
        """Test that all three edges of a triplet are excluded from pairs."""
        maps = {
            "human__mouse": {"h1": ["m1"]},
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"m1": ["r1"]},
        }
        triplets = {("h1", "m1", "r1")}

        pairs = find_pair_only_relationships(maps, ["human", "mouse", "rat"], triplets)

        assert len(pairs["human__mouse"]) == 0
        assert len(pairs["human__rat"]) == 0
        assert len(pairs["mouse__rat"]) == 0

    def test_all_pairs_when_no_triplets(self):
        """Test that all pairs are returned when no triplets exist."""
        maps = {
            "human__mouse": {"h1": ["m1"]},
            "human__rat": {"h2": ["r2"]},
            "mouse__rat": {},
        }
        triplets = set()

        pairs = find_pair_only_relationships(maps, ["human", "mouse", "rat"], triplets)

        assert ("h1", "m1") in pairs["human__mouse"]
        assert ("h2", "r2") in pairs["human__rat"]

    def test_handles_complex_scenario(self):
        """Test a complex scenario with multiple triplets and pairs."""
        maps = {
            "human__mouse": {
                "h1": ["m1"],
                "h2": ["m2"],
                "h3": ["m3"],
            },
            "human__rat": {
                "h1": ["r1"],
                "h2": ["r2"],
            },
            "mouse__rat": {
                "m1": ["r1"],
                "m3": ["r3"],
            },
        }
        # h1-m1-r1 is a triplet
        # h2-m2 and h2-r2 are pairs (no r2-m2 connection)
        # h3-m3 and m3-r3 are pairs (no h3-r3 connection)

        triplets = {("h1", "m1", "r1")}
        pairs = find_pair_only_relationships(maps, ["human", "mouse", "rat"], triplets)

        # Check that triplet edges are excluded
        assert ("h1", "m1") not in pairs["human__mouse"]
        assert ("h1", "r1") not in pairs["human__rat"]
        assert ("m1", "r1") not in pairs["mouse__rat"]

        # Check that non-triplet pairs are included
        assert ("h2", "m2") in pairs["human__mouse"]
        assert ("h2", "r2") in pairs["human__rat"]
        assert ("h3", "m3") in pairs["human__mouse"]
        assert ("m3", "r3") in pairs["mouse__rat"]


class TestAnalyzeConservedWindows:
    """Integration tests for the complete analysis pipeline."""

    def test_complete_analysis_with_triplets_and_pairs(self, temp_data_dir):
        """Test complete analysis with both triplets and pairs."""
        # Create test files
        create_alignment_file(
            temp_data_dir / "human_to_mouse_paired_aligned_bp_best_only.csv",
            [
                ("h1", "m1", 50.0),
                ("h2", "m2", 60.0),
            ],
        )
        create_alignment_file(
            temp_data_dir / "human_to_rat_paired_aligned_bp_best_only.csv",
            [
                ("h1", "r1", 55.0),
            ],
        )
        create_alignment_file(
            temp_data_dir / "mouse_to_rat_paired_aligned_bp_best_only.csv",
            [
                ("m1", "r1", 65.0),
            ],
        )

        results = analyze_conserved_windows(temp_data_dir, ["human", "mouse", "rat"], threshold=30, verbose=False)

        # Check triplets
        assert len(results["triplets"]) == 1
        assert ("h1", "m1", "r1") in results["triplets"]

        # Check pairs
        assert ("h2", "m2") in results["pairs"]["human__mouse"]

        # Check maps are included
        assert "human__mouse" in results["maps"]

    def test_raises_error_with_wrong_species_count(self, temp_data_dir):
        """Test that ValueError is raised for wrong number of species."""
        with pytest.raises(ValueError, match="Expected exactly 3 species"):
            analyze_conserved_windows(temp_data_dir, ["human", "mouse"])


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_maps(self):
        """Test behavior with empty alignment maps."""
        maps = {
            "human__mouse": {},
            "human__rat": {},
            "mouse__rat": {},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])
        assert len(triplets) == 0

        pairs = find_pair_only_relationships(maps, ["human", "mouse", "rat"], set())
        assert all(len(v) == 0 for v in pairs.values())

    def test_circular_relationships(self):
        """Test handling of circular many-to-many relationships."""
        maps = {
            "human__mouse": {"h1": ["m1", "m2"]},
            "human__rat": {"h1": ["r1", "r2"]},
            "mouse__rat": {"m1": ["r1", "r2"], "m2": ["r1", "r2"]},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        # Should find all 4 combinations
        assert len(triplets) == 4
        assert ("h1", "m1", "r1") in triplets
        assert ("h1", "m1", "r2") in triplets
        assert ("h1", "m2", "r1") in triplets
        assert ("h1", "m2", "r2") in triplets

    def test_self_loops_ignored(self):
        """Test that self-referential windows are handled correctly."""
        maps = {
            "human__mouse": {"h1": ["h1"]},  # Unusual but possible
            "human__rat": {"h1": ["r1"]},
            "mouse__rat": {"h1": ["r1"]},
        }

        triplets = find_all_triplets(maps, ["human", "mouse", "rat"])

        # h1 (human) → h1 (mouse) → r1 (rat) forms a triplet
        assert ("h1", "h1", "r1") in triplets
