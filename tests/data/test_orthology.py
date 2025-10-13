"""
Tests for enhancerdesigner.data.orthology module.
"""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from enhancerdesigner.data.orthology import (
    build_orthology_index,
    create_component_splits,
    get_split_indices,
    load_orthology_index,
    save_orthology_index,
)


@pytest.fixture
def sample_orthology_graph():
    """Create a sample orthology graph for testing."""
    G = nx.Graph()

    # Triplet 1: all three species
    G.add_edge(("human", "chr1:1000-2000"), ("mouse", "chr1:5000-6000"))
    G.add_edge(("mouse", "chr1:5000-6000"), ("rat", "chr1:3000-4000"))
    G.add_edge(("human", "chr1:1000-2000"), ("rat", "chr1:3000-4000"))

    # Triplet 2: another complete triplet
    G.add_edge(("human", "chr1:3000-4000"), ("mouse", "chr1:7000-8000"))
    G.add_edge(("mouse", "chr1:7000-8000"), ("rat", "chr1:5000-6000"))
    G.add_edge(("human", "chr1:3000-4000"), ("rat", "chr1:5000-6000"))

    # Pair 1: human-mouse only
    G.add_edge(("human", "chr2:1000-2000"), ("mouse", "chr2:5000-6000"))

    # Pair 2: human-rat only
    G.add_edge(("human", "chr3:1000-2000"), ("rat", "chr3:3000-4000"))

    # Singleton: isolated node (no edges)
    G.add_node(("human", "chr4:1000-2000"))

    return G


@pytest.fixture
def sample_coords_data():
    """Create sample coordinate dataframes for three species."""
    coords = {
        "human": pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr2", "chr3", "chr4", "chr5"],
                "start": [1000, 3000, 1000, 1000, 1000, 1000],
                "end": [2000, 4000, 2000, 2000, 2000, 2000],
                "id": [
                    "chr1:1000-2000",
                    "chr1:3000-4000",
                    "chr2:1000-2000",
                    "chr3:1000-2000",
                    "chr4:1000-2000",
                    "chr5:1000-2000",  # Not in graph
                ],
            }
        ),
        "mouse": pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr2", "chr3"],
                "start": [5000, 7000, 5000, 5000],
                "end": [6000, 8000, 6000, 6000],
                "id": [
                    "chr1:5000-6000",
                    "chr1:7000-8000",
                    "chr2:5000-6000",
                    "chr3:5000-6000",  # Not in graph
                ],
            }
        ),
        "rat": pd.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr3", "chr4"],
                "start": [3000, 5000, 3000, 3000],
                "end": [4000, 6000, 4000, 4000],
                "id": [
                    "chr1:3000-4000",
                    "chr1:5000-6000",
                    "chr3:3000-4000",
                    "chr4:3000-4000",  # Not in graph
                ],
            }
        ),
    }
    return coords


@pytest.fixture
def temp_zarr_structure(tmp_path, sample_coords_data):
    """Create a temporary zarr-like directory structure with coord tables."""
    zarr_root = tmp_path / "test_dataset.zarr"
    zarr_root.mkdir()

    # Create empty zarr groups (just directories for structure)
    for species in ["human", "mouse", "rat"]:
        (zarr_root / species).mkdir()

    # Create tables directory with parquet files
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()

    for species, coords_df in sample_coords_data.items():
        coords_path = tables_dir / f"{species}_coords.parquet"
        coords_df.to_parquet(coords_path, index=False)

    return zarr_root, tables_dir


class TestBuildOrthologyIndex:
    """Tests for build_orthology_index function."""

    def test_basic_index_building(self, temp_zarr_structure, sample_orthology_graph):
        """Test basic orthology index building."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # Check structure
        assert "graph" in index
        assert "node_to_zarr" in index
        assert "zarr_to_node" in index
        assert "species" in index
        assert "metadata" in index

        # Check species list
        assert index["species"] == species_list

        # Check graph is preserved
        assert index["graph"] == sample_orthology_graph

    def test_node_to_zarr_mapping(self, temp_zarr_structure, sample_orthology_graph):
        """Test that nodes are correctly mapped to zarr indices."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # Check that graph nodes are mapped
        assert ("human", "chr1:1000-2000") in index["node_to_zarr"]
        assert ("mouse", "chr1:5000-6000") in index["node_to_zarr"]
        assert ("rat", "chr1:3000-4000") in index["node_to_zarr"]

        # Check that mapping is correct (based on order in coords dataframe)
        assert index["node_to_zarr"][("human", "chr1:1000-2000")] == 0
        assert index["node_to_zarr"][("human", "chr1:3000-4000")] == 1
        assert index["node_to_zarr"][("mouse", "chr1:5000-6000")] == 0

    def test_zarr_to_node_mapping(self, temp_zarr_structure, sample_orthology_graph):
        """Test that zarr indices are correctly mapped back to nodes."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # Check bidirectional mapping
        for species in species_list:
            assert species in index["zarr_to_node"]

            # Check that reverse mapping is consistent
            for zarr_idx, node in index["zarr_to_node"][species].items():
                assert index["node_to_zarr"][node] == zarr_idx

    def test_unmapped_sequences(self, temp_zarr_structure, sample_orthology_graph):
        """Test that sequences not in graph are not mapped."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # chr5:1000-2000 in human coords but not in graph
        assert ("human", "chr5:1000-2000") not in index["node_to_zarr"]

        # Check unmapped counts in metadata
        assert index["metadata"]["unmapped_counts"]["human"] >= 1

    def test_metadata_statistics(self, temp_zarr_structure, sample_orthology_graph):
        """Test that metadata contains correct statistics."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        metadata = index["metadata"]

        # Check component statistics
        assert "n_components" in metadata
        assert metadata["n_components"] > 0

        assert "component_size_stats" in metadata
        assert "min" in metadata["component_size_stats"]
        assert "max" in metadata["component_size_stats"]
        assert "mean" in metadata["component_size_stats"]
        assert "median" in metadata["component_size_stats"]

        # Check composition counts
        assert "composition_counts" in metadata

        # Check mapped/unmapped counts
        assert "mapped_counts" in metadata
        assert "unmapped_counts" in metadata
        for species in species_list:
            assert species in metadata["mapped_counts"]
            assert species in metadata["unmapped_counts"]

    def test_missing_coords_file(self, tmp_path, sample_orthology_graph):
        """Test that missing coords file raises error."""
        zarr_root = tmp_path / "test_dataset.zarr"
        zarr_root.mkdir()

        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()

        # Don't create any coords files

        with pytest.raises(FileNotFoundError, match="Coords file not found"):
            build_orthology_index(
                zarr_root=zarr_root,
                orthology_graph=sample_orthology_graph,
                species_list=["human", "mouse", "rat"],
                tables_dir=tables_dir,
            )


class TestCreateComponentSplits:
    """Tests for create_component_splits function."""

    @pytest.fixture
    def sample_orthology_index(self, temp_zarr_structure, sample_orthology_graph):
        """Create a sample orthology index for testing."""
        zarr_root, tables_dir = temp_zarr_structure
        return build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

    def test_basic_split_creation(self, sample_orthology_index):
        """Test basic split creation."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        # Check structure
        assert "train" in splits
        assert "val" in splits
        assert "test" in splits
        assert "metadata" in splits

        # Check that each split has all species
        for split_name in ["train", "val", "test"]:
            assert "human" in splits[split_name]
            assert "mouse" in splits[split_name]
            assert "rat" in splits[split_name]

    def test_split_ratios(self, sample_orthology_index):
        """Test that split ratios are approximately correct."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.8, 0.1, 0.1),
            seed=42,
        )

        # Get total number of components
        n_components = splits["metadata"]["n_components"]
        total = n_components["train"] + n_components["val"] + n_components["test"]

        # Check ratios are approximately correct (allowing for rounding)
        train_ratio = n_components["train"] / total
        val_ratio = n_components["val"] / total
        test_ratio = n_components["test"] / total

        assert 0.7 <= train_ratio <= 0.9  # Should be ~0.8
        assert 0.0 <= val_ratio <= 0.2  # Should be ~0.1
        assert 0.0 <= test_ratio <= 0.2  # Should be ~0.1

    def test_no_overlap_between_splits(self, sample_orthology_index):
        """Test that there's no overlap between train/val/test."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        for species in ["human", "mouse", "rat"]:
            train_set = set(splits["train"][species])
            val_set = set(splits["val"][species])
            test_set = set(splits["test"][species])

            # Check no overlap
            assert len(train_set & val_set) == 0
            assert len(train_set & test_set) == 0
            assert len(val_set & test_set) == 0

    def test_indices_are_sorted(self, sample_orthology_index):
        """Test that indices within each split are sorted."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        for split_name in ["train", "val", "test"]:
            for species in ["human", "mouse", "rat"]:
                indices = splits[split_name][species]
                assert indices == sorted(indices)

    def test_reproducibility_with_seed(self, sample_orthology_index):
        """Test that same seed produces same splits."""
        splits1 = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        splits2 = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        # Should be identical
        for split_name in ["train", "val", "test"]:
            for species in ["human", "mouse", "rat"]:
                assert splits1[split_name][species] == splits2[split_name][species]

    def test_different_seeds_produce_different_splits(self, sample_orthology_index):
        """Test that different seeds produce different splits."""
        splits1 = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        splits2 = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=123,
        )

        # Should be different (at least for some species/splits)
        is_different = False
        for split_name in ["train", "val", "test"]:
            for species in ["human", "mouse", "rat"]:
                if splits1[split_name][species] != splits2[split_name][species]:
                    is_different = True
                    break

        assert is_different, "Different seeds should produce different splits"

    def test_metadata_completeness(self, sample_orthology_index):
        """Test that metadata contains all expected information."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
            min_component_size=1,
        )

        metadata = splits["metadata"]

        # Check metadata fields
        assert "split_ratios" in metadata
        assert "seed" in metadata
        assert "min_component_size" in metadata
        assert "n_components" in metadata
        assert "n_sequences" in metadata

        # Check n_components has all splits
        assert "train" in metadata["n_components"]
        assert "val" in metadata["n_components"]
        assert "test" in metadata["n_components"]

        # Check n_sequences has all splits and species
        for split_name in ["train", "val", "test"]:
            assert split_name in metadata["n_sequences"]
            for species in ["human", "mouse", "rat"]:
                assert species in metadata["n_sequences"][split_name]

    def test_min_component_size_filtering(self, sample_orthology_index):
        """Test that min_component_size filters small components."""
        # Get baseline with min_size=1
        splits_all = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
            min_component_size=1,
        )

        # Filter with min_size=2 (only keep pairs and triplets)
        splits_filtered = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
            min_component_size=2,
        )

        # Filtered should have fewer or equal components
        total_all = sum(splits_all["metadata"]["n_components"].values())
        total_filtered = sum(splits_filtered["metadata"]["n_components"].values())

        assert total_filtered <= total_all


class TestSaveLoadOrthologyIndex:
    """Tests for save/load functions."""

    def test_save_and_load_with_graph(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test saving and loading index with graph."""
        zarr_root, tables_dir = temp_zarr_structure

        # Build index
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Save
        save_path = tmp_path / "test_index.pkl"
        save_orthology_index(index, save_path, save_graph=True)

        assert save_path.exists()

        # Load
        loaded_index = load_orthology_index(save_path)

        # Check that graph is preserved
        assert "graph" in loaded_index
        assert nx.is_isomorphic(loaded_index["graph"], index["graph"])

    def test_save_without_graph(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test saving index without graph to reduce file size."""
        zarr_root, tables_dir = temp_zarr_structure

        # Build index
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Save without graph
        save_path = tmp_path / "test_index_no_graph.pkl"
        save_orthology_index(index, save_path, save_graph=False)

        # Load
        loaded_index = load_orthology_index(save_path)

        # Check that graph is NOT included
        assert "graph" not in loaded_index

        # But other fields should be present
        assert "node_to_zarr" in loaded_index
        assert "zarr_to_node" in loaded_index
        assert "species" in loaded_index

    def test_save_creates_directory(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test that save creates parent directories if needed."""
        zarr_root, tables_dir = temp_zarr_structure

        # Build index
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Save to nested path that doesn't exist
        save_path = tmp_path / "nested" / "dirs" / "test_index.pkl"
        save_orthology_index(index, save_path, save_graph=True)

        assert save_path.exists()


class TestGetSplitIndices:
    """Tests for get_split_indices function."""

    @pytest.fixture
    def sample_splits(self, temp_zarr_structure, sample_orthology_graph):
        """Create sample splits for testing."""
        zarr_root, tables_dir = temp_zarr_structure

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        return create_component_splits(
            orthology_index=index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

    def test_get_all_species_indices(self, sample_splits):
        """Test getting indices for all species."""
        train_indices = get_split_indices(sample_splits, "train")

        assert isinstance(train_indices, dict)
        assert "human" in train_indices
        assert "mouse" in train_indices
        assert "rat" in train_indices

    def test_get_single_species_indices(self, sample_splits):
        """Test getting indices for a single species."""
        human_train = get_split_indices(sample_splits, "train", species="human")

        assert isinstance(human_train, list)
        assert all(isinstance(idx, (int, np.integer)) for idx in human_train)

    def test_invalid_split_name(self, sample_splits):
        """Test that invalid split name raises error."""
        with pytest.raises(ValueError, match="Split 'invalid' not found"):
            get_split_indices(sample_splits, "invalid")

    def test_invalid_species_name(self, sample_splits):
        """Test that invalid species name raises error."""
        with pytest.raises(ValueError, match="Species 'invalid' not found"):
            get_split_indices(sample_splits, "train", species="invalid")


class TestOrthologyGraphStructure:
    """Tests for orthology graph properties and structure."""

    def test_triplets_form_triangles(self, sample_orthology_graph):
        """Test that triplets form fully connected triangles in the graph."""
        # Get all triangles (3-cliques) in the graph
        triangles = [clique for clique in nx.enumerate_all_cliques(sample_orthology_graph) if len(clique) == 3]

        # Should have at least the 2 triplets we added
        assert len(triangles) >= 2

        # Each triangle should have nodes from 3 different species
        for triangle in triangles:
            species_in_triangle = set(node[0] for node in triangle)
            if len(triangle) == 3:
                # A proper triplet should have 3 different species
                assert len(species_in_triangle) == 3

    def test_pairs_form_edges(self, sample_orthology_graph):
        """Test that pairs exist as edges in the graph."""
        # Check that pair edges exist
        assert sample_orthology_graph.has_edge(("human", "chr2:1000-2000"), ("mouse", "chr2:5000-6000"))
        assert sample_orthology_graph.has_edge(("human", "chr3:1000-2000"), ("rat", "chr3:3000-4000"))

    def test_singleton_nodes(self, sample_orthology_graph):
        """Test that singleton nodes have no edges."""
        singleton_node = ("human", "chr4:1000-2000")

        # Should be in graph
        assert singleton_node in sample_orthology_graph.nodes()

        # Should have degree 0 (no edges)
        assert sample_orthology_graph.degree(singleton_node) == 0


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_graph(self, temp_zarr_structure):
        """Test handling of empty orthology graph."""
        zarr_root, tables_dir = temp_zarr_structure
        empty_graph = nx.Graph()

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=empty_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Should still work but have no mappings
        assert len(index["node_to_zarr"]) == 0
        for species in ["human", "mouse", "rat"]:
            assert len(index["zarr_to_node"][species]) == 0

    def test_single_species_subset(self, temp_zarr_structure, sample_orthology_graph):
        """Test building index with subset of species."""
        zarr_root, tables_dir = temp_zarr_structure

        # Only use human and mouse
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse"],
            tables_dir=tables_dir,
        )

        # Should only have mappings for human and mouse
        assert set(index["species"]) == {"human", "mouse"}
        assert "rat" not in index["zarr_to_node"]

    def test_splits_with_very_small_dataset(self, temp_zarr_structure):
        """Test split creation with very few components."""
        zarr_root, tables_dir = temp_zarr_structure

        # Create tiny graph with just one triplet
        tiny_graph = nx.Graph()
        tiny_graph.add_edge(("human", "chr1:1000-2000"), ("mouse", "chr1:5000-6000"))
        tiny_graph.add_edge(("mouse", "chr1:5000-6000"), ("rat", "chr1:3000-4000"))
        tiny_graph.add_edge(("human", "chr1:1000-2000"), ("rat", "chr1:3000-4000"))

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=tiny_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Should still create splits, even if some are empty
        splits = create_component_splits(
            orthology_index=index,
            split_ratios=(0.8, 0.1, 0.1),
            seed=42,
        )

        # All components should be accounted for
        total_components = sum(splits["metadata"]["n_components"].values())
        assert total_components == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
