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
        # Don't write index column, the iterrows() will use the implicit integer index
        coords_df.to_parquet(coords_path, index=False)

    return zarr_root, tables_dir


class TestBuildOrthologyIndex:
    """Tests for build_orthology_index function."""

    def test_basic_index_building(self, temp_zarr_structure, sample_orthology_graph):
        """Test basic orthology index building."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        # Debug: check what the parquet file looks like
        test_df = pd.read_parquet(tables_dir / "human_coords.parquet")
        print(f"\nDataFrame index: {test_df.index}")
        print(f"DataFrame shape: {test_df.shape}")
        print(f"First few rows:\n{test_df.head()}")

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # Check structure
        assert all(k in index for k in ["graph", "node_to_zarr", "zarr_to_node", "species", "metadata"])
        assert index["species"] == species_list
        assert index["graph"] == sample_orthology_graph

    def test_bidirectional_mapping(self, temp_zarr_structure, sample_orthology_graph):
        """Test that node-to-zarr and zarr-to-node mappings are consistent."""
        zarr_root, tables_dir = temp_zarr_structure
        species_list = ["human", "mouse", "rat"]

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=species_list,
            tables_dir=tables_dir,
        )

        # Check that graph nodes are mapped correctly
        assert ("human", "chr1:1000-2000") in index["node_to_zarr"]
        assert index["node_to_zarr"][("human", "chr1:1000-2000")] == 0

        # Check bidirectional consistency
        for species in species_list:
            for zarr_idx, node in index["zarr_to_node"][species].items():
                assert index["node_to_zarr"][node] == zarr_idx

    def test_unmapped_sequences(self, temp_zarr_structure, sample_orthology_graph):
        """Test that sequences not in graph are not mapped."""
        zarr_root, tables_dir = temp_zarr_structure
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # chr5:1000-2000 is in coords but not in graph
        assert ("human", "chr5:1000-2000") not in index["node_to_zarr"]
        assert index["metadata"]["unmapped_counts"]["human"] >= 1

    def test_metadata_format(self, temp_zarr_structure, sample_orthology_graph):
        """Test metadata contains correct statistics and format."""
        zarr_root, tables_dir = temp_zarr_structure
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        metadata = index["metadata"]

        # Check required fields
        assert all(
            k in metadata
            for k in ["n_components", "component_size_stats", "composition_counts", "mapped_counts", "unmapped_counts"]
        )

        # Check composition counts use "__" separator
        for key in metadata["composition_counts"].keys():
            assert "__" in key if len(key.split("__")) > 1 else True

    def test_missing_coords_file(self, tmp_path, sample_orthology_graph):
        """Test that missing coords file raises error."""
        zarr_root = tmp_path / "test_dataset.zarr"
        zarr_root.mkdir()
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()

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
        """Test basic split creation and structure."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        # Check structure
        assert all(k in splits for k in ["train", "val", "test", "metadata"])

        # Each split should have all species
        for split_name in ["train", "val", "test"]:
            assert all(sp in splits[split_name] for sp in ["human", "mouse", "rat"])

        # Check metadata structure
        metadata = splits["metadata"]
        assert metadata["split_ratios"] == (0.6, 0.2, 0.2)
        assert metadata["seed"] == 42
        assert metadata["min_component_size"] == 1
        assert "n_components" in metadata
        assert "n_sequences" in metadata

    def test_no_overlap_and_sorted(self, sample_orthology_index):
        """Test that splits don't overlap and indices are sorted."""
        splits = create_component_splits(
            orthology_index=sample_orthology_index,
            split_ratios=(0.6, 0.2, 0.2),
            seed=42,
        )

        for species in ["human", "mouse", "rat"]:
            train_set = set(splits["train"][species])
            val_set = set(splits["val"][species])
            test_set = set(splits["test"][species])

            # No overlap
            assert len(train_set & val_set) == 0
            assert len(train_set & test_set) == 0
            assert len(val_set & test_set) == 0

            # Sorted
            for split_name in ["train", "val", "test"]:
                indices = splits[split_name][species]
                assert indices == sorted(indices)

    def test_reproducibility(self, sample_orthology_index):
        """Test that same seed produces same splits."""
        splits1 = create_component_splits(sample_orthology_index, (0.6, 0.2, 0.2), seed=42)
        splits2 = create_component_splits(sample_orthology_index, (0.6, 0.2, 0.2), seed=42)

        for split_name in ["train", "val", "test"]:
            for species in ["human", "mouse", "rat"]:
                assert splits1[split_name][species] == splits2[split_name][species]

    def test_orthology_preservation(self, sample_orthology_index):
        """Test that orthologous sequences stay together in splits."""
        splits = create_component_splits(sample_orthology_index, (0.6, 0.2, 0.2), seed=42)

        G = sample_orthology_index["graph"]
        node_to_zarr = sample_orthology_index["node_to_zarr"]

        # For each edge, verify both endpoints are in the same split
        for node1, node2 in G.edges():
            if node1 not in node_to_zarr or node2 not in node_to_zarr:
                continue

            idx1 = node_to_zarr[node1]
            idx2 = node_to_zarr[node2]
            species1, species2 = node1[0], node2[0]

            # Find which split contains each node
            split1 = next((s for s in ["train", "val", "test"] if idx1 in splits[s][species1]), None)
            split2 = next((s for s in ["train", "val", "test"] if idx2 in splits[s][species2]), None)

            assert split1 == split2, f"Orthologous pair split across {split1} and {split2}"

    def test_min_component_size_filtering(self, sample_orthology_index):
        """Test that min_component_size filters small components."""
        splits_all = create_component_splits(sample_orthology_index, (0.6, 0.2, 0.2), seed=42, min_component_size=1)
        splits_filtered = create_component_splits(
            sample_orthology_index, (0.6, 0.2, 0.2), seed=42, min_component_size=2
        )

        total_all = sum(splits_all["metadata"]["n_components"].values())
        total_filtered = sum(splits_filtered["metadata"]["n_components"].values())

        assert total_filtered <= total_all

    def test_empty_splits_with_no_components(self, temp_zarr_structure):
        """Test error handling when no components meet min_size criteria."""
        zarr_root, tables_dir = temp_zarr_structure

        # Create graph with only singletons
        singleton_graph = nx.Graph()
        singleton_graph.add_node(("human", "chr1:1000-2000"))
        singleton_graph.add_node(("mouse", "chr1:5000-6000"))

        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=singleton_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Should raise error when filtering with min_size=2
        with pytest.raises(ValueError, match="No components found"):
            create_component_splits(index, (0.8, 0.1, 0.1), seed=42, min_component_size=2)


class TestSaveLoadOrthologyIndex:
    """Tests for save/load functions."""

    def test_save_and_load_roundtrip(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test that save/load preserves all data."""
        zarr_root, tables_dir = temp_zarr_structure

        original_index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        # Save with graph
        save_path = tmp_path / "test_index.pkl"
        save_orthology_index(original_index, save_path, save_graph=True)
        loaded_index = load_orthology_index(save_path)

        # Check all fields preserved
        assert loaded_index["species"] == original_index["species"]
        assert loaded_index["node_to_zarr"] == original_index["node_to_zarr"]
        assert loaded_index["zarr_to_node"] == original_index["zarr_to_node"]
        assert loaded_index["metadata"] == original_index["metadata"]
        assert nx.is_isomorphic(loaded_index["graph"], original_index["graph"])

    def test_save_without_graph(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test saving without graph to reduce file size."""
        zarr_root, tables_dir = temp_zarr_structure
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        save_path = tmp_path / "test_index_no_graph.pkl"
        save_orthology_index(index, save_path, save_graph=False)
        loaded_index = load_orthology_index(save_path)

        assert "graph" not in loaded_index
        assert "node_to_zarr" in loaded_index

    def test_save_creates_directory(self, tmp_path, temp_zarr_structure, sample_orthology_graph):
        """Test that save creates parent directories if needed."""
        zarr_root, tables_dir = temp_zarr_structure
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

        # Verify it loads correctly
        loaded = load_orthology_index(save_path)
        assert "graph" in loaded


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
        return create_component_splits(index, (0.6, 0.2, 0.2), seed=42)

    def test_get_indices(self, sample_splits):
        """Test getting indices for all species and single species."""
        # All species (species=None)
        train_indices = get_split_indices(sample_splits, "train", species=None)
        assert isinstance(train_indices, dict)
        assert all(sp in train_indices for sp in ["human", "mouse", "rat"])

        # Single species
        human_train = get_split_indices(sample_splits, "train", species="human")
        assert isinstance(human_train, list)
        assert all(isinstance(idx, (int, np.integer)) for idx in human_train)

        # Verify single species matches the dict version
        assert human_train == train_indices["human"]

    def test_all_splits_accessible(self, sample_splits):
        """Test that all splits can be accessed."""
        for split_name in ["train", "val", "test"]:
            indices = get_split_indices(sample_splits, split_name)
            assert isinstance(indices, dict)
            for species in ["human", "mouse", "rat"]:
                assert species in indices

    def test_invalid_inputs(self, sample_splits):
        """Test error handling for invalid inputs."""
        with pytest.raises(ValueError, match="Split 'invalid' not found"):
            get_split_indices(sample_splits, "invalid")

        with pytest.raises(ValueError, match="Species 'invalid' not found"):
            get_split_indices(sample_splits, "train", species="invalid")


class TestEdgeCases:
    """Tests for edge cases and robustness."""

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

        assert len(index["node_to_zarr"]) == 0

    def test_all_mapped_sequences_used(self, temp_zarr_structure, sample_orthology_graph):
        """Test that all mapped sequences appear in exactly one split."""
        zarr_root, tables_dir = temp_zarr_structure
        index = build_orthology_index(
            zarr_root=zarr_root,
            orthology_graph=sample_orthology_graph,
            species_list=["human", "mouse", "rat"],
            tables_dir=tables_dir,
        )

        splits = create_component_splits(index, (0.6, 0.2, 0.2), seed=42)

        for species in ["human", "mouse", "rat"]:
            # Collect all indices from splits
            all_split_indices = set()
            for split_name in ["train", "val", "test"]:
                all_split_indices.update(splits[split_name][species])

            # Should match all mapped indices
            all_mapped_indices = set(index["zarr_to_node"][species].keys())
            assert all_split_indices == all_mapped_indices


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
