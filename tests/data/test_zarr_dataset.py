"""
Tests for datasets in enhancerdesigner.data.zarr_dataset
"""

import numpy as np
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from enhancerdesigner.data.zarr_dataset import (
    MultiSpecieEpochSampler,
    MultiSpecieRandomDataset,
    SingleSpecieDataset,
    collate_multispecies_random,
)


# ==============================================================================
# Fixtures: Create toy datasets
# ==============================================================================
@pytest.fixture
def toy_zarr_data(tmp_path):
    """
    Create a minimal toy zarr dataset with 3 species for testing.

    Returns:
        dict with keys: zarr_root, index_dir, species_list, dataset_info
    """
    zarr_root = tmp_path / "test.zarr"
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    # Create zarr store
    root = zarr.open_group(str(zarr_root), mode="w")

    # Dataset parameters
    species_list = ["human", "mouse", "rat"]
    L = 1000  # sequence length (shorter for testing)
    T = 8  # number of bins
    C = 5  # number of cell types

    # Number of samples per species (different sizes to test handling)
    n_samples = {
        "human": 100,
        "mouse": 80,
        "rat": 60,
    }

    # Create data for each species
    for species, n in n_samples.items():
        grp = root.create_group(species)

        # Sequences (uint8 indices)
        grp.create_array("seq", data=np.random.randint(0, 5, size=(n, L), dtype=np.uint8))  # shape=(n, L) dtype="uint8"

        # Targets (float32), have to be positive (there aren't negative values in real data)
        grp.create_array(
            "target", data=np.abs(np.random.randn(n, T, C)).astype(np.float32)
        )  # shape=(n, T, C)  dtype="float32"

        # Masks (float32)
        grp.create_array("mask", data=np.ones((n, T, C), dtype=np.float32))  # shape=(n, T, C),  dtype="float32"

        # Similarity (2 other species)
        n_other = len(species_list) - 1
        similarity_data = np.random.uniform(0, 100, size=(n, n_other)).astype(np.float32)
        sim_arr = grp.create_array("similarity", data=similarity_data)  # shape=(n, n_other),  dtype="float32"
        other_species = [s for s in species_list if s != species]
        sim_arr.attrs["target_species"] = other_species

        # check shapes and dtypes
        assert grp["seq"].shape == (n, L) and grp["seq"].dtype == np.uint8
        assert grp["target"].shape == (n, T, C) and grp["target"].dtype == np.float32
        assert grp["mask"].shape == (n, T, C) and grp["mask"].dtype == np.float32
        assert grp["similarity"].shape == (n, n_other) and grp["similarity"].dtype == np.float32
        assert grp["similarity"].attrs["target_species"] == other_species

    # Create splits (60/20/20 train/val/test)
    splits = {
        "train": {},
        "val": {},
        "test": {},
    }

    for species, n in n_samples.items():
        indices = np.arange(n)
        np.random.shuffle(indices)

        n_train = int(0.6 * n)
        n_val = int(0.2 * n)

        splits["train"][species] = indices[:n_train].tolist()
        splits["val"][species] = indices[n_train : n_train + n_val].tolist()
        splits["test"][species] = indices[n_train + n_val :].tolist()

    # Save splits
    import pickle

    with open(index_dir / "splits.pkl", "wb") as f:
        pickle.dump(splits, f)

    return {
        "zarr_root": zarr_root,
        "index_dir": index_dir,
        "species_list": species_list,
        "n_samples": n_samples,
        "splits": splits,
        "L": L,
        "T": T,
        "C": C,
    }


# ==============================================================================
# Tests: SingleSpecieDataset
# ==============================================================================
def test_single_specie_dataset_basic(toy_zarr_data):
    """Test basic SingleSpecieDataset functionality."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species="human",
    )

    # Check length
    expected_len = len(toy_zarr_data["splits"]["train"]["human"])
    assert len(dataset) == expected_len

    # Check sample structure
    sample = dataset[0]
    assert "seq" in sample
    assert "target" in sample
    assert "mask" in sample
    assert "species" in sample
    assert "similarity" in sample
    assert "index" in sample

    # Check shapes
    assert sample["seq"].shape == (toy_zarr_data["L"],)
    assert sample["target"].shape == (toy_zarr_data["T"], toy_zarr_data["C"])
    assert sample["mask"].shape == (toy_zarr_data["T"], toy_zarr_data["C"])
    assert sample["similarity"].shape == (2,)  # 2 other species

    # Check types
    assert sample["seq"].dtype == torch.int64
    assert sample["target"].dtype == torch.float32
    assert sample["mask"].dtype == torch.float32
    assert sample["species"] == "human"


def test_single_specie_dataloader_no_shuffle(toy_zarr_data):
    """Test single-species dataloader without shuffling."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species="mouse",
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=False,
    )

    loader_second = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=False,
    )

    # make sure both loaders yield the same order
    for batch1, batch2 in zip(loader, loader_second, strict=False):
        assert torch.equal(batch1["seq"], batch2["seq"]), "Expected same sequences in same order"
        assert torch.equal(batch1["target"], batch2["target"]), "Expected same targets in same order"
        assert torch.equal(batch1["mask"], batch2["mask"]), "Expected same masks in same order"
        for s1, s2 in zip(batch1["species"], batch2["species"], strict=False):
            assert s1 == s2, "Expected same species in same order"

    # Check metadata
    assert dataset.species == "mouse", "Dataset species should be 'mouse'"
    assert dataset.has_similarity, "Dataset should have similarity"
    assert len(dataset.similarity_species) == 2, "Should have 2 similarity species"

    # Get first batch
    batch = next(iter(loader))

    # Check batch structure
    assert "seq" in batch, "Batch should contain 'seq'"
    assert "target" in batch, "Batch should contain 'target'"
    assert "mask" in batch, "Batch should contain 'mask'"
    assert "species" in batch, "Batch should contain 'species'"

    # Check batch shapes
    assert batch["seq"].shape == (8, toy_zarr_data["L"])
    assert batch["target"].shape == (8, toy_zarr_data["T"], toy_zarr_data["C"])
    assert batch["mask"].shape == (8, toy_zarr_data["T"], toy_zarr_data["C"])
    assert len(batch["species"]) == 8
    assert all(s == "mouse" for s in batch["species"])


def test_single_specie_dataloader_with_shuffle(toy_zarr_data):
    """Test that shuffling produces different orders."""
    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species="human",
    )

    loader1 = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=True,
    )

    loader2 = DataLoader(
        dataset,
        batch_size=8,
        num_workers=0,
        shuffle=True,
    )

    # Get first batches
    batch1 = next(iter(loader1))
    batch2 = next(iter(loader2))

    # Indices should be different (with high probability)
    indices1 = batch1["index"]
    indices2 = batch2["index"]

    # At least some indices should differ
    assert not all(i1 == i2 for i1, i2 in zip(indices1, indices2, strict=False))


def test_single_specie_ddp_simulation(toy_zarr_data):
    """Simulate DDP with 2 GPUs and verify no overlap."""
    from torch.utils.data.distributed import DistributedSampler

    batch_size = 4
    world_size = 2

    dataset = SingleSpecieDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species="human",
    )

    # Create distributed samplers for each rank
    sampler_rank0 = DistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=False)
    sampler_rank1 = DistributedSampler(dataset, num_replicas=world_size, rank=1, shuffle=False)

    # Create loaders for each rank
    loader_rank0 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank0,
        num_workers=0,
    )

    loader_rank1 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank1,
        num_workers=0,
    )

    # Collect indices from first batch of each loader
    batch_rank0 = next(iter(loader_rank0))
    batch_rank1 = next(iter(loader_rank1))

    indices_rank0 = set(batch_rank0["index"].tolist())
    indices_rank1 = set(batch_rank1["index"].tolist())

    # Check no overlap
    assert len(indices_rank0 & indices_rank1) == 0, "DDP ranks should have no overlapping samples"

    # Check each rank gets batch_size samples
    assert len(indices_rank0) == batch_size
    assert len(indices_rank1) == batch_size


# ==============================================================================
# Tests: MultiSpecieRandomDataset
# ==============================================================================


def test_multispecie_random_dataset_basic(toy_zarr_data):
    """Test basic MultiSpecieRandomDataset functionality."""
    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
    )

    # Check length (should be smallest dataset size)
    min_size = min(len(toy_zarr_data["splits"]["train"][s]) for s in toy_zarr_data["species_list"])
    assert len(dataset) == min_size

    # Get sample (returns bundled dict)
    bundled_sample = dataset[0]

    # Check all species present
    assert set(bundled_sample.keys()) == set(toy_zarr_data["species_list"])

    # Check each species's sample
    for species in toy_zarr_data["species_list"]:
        sample = bundled_sample[species]
        assert "seq" in sample
        assert "target" in sample
        assert "mask" in sample
        assert sample["species"] == species


def test_multispecie_random_dataloader_no_shuffle(toy_zarr_data):
    """Test multi-species dataloader without shuffling."""
    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
        seed=42,
    )

    sampler = MultiSpecieEpochSampler(dataset, shuffle=False)

    loader = DataLoader(
        dataset,
        batch_size=4,
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    # Get first batch
    bundled_batch = next(iter(loader))

    # Check all species present
    assert set(bundled_batch.keys()) == set(toy_zarr_data["species_list"])

    # Check each species's batch
    for species in toy_zarr_data["species_list"]:
        batch = bundled_batch[species]

        # Check shapes
        assert batch["seq"].shape == (4, toy_zarr_data["L"])
        assert batch["target"].shape == (4, toy_zarr_data["T"], toy_zarr_data["C"])
        assert batch["mask"].shape == (4, toy_zarr_data["T"], toy_zarr_data["C"])

        # Check all samples are from correct species
        assert all(s == species for s in batch["species"])


def test_multispecie_random_dataloader_with_shuffle(toy_zarr_data):
    """Test that shuffling produces different orders."""
    dataset1 = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
        seed=42,
    )

    dataset2 = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
        seed=99,  # Different seed
    )

    sampler1 = MultiSpecieEpochSampler(dataset1, shuffle=True)
    sampler2 = MultiSpecieEpochSampler(dataset2, shuffle=True)

    loader1 = DataLoader(
        dataset1,
        batch_size=4,
        sampler=sampler1,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    loader2 = DataLoader(
        dataset2,
        batch_size=4,
        sampler=sampler2,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    # Get first batches
    batch1 = next(iter(loader1))
    batch2 = next(iter(loader2))

    # Check that at least one species has different indices
    differs = False
    for species in toy_zarr_data["species_list"]:
        indices1 = batch1[species]["index"]
        indices2 = batch2[species]["index"]
        if not all(i1 == i2 for i1, i2 in zip(indices1, indices2, strict=False)):
            differs = True
            break

    assert differs, "Different seeds should produce different sample orders"


def test_multispecie_random_ddp_simulation(toy_zarr_data):
    """Simulate DDP with 2 GPUs for multi-species dataset."""
    from torch.utils.data.distributed import DistributedSampler

    batch_size = 4
    world_size = 2
    seed = 42

    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
        seed=seed,
    )

    # Create distributed samplers for each rank
    # Note: In reality, Lightning wraps our MultiSpecieEpochSampler with DistributedSampler
    sampler_rank0 = DistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=False)
    sampler_rank1 = DistributedSampler(dataset, num_replicas=world_size, rank=1, shuffle=False)

    # Create loaders for each rank
    loader_rank0 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank0,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    loader_rank1 = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler_rank1,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    # Get first batch from each rank
    batch_rank0 = next(iter(loader_rank0))
    batch_rank1 = next(iter(loader_rank1))

    # Check no overlap for each species
    for species in toy_zarr_data["species_list"]:
        indices_rank0 = set(batch_rank0[species]["index"])
        indices_rank1 = set(batch_rank1[species]["index"])

        # No overlap between ranks
        assert len(indices_rank0 & indices_rank1) == 0, f"DDP ranks should have no overlapping samples for {species}"

        # Each rank gets batch_size samples per species
        assert len(indices_rank0) == batch_size
        assert len(indices_rank1) == batch_size


def test_multispecie_random_unequal_sizes(toy_zarr_data):
    """Test that unequal dataset sizes are handled correctly."""
    # Use explicit samples_per_specie
    samples_per_specie = 50

    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
        samples_per_specie=samples_per_specie,
    )

    assert len(dataset) == samples_per_specie

    # Check that smaller datasets (rat has 60 samples, using 50) don't cause issues
    for i in range(samples_per_specie):
        bundled_sample = dataset[i]
        assert len(bundled_sample) == len(toy_zarr_data["species_list"])


def test_multispecie_set_epoch(toy_zarr_data):
    """Test that set_epoch() refreshes indices correctly."""
    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=["human", "mouse"],
        seed=42,
    )

    # Get initial indices for human
    initial_indices = dataset.sampling_indices["human"].copy()

    # Set new epoch
    dataset.set_epoch(1)

    # Indices should be different
    new_indices = dataset.sampling_indices["human"]
    assert not np.array_equal(initial_indices, new_indices), "set_epoch() should generate new random indices"


def test_collate_multispecies_random(toy_zarr_data):
    """Test custom collate function directly."""
    # Create fake batch list (what __getitem__ returns)
    batch_list = []
    for i in range(4):
        bundled_sample = {
            "human": {
                "seq": torch.randint(0, 5, (100,)),
                "target": torch.randn(8, 5),
                "mask": torch.ones(8, 5),
                "index": i,
                "species": "human",
            },
            "mouse": {
                "seq": torch.randint(0, 5, (100,)),
                "target": torch.randn(8, 5),
                "mask": torch.ones(8, 5),
                "index": i + 100,
                "species": "mouse",
            },
        }
        batch_list.append(bundled_sample)

    # Collate
    bundled_batch = collate_multispecies_random(batch_list)

    # Check structure
    assert "human" in bundled_batch
    assert "mouse" in bundled_batch

    # Check shapes (batch dimension should be 4)
    assert bundled_batch["human"]["seq"].shape == (4, 100)
    assert bundled_batch["human"]["target"].shape == (4, 8, 5)
    assert bundled_batch["mouse"]["seq"].shape == (4, 100)

    # Check indices are lists
    assert isinstance(bundled_batch["human"]["index"], list)
    assert len(bundled_batch["human"]["index"]) == 4


# ==============================================================================
# Integration test
# ==============================================================================
def test_training_loop_simulation(toy_zarr_data):
    """Simulate a simple training loop to catch integration issues."""
    dataset = MultiSpecieRandomDataset(
        zarr_root=toy_zarr_data["zarr_root"],
        index_dir=toy_zarr_data["index_dir"],
        split="train",
        species_list=toy_zarr_data["species_list"],
    )

    sampler = MultiSpecieEpochSampler(dataset, shuffle=True)

    loader = DataLoader(
        dataset,
        batch_size=4,
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_multispecies_random,
    )

    # Simulate epoch
    batch_count = 0
    for bundled_batch in loader:
        batch_count += 1

        # Check we can iterate over species
        for _species, batch in bundled_batch.items():
            # Simulate forward pass
            seq = batch["seq"]
            target = batch["target"]
            mask = batch["mask"]

            # Check shapes are correct
            assert seq.shape[0] == 4  # batch size
            assert target.shape[0] == 4
            assert mask.shape[0] == 4

            # Simulate loss calculation
            loss = (target * mask).mean()
            assert loss.item() >= 0

        # Only test first few batches
        if batch_count >= 3:
            break

    assert batch_count > 0, "Should have at least one batch"
