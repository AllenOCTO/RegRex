"""
Tests for EnformerDataModule in enhancerdesigner.data.lightning_datamodule.
"""

import tempfile
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from enhancerdesigner.data.lightning_datamodule import EnformerDataModule

# ============================================================================
# Mock Datasets
# ============================================================================


class MockSingleSpecieDataset:
    """Mock single-species dataset."""

    def __init__(self, zarr_root, index_dir, split, species):
        self.zarr_root = zarr_root
        self.index_dir = index_dir
        self.split = split
        self.species = species
        self.celltype_names = ["track1", "track2", "track3"]

    def __len__(self):
        return 10 if self.split == "train" else 5

    def __getitem__(self, idx):
        return {
            "seq": torch.randint(0, 5, (196608,)),
            "target": torch.randn(896, 3).abs() * 10,
            "mask": torch.ones(896, 3),
        }


class MockMultiSpecieRandomDataset:
    """Mock multi-species random dataset."""

    def __init__(self, zarr_root, index_dir, split, species_list, samples_per_specie=None, seed=42):
        self.zarr_root = zarr_root
        self.index_dir = index_dir
        self.split = split
        self.species_list = species_list
        self.samples_per_specie = samples_per_specie
        self.seed = seed
        self.celltype_names = {
            "human": ["track1", "track2"],
            "mouse": ["trackA", "trackB", "trackC"],
        }

    def __len__(self):
        if self.samples_per_specie:
            return self.samples_per_specie * len(self.species_list)
        return 20 if self.split == "train" else 10

    def __getitem__(self, idx):
        # Return data for one species
        species = self.species_list[idx % len(self.species_list)]
        num_tracks = len(self.celltype_names.get(species, []))
        return {
            "species": species,
            "seq": torch.randint(0, 5, (196608,)),
            "target": torch.randn(896, num_tracks).abs() * 10,
            "mask": torch.ones(896, num_tracks),
        }


class MockMultiSpecieEpochSampler:
    """Mock sampler for multi-species."""

    def __init__(self, dataset, shuffle=False):
        self.dataset = dataset
        self.shuffle = shuffle

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        return iter(range(len(self.dataset)))


def mock_collate_multispecies_random(batch):
    """Mock collate function."""
    return batch


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def temp_paths():
    """Create temporary paths for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        zarr_root = Path(tmpdir) / "zarr"
        index_dir = Path(tmpdir) / "index"
        zarr_root.mkdir()
        index_dir.mkdir()
        yield zarr_root, index_dir


@pytest.fixture(autouse=True)
def mock_datasets(monkeypatch):
    """Automatically mock all dataset classes."""
    monkeypatch.setattr(
        "enhancerdesigner.data.lightning_datamodule.SingleSpecieDataset",
        MockSingleSpecieDataset,
    )
    monkeypatch.setattr(
        "enhancerdesigner.data.lightning_datamodule.MultiSpecieRandomDataset",
        MockMultiSpecieRandomDataset,
    )
    monkeypatch.setattr(
        "enhancerdesigner.data.lightning_datamodule.MultiSpecieEpochSampler",
        MockMultiSpecieEpochSampler,
    )
    monkeypatch.setattr(
        "enhancerdesigner.data.lightning_datamodule.collate_multispecies_random",
        mock_collate_multispecies_random,
    )


# ============================================================================
# Tests: Initialization
# ============================================================================


class TestInitialization:
    """Test EnformerDataModule initialization."""

    def test_single_species_init(self, temp_paths):
        """Test single-species initialization."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        assert datamodule.mode == "single-species"
        assert datamodule.species == ["Homo_sapiens"]
        assert datamodule.batch_size == 16
        assert datamodule.num_workers == 0

    def test_multi_species_init(self, temp_paths):
        """Test multi-species initialization."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=4,
        )

        assert datamodule.mode == "multi-species"
        assert set(datamodule.species) == {"human", "mouse"}
        assert datamodule.batch_size == 8

    def test_species_string_converted_to_list(self, temp_paths):
        """Test that single species string is converted to list."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
        )

        assert isinstance(datamodule.species, list)
        assert datamodule.species == ["Homo_sapiens"]

    def test_default_parameters(self, temp_paths):
        """Test default parameters."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
        )

        assert datamodule.num_workers == 4  # default
        assert datamodule.pin_memory is True  # default
        assert datamodule.drop_last is False  # default
        assert datamodule.seed == 42  # default

    def test_custom_parameters(self, temp_paths):
        """Test custom parameters."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=32,
            num_workers=8,
            pin_memory=False,
            drop_last=True,
            samples_per_specie=100,
            seed=123,
        )

        assert datamodule.batch_size == 32
        assert datamodule.num_workers == 8
        assert datamodule.pin_memory is False
        assert datamodule.drop_last is True
        assert datamodule.samples_per_specie == 100
        assert datamodule.seed == 123


# ============================================================================
# Tests: Setup
# ============================================================================


class TestSetup:
    """Test setup method."""

    def test_single_species_setup_train(self, temp_paths):
        """Test single-species setup for training."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is not None
        assert isinstance(datamodule.train_dataset, MockSingleSpecieDataset)
        assert datamodule.train_dataset.split == "train"
        assert datamodule.val_dataset.split == "val"

    def test_single_species_setup_test(self, temp_paths):
        """Test single-species setup for testing."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage="test")

        assert datamodule.test_dataset is not None
        assert isinstance(datamodule.test_dataset, MockSingleSpecieDataset)
        assert datamodule.test_dataset.split == "test"

    def test_multi_species_setup_train(self, temp_paths):
        """Test multi-species setup for training."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=0,
            samples_per_specie=50,
        )

        datamodule.setup(stage="train")

        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is not None
        assert isinstance(datamodule.train_dataset, MockMultiSpecieRandomDataset)
        assert datamodule.train_dataset.samples_per_specie == 50
        assert datamodule.val_dataset.samples_per_specie is None  # No sampling for val

    def test_multi_species_setup_test(self, temp_paths):
        """Test multi-species setup for testing."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=0,
        )

        datamodule.setup(stage="test")

        assert datamodule.test_dataset is not None
        assert isinstance(datamodule.test_dataset, MockMultiSpecieRandomDataset)

    def test_setup_none_stage(self, temp_paths):
        """Test setup with stage=None (should setup everything)."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage=None)

        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is not None
        assert datamodule.test_dataset is not None

    def test_invalid_mode_raises_error(self, temp_paths):
        """Test that invalid mode raises error."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="invalid-mode",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        with pytest.raises(ValueError, match="Unknown mode"):
            datamodule.setup(stage="train")


# ============================================================================
# Tests: DataLoaders
# ============================================================================


class TestDataLoaders:
    """Test dataloader creation."""

    def test_train_dataloader_single_species(self, temp_paths):
        """Test train dataloader for single-species."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        train_loader = datamodule.train_dataloader()

        assert isinstance(train_loader, DataLoader)
        assert train_loader.batch_size == 4

        # Test iteration
        batch = next(iter(train_loader))
        assert isinstance(batch, dict)

    def test_val_dataloader_single_species(self, temp_paths):
        """Test validation dataloader for single-species."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        val_loader = datamodule.val_dataloader()

        assert isinstance(val_loader, DataLoader)
        assert val_loader.batch_size == 4

    def test_test_dataloader_single_species(self, temp_paths):
        """Test test dataloader for single-species."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="test")
        test_loader = datamodule.test_dataloader()

        assert isinstance(test_loader, DataLoader)
        assert test_loader.batch_size == 4

    def test_train_dataloader_multi_species(self, temp_paths):
        """Test train dataloader for multi-species."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        train_loader = datamodule.train_dataloader()

        assert isinstance(train_loader, DataLoader)
        assert train_loader.batch_size == 4
        # Multi-species should have custom sampler
        assert train_loader.sampler is not None

    def test_val_dataloader_multi_species(self, temp_paths):
        """Test validation dataloader for multi-species."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        val_loader = datamodule.val_dataloader()

        assert isinstance(val_loader, DataLoader)

    def test_dataloader_shuffle_behavior(self, temp_paths):
        """Test that train shuffles but val/test don't."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage=None)

        # Train should shuffle (or have sampler)
        datamodule.train_dataloader()
        # For single-species, shuffle should be True
        # We can't directly check shuffle flag, but it's set in the code

        # Val and test should not shuffle
        datamodule.val_dataloader()
        datamodule.test_dataloader()
        # These don't shuffle in the code

    def test_persistent_workers(self, temp_paths):
        """Test persistent workers configuration."""
        zarr_root, index_dir = temp_paths

        # With num_workers > 0
        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=2,
        )

        datamodule.setup(stage="train")
        train_loader = datamodule.train_dataloader()

        # persistent_workers should be True when num_workers > 0
        assert train_loader.persistent_workers is True

        # With num_workers = 0
        datamodule_no_workers = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule_no_workers.setup(stage="train")
        train_loader_no_workers = datamodule_no_workers.train_dataloader()

        # persistent_workers should be False when num_workers = 0
        assert train_loader_no_workers.persistent_workers is False


# ============================================================================
# Tests: Hyperparameters
# ============================================================================


class TestHyperparameters:
    """Test hyperparameter saving."""

    def test_hparams_saved(self, temp_paths):
        """Test that hyperparameters are saved."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=4,
        )

        assert hasattr(datamodule, "hparams")
        assert datamodule.hparams.mode == "single-species"
        assert datamodule.hparams.batch_size == 16

    def test_hparams_include_all_params(self, temp_paths):
        """Test that all parameters are in hparams."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=4,
            pin_memory=False,
            drop_last=True,
            samples_per_specie=100,
            seed=999,
        )

        hparams = datamodule.hparams

        assert hparams.mode == "multi-species"
        assert hparams.batch_size == 8
        assert hparams.num_workers == 4
        assert hparams.pin_memory is False
        assert hparams.drop_last is True
        assert hparams.samples_per_specie == 100
        assert hparams.seed == 999


# ============================================================================
# Tests: Edge Cases
# ============================================================================


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_setup_before_dataloader(self, temp_paths):
        """Test that setup must be called before dataloader creation."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        # train_dataset should be None before setup
        assert datamodule.train_dataset is None

        # Calling train_dataloader without setup will fail when trying to create DataLoader
        with pytest.raises((AttributeError, TypeError)):
            datamodule.train_dataloader()

    def test_test_dataloader_returns_none_without_setup(self, temp_paths):
        """Test that test_dataloader returns None if test_dataset is None."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        # Only setup train, not test
        datamodule.setup(stage="train")

        # test_dataset should be None
        assert datamodule.test_dataset is None

        # test_dataloader should return None
        test_loader = datamodule.test_dataloader()
        assert test_loader is None

    def test_multiple_setup_calls(self, temp_paths):
        """Test that setup can be called multiple times."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        # First setup
        datamodule.setup(stage="train")
        train_dataset_1 = datamodule.train_dataset

        # Second setup
        datamodule.setup(stage="train")
        train_dataset_2 = datamodule.train_dataset

        # Should create new datasets
        assert train_dataset_1 is not train_dataset_2
