"""
Tests for ZarrDataModule in regrex.data.loading.lightning_datamodule.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from regrex.data.loading.lightning_datamodule import EnformerDataModule, ZarrDataModule
from regrex.data.loading.zarr_dataset import SingleSpecieStepSampler


class MockSingleSpecieDataset:
    """Mock single-species dataset."""

    def __init__(
        self,
        zarr_root,
        split,
        species,
        split_config,
        target_array="target",
        augmentations=None,
        verify_annotations=True,
        selection=None,
        _validation=None,
    ):
        self.zarr_root = zarr_root
        self.split = split
        self.species = species
        self.split_config = split_config
        self.target_array = target_array
        self.augmentations = augmentations
        self.selection = selection
        self.celltype_names = ["track1", "track2", "track3"]

    def __len__(self):
        return 10 if self.split == "train" else 5

    def __getitem__(self, idx):
        return {
            "seq": torch.randint(0, 5, (196608,)),
            "target": torch.randn(896, 3).abs() * 10,
        }


class MockMultiSpecieRandomDataset:
    """Mock multi-species random dataset."""

    def __init__(
        self,
        zarr_root,
        split,
        species_list,
        split_config,
        target_array="target",
        augmentations=None,
        verify_annotations=True,
        selection=None,
        _validation=None,
    ):
        self.zarr_root = zarr_root
        self.split = split
        self.species_list = species_list
        self.split_config = split_config
        self.target_array = target_array
        self.augmentations = augmentations
        self.selection = selection
        self.celltype_names = {
            "human": ["track1", "track2"],
            "mouse": ["trackA", "trackB", "trackC"],
        }
        self.dataset_sizes = dict.fromkeys(species_list, 10)

    def __len__(self):
        return 10

    def __getitem__(self, idx):
        # Return bundled sample with all species (matching actual implementation)
        result = {}
        for species in self.species_list:
            num_tracks = len(self.celltype_names.get(species, []))
            result[species] = {
                "seq": torch.randint(0, 5, (196608,)),
                "target": torch.randn(896, num_tracks).abs() * 10,
                "index": idx,
            }
        return result


class MockMultiSpecieEpochSampler:
    """Mock sampler for multi-species."""

    def __init__(self, dataset_sizes, seed, samples_per_specie=None):
        self.dataset_sizes = dataset_sizes
        self.seed = seed
        self.samples_per_specie = samples_per_specie or min(dataset_sizes.values())

    def __len__(self):
        return self.samples_per_specie

    def __iter__(self):
        return iter(range(self.samples_per_specie))


def mock_collate_multispecies_random(batch):
    """Mock collate function."""
    return batch


@pytest.fixture
def temp_paths():
    """Create temporary paths for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        zarr_root = Path(tmpdir) / "zarr"
        zarr_root.mkdir()
        yield zarr_root


@pytest.fixture
def split_config():
    """Create a basic split config for testing."""
    return {
        "method": "chromosome",
        "train_chroms": ["chr1", "chr2"],
        "val_chroms": ["chr3"],
        "test_chroms": ["chr4"],
    }


@pytest.fixture(autouse=True)
def mock_datasets(monkeypatch):
    """Automatically mock all dataset classes."""
    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.resolve_store_path", str)
    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.ValidationSession", MagicMock())
    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.prepare_validation", MagicMock())
    monkeypatch.setattr(
        "regrex.data.loading.lightning_datamodule.SingleSpecieDataset",
        MockSingleSpecieDataset,
    )
    monkeypatch.setattr(
        "regrex.data.loading.lightning_datamodule.MultiSpecieRandomDataset",
        MockMultiSpecieRandomDataset,
    )
    monkeypatch.setattr(
        "regrex.data.loading.lightning_datamodule.MultiSpecieEpochSampler",
        MockMultiSpecieEpochSampler,
    )
    monkeypatch.setattr(
        "regrex.data.loading.lightning_datamodule.collate_multispecies_random",
        mock_collate_multispecies_random,
    )


class TestBackwardCompatibility:
    """Test backward-compatible aliases."""

    def test_enformer_datamodule_alias_warns(self, temp_paths, split_config):
        """Test deprecated alias emits warning and builds the same datamodule."""
        with pytest.deprecated_call(match="EnformerDataModule is deprecated"):
            datamodule = EnformerDataModule(
                zarr_root=temp_paths,
                split_config=split_config,
                mode="single-species",
                species="Homo_sapiens",
                batch_size=16,
                num_workers=0,
            )

        assert isinstance(datamodule, ZarrDataModule)


class TestInitialization:
    """Test ZarrDataModule initialization."""

    def test_single_species_init(self, temp_paths, split_config):
        """Test single-species initialization."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        assert datamodule.mode == "single-species"
        assert datamodule.species == ["Homo_sapiens"]
        assert datamodule.batch_size == 16
        assert datamodule.num_workers == 0

    def test_multi_species_init(self, temp_paths, split_config):
        """Test multi-species initialization."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=4,
        )

        assert datamodule.mode == "multi-species"
        assert set(datamodule.species) == {"human", "mouse"}
        assert datamodule.batch_size == 8

    def test_species_string_converted_to_list(self, temp_paths, split_config):
        """Test that single species string is converted to list."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
        )

        assert isinstance(datamodule.species, list)
        assert datamodule.species == ["Homo_sapiens"]

    def test_default_parameters(self, temp_paths, split_config):
        """Test default parameters."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
        )

        assert datamodule.num_workers == 4  # default
        assert datamodule.pin_memory is True  # default
        assert datamodule.drop_last is False  # default
        assert datamodule.seed == 42  # default

    def test_custom_parameters(self, temp_paths, split_config):
        """Test custom parameters."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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


class TestSetup:
    """Test setup method."""

    def test_single_species_setup_train(self, temp_paths, split_config):
        """Test single-species setup for training."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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

    def test_target_array_reaches_all_single_species_splits(self, temp_paths, split_config):
        """The configured target view is reproducibly forwarded to every split."""
        datamodule = ZarrDataModule(
            zarr_root=temp_paths,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            target_array="target_affine",
            num_workers=0,
        )

        datamodule.setup(stage=None)

        assert datamodule.hparams["target_array"] == "target_affine"
        assert datamodule.train_dataset.target_array == "target_affine"
        assert datamodule.val_dataset.target_array == "target_affine"
        assert datamodule.test_dataset.target_array == "target_affine"

    def test_augmentations_reach_train_only_single_species(self, temp_paths, split_config):
        """augmentations are forwarded to the train dataset only, never val."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
            augmentations=["reverse_complement", {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}}],
        )

        datamodule.setup(stage="train")

        assert datamodule.train_dataset.augmentations == [
            "reverse_complement",
            {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}},
        ]
        assert datamodule.val_dataset.augmentations is None

    def test_augmentations_reach_train_only_multi_species(self, temp_paths, split_config):
        """augmentations are forwarded to the train dataset only, never val."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=0,
            augmentations=["reverse_complement", {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}}],
        )

        datamodule.setup(stage="train")

        assert datamodule.train_dataset.augmentations == [
            "reverse_complement",
            {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}},
        ]
        assert datamodule.val_dataset.augmentations is None

    def test_augmentations_default_off(self, temp_paths, split_config):
        """Without explicit augmentations, train dataset stays unaugmented (backward compatible)."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        assert datamodule.train_dataset.augmentations is None

    def test_single_species_setup_test(self, temp_paths, split_config):
        """Test single-species setup for testing."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage="test")

        assert datamodule.test_dataset is not None
        assert isinstance(datamodule.test_dataset, MockSingleSpecieDataset)
        assert datamodule.test_dataset.split == "test"

    def test_multi_species_setup_train(self, temp_paths, split_config):
        """Test multi-species setup for training."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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
        sampler = datamodule.train_dataloader().sampler
        assert (sampler.samples_per_specie, sampler.seed) == (50, datamodule.seed)
        assert datamodule.val_dataloader().sampler.__class__.__name__ == "SequentialSampler"

    def test_multi_species_setup_test(self, temp_paths, split_config):
        """Test multi-species setup for testing."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=0,
        )

        datamodule.setup(stage="test")

        assert datamodule.test_dataset is not None
        assert isinstance(datamodule.test_dataset, MockMultiSpecieRandomDataset)

    def test_setup_none_stage(self, temp_paths, split_config):
        """Test setup with stage=None (should setup everything)."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        datamodule.setup(stage=None)

        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is not None
        assert datamodule.test_dataset is not None

    def test_invalid_mode_raises_error(self, temp_paths, split_config):
        """Test that invalid mode raises error."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="invalid-mode",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )

        with pytest.raises(ValueError, match="Unknown mode"):
            datamodule.setup(stage="train")

    def test_empty_val_split_skips_validation(self, temp_paths, monkeypatch):
        """Empty val_chroms makes val_dataset None and val_dataloader() return None."""

        class EmptyAwareDataset(MockSingleSpecieDataset):
            def __len__(self):
                chrom_key = f"{self.split}_chroms"
                if self.split_config.get(chrom_key) == []:
                    return 0
                return super().__len__()

        monkeypatch.setattr(
            "regrex.data.loading.lightning_datamodule.SingleSpecieDataset",
            EmptyAwareDataset,
        )

        split_config_no_val = {
            "method": "chromosome",
            "train_chroms": ["chr1"],
            "val_chroms": [],
            "test_chroms": ["chr4"],
        }
        datamodule = EnformerDataModule(
            zarr_root=temp_paths,
            split_config=split_config_no_val,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=0,
        )
        datamodule.setup(stage="train")

        assert datamodule.train_dataset is not None
        assert datamodule.val_dataset is None
        assert datamodule.val_dataloader() is None


class TestDataLoaders:
    """Test dataloader creation."""

    def test_train_dataloader_single_species(self, temp_paths, split_config):
        """Test train dataloader for single-species."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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

    def test_val_dataloader_single_species(self, temp_paths, split_config):
        """Test validation dataloader for single-species."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        val_loader = datamodule.val_dataloader()

        assert isinstance(val_loader, DataLoader)
        assert val_loader.batch_size == 4

    def test_test_dataloader_single_species(self, temp_paths, split_config):
        """Test test dataloader for single-species."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="test")
        test_loader = datamodule.test_dataloader()

        assert isinstance(test_loader, DataLoader)
        assert test_loader.batch_size == 4

    def test_train_dataloader_multi_species(self, temp_paths, split_config):
        """Test train dataloader for multi-species."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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

    def test_val_dataloader_multi_species(self, temp_paths, split_config):
        """Test validation dataloader for multi-species."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        val_loader = datamodule.val_dataloader()

        assert isinstance(val_loader, DataLoader)

    def _single_steps_datamodule(self, temp_paths, split_config, **kwargs):
        datamodule = ZarrDataModule(
            zarr_root=temp_paths,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
            species_batching="single",
            **kwargs,
        )
        datamodule.setup(stage="train")
        return datamodule

    def test_train_dataloader_single_species_steps(self, temp_paths, split_config):
        """species_batching='single' yields pre-batched one-species indices; val is unchanged."""
        datamodule = self._single_steps_datamodule(temp_paths, split_config)
        train_loader = datamodule.train_dataloader()

        assert train_loader.batch_size is None
        assert isinstance(train_loader.sampler, SingleSpecieStepSampler)
        assert (train_loader.sampler.num_replicas, train_loader.sampler.rank) == (1, 0)
        assert len(train_loader) == 10  # ceil(10 / 2) steps for each of two species
        assert {step.species for step in train_loader.sampler} == {"human", "mouse"}

        paired = ZarrDataModule(
            zarr_root=temp_paths,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
        )
        paired.setup(stage="train")
        single_val, paired_val = datamodule.val_dataloader(), paired.val_dataloader()
        assert (single_val.batch_size, type(single_val.sampler)) == (paired_val.batch_size, type(paired_val.sampler))

    def test_single_species_steps_use_trainer_ranks(self, temp_paths, split_config):
        datamodule = self._single_steps_datamodule(temp_paths, split_config)
        datamodule.trainer = MagicMock(world_size=2, global_rank=1, accumulate_grad_batches=1)
        sampler = datamodule.train_dataloader().sampler
        assert (sampler.num_replicas, sampler.rank) == (2, 1)

    def test_single_species_steps_reject_gradient_accumulation(self, temp_paths, split_config):
        datamodule = self._single_steps_datamodule(temp_paths, split_config)
        datamodule.trainer = MagicMock(world_size=1, global_rank=0, accumulate_grad_batches=4)
        with pytest.raises(ValueError, match="accumulate_grad_batches"):
            datamodule.train_dataloader()

    @pytest.mark.parametrize(
        ("find_unused", "static_graph", "accepted"), [(False, False, False), (True, True, False), (True, False, True)]
    )
    def test_single_species_steps_require_ddp_find_unused_parameters(
        self, temp_paths, split_config, find_unused, static_graph, accepted
    ):
        datamodule = self._single_steps_datamodule(temp_paths, split_config)
        wrapped = MagicMock(spec=DistributedDataParallel)
        wrapped.find_unused_parameters = find_unused
        wrapped.static_graph = static_graph
        datamodule.trainer = MagicMock(world_size=2, global_rank=0, accumulate_grad_batches=1)
        datamodule.trainer.strategy.model = wrapped
        if accepted:
            assert isinstance(datamodule.train_dataloader().sampler, SingleSpecieStepSampler)
        else:
            with pytest.raises(ValueError, match="find_unused_parameters"):
                datamodule.train_dataloader()

    def test_positional_arguments_keep_their_meaning(self, temp_paths, split_config):
        """Regression: adding species_batching must not shift augmentations and later positional arguments."""
        datamodule = ZarrDataModule(
            temp_paths, "multi-species", ["human", "mouse"], split_config, 4, 0, False, False, None, 42, []
        )
        assert datamodule.augmentations == []
        assert datamodule.species_batching == "paired"
        with pytest.raises(TypeError):
            ZarrDataModule(
                temp_paths, "multi-species", ["human"], split_config, 4, 0, False, False, None, 42, [], "target",
                True, None, 300, None, "single",
            )  # fmt: skip

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"mode": "single-species", "species": "human"}, "mode='multi-species'"),
            ({"samples_per_specie": 5}, "samples_per_specie=null"),
            ({"species_batching": "alternate"}, "'paired' or 'single'"),
        ],
    )
    def test_species_batching_rejects_undefined_options(self, temp_paths, split_config, kwargs, match):
        options = {"mode": "multi-species", "species": ["human", "mouse"], "species_batching": "single", **kwargs}
        with pytest.raises(ValueError, match=match):
            ZarrDataModule(zarr_root=temp_paths, split_config=split_config, **options)

    def test_dataloader_shuffle_behavior(self, temp_paths, split_config):
        """Test that train shuffles but val/test don't."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule.setup(stage=None)

        assert isinstance(datamodule.train_dataloader().sampler, RandomSampler)
        assert isinstance(datamodule.val_dataloader().sampler, SequentialSampler)
        assert isinstance(datamodule.test_dataloader().sampler, SequentialSampler)

    def test_persistent_workers(self, temp_paths, split_config):
        """Test persistent workers configuration."""
        zarr_root = temp_paths

        # With num_workers > 0
        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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
        datamodule_no_workers = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=4,
            num_workers=0,
        )

        datamodule_no_workers.setup(stage="train")
        train_loader_no_workers = datamodule_no_workers.train_dataloader()

        # persistent_workers should be False when num_workers = 0
        assert train_loader_no_workers.persistent_workers is False


class TestHyperparameters:
    """Test hyperparameter saving."""

    def test_hparams_saved(self, temp_paths, split_config):
        """Test that hyperparameters are saved."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=16,
            num_workers=4,
        )

        assert hasattr(datamodule, "hparams")
        assert datamodule.hparams.mode == "single-species"
        assert datamodule.hparams.batch_size == 16

    def test_hparams_include_all_params(self, temp_paths, split_config):
        """Test that all parameters are in hparams."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=8,
            num_workers=4,
            pin_memory=False,
            drop_last=True,
            samples_per_specie=100,
            seed=999,
            augmentations=["reverse_complement", {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}}],
        )

        hparams = datamodule.hparams

        assert hparams.mode == "multi-species"
        assert hparams.batch_size == 8
        assert hparams.num_workers == 4
        assert hparams.pin_memory is False
        assert hparams.drop_last is True
        assert hparams.samples_per_specie == 100
        assert hparams.seed == 999
        assert hparams.augmentations == [
            "reverse_complement",
            {"stochastic_shift": {"max_shift": 5, "p_no_shift": 0.4}},
        ]


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_setup_before_dataloader(self, temp_paths, split_config):
        """Test that setup must be called before dataloader creation."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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

    def test_test_dataloader_returns_none_without_setup(self, temp_paths, split_config):
        """Test that test_dataloader returns None if test_dataset is None."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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

    def test_multiple_setup_calls(self, temp_paths, split_config):
        """Test that setup can be called multiple times."""
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config=split_config,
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


def test_hparams_have_no_omegaconf_for_checkpoint_resume(tmp_path):
    """Regression: OmegaConf args must be stored as plain types so checkpoints load under
    torch>=2.6 weights_only=True (see #327)."""
    from omegaconf import OmegaConf

    dm = ZarrDataModule(
        zarr_root="gs://bucket/dataset.zarr",
        mode="multi-species",
        species=OmegaConf.create(["human", "mouse"]),
        split_config={"method": "orthology", "splits_dir": "gs://bucket/tables"},
        augmentations=OmegaConf.create(["reverse_complement"]),
    )
    assert not any(OmegaConf.is_config(v) for v in dm.hparams.values())

    ckpt = tmp_path / "hparams.ckpt"
    torch.save(dict(dm.hparams), ckpt)
    torch.load(ckpt, weights_only=True)  # must not raise (omegaconf globals would)
