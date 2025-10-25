"""
Integration tests for the training pipeline.
"""

import tempfile
from pathlib import Path

import lightning as L
import pytest
import torch

from enhancerdesigner.data.lightning_datamodule import EnformerDataModule
from enhancerdesigner.models.ligthning_enformer import EnformerLightningModule

# ============================================================================
# Mock Components
# ============================================================================


class MockEnformerModel(torch.nn.Module):
    """Mock Enformer model for testing."""

    def __init__(self, species_list, target_names):
        super().__init__()
        self.species_list = species_list if isinstance(species_list, list) else [species_list]
        self.target_names = target_names
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

        if isinstance(target_names, dict):
            self.num_tracks = {species: len(names) for species, names in target_names.items()}
        else:
            self.num_tracks = len(target_names)

    def forward(self, seq):
        B = seq.size(0)

        if isinstance(self.target_names, dict):
            outputs = {}
            for species in self.species_list:
                num_tracks = self.num_tracks[species]
                base = torch.rand(B, 896, num_tracks) * self.dummy_param.abs()
                outputs[species] = torch.nn.functional.softplus(base) + 1e-6
            return outputs
        else:
            base = torch.rand(B, 896, self.num_tracks) * self.dummy_param.abs()
            return torch.nn.functional.softplus(base) + 1e-6


class MockSingleSpecieDataset:
    """Mock single-species dataset."""

    def __init__(self, zarr_root, index_dir, split, species):
        self.zarr_root = zarr_root
        self.index_dir = index_dir
        self.split = split
        self.species = species
        self.celltype_names = ["track1", "track2", "track3"]

    def __len__(self):
        return 8 if self.split == "train" else 4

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
        return 16 if self.split == "train" else 8

    def __getitem__(self, idx):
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
    """Mock collate function that groups by species."""
    # Group by species
    batch_dict = {}
    for item in batch:
        species = item["species"]
        if species not in batch_dict:
            batch_dict[species] = {"seq": [], "target": [], "mask": []}

        batch_dict[species]["seq"].append(item["seq"])
        batch_dict[species]["target"].append(item["target"])
        batch_dict[species]["mask"].append(item["mask"])

    # Stack tensors
    for species in batch_dict:
        batch_dict[species]["seq"] = torch.stack(batch_dict[species]["seq"])
        batch_dict[species]["target"] = torch.stack(batch_dict[species]["target"])
        batch_dict[species]["mask"] = torch.stack(batch_dict[species]["mask"])

    return batch_dict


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
def mock_all_components(monkeypatch):
    """Automatically mock all components."""
    monkeypatch.setattr(
        "enhancerdesigner.models.ligthning_enformer.create_model",
        lambda species_list, target_names, **kwargs: MockEnformerModel(species_list, target_names),
    )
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
# Integration Tests: Single Species
# ============================================================================


class TestSingleSpeciesIntegration:
    """Integration tests for single-species training."""

    def test_complete_training_loop(self, temp_paths):
        """Test complete single-species training loop."""
        zarr_root, index_dir = temp_paths

        # Create datamodule
        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        # Setup to get target names
        datamodule.setup(stage="train")

        # Create model
        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        # Create trainer
        trainer = L.Trainer(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        # Train
        trainer.fit(model, datamodule)

        # Verify training completed
        assert trainer.current_epoch == 2

    def test_training_with_validation(self, temp_paths):
        """Test training with validation step."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        # Train (includes validation)
        trainer.fit(model, datamodule)

        # Validation should have been called
        assert trainer.current_epoch == 1

    def test_training_updates_parameters(self, temp_paths):
        """Test that training actually updates model parameters."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-3},  # Higher LR for observable change
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        # Store initial parameters
        initial_params = [p.clone() for p in model.parameters()]

        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        trainer.fit(model, datamodule)

        # Check that parameters changed
        changed = any(
            not torch.allclose(initial, current, atol=1e-6)
            for initial, current in zip(initial_params, model.parameters(), strict=False)
        )
        assert changed, "Parameters should be updated during training"

    def test_checkpoint_saving(self, temp_paths):
        """Test checkpoint saving during training."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        # Create checkpoint callback
        checkpoint_dir = temp_paths[0] / "checkpoints"
        checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="test-{epoch:02d}",
            save_top_k=1,
            monitor="val/loss",
            mode="min",
        )

        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            callbacks=[checkpoint_callback],
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        trainer.fit(model, datamodule)

        # Check checkpoint was saved
        assert checkpoint_dir.exists()
        checkpoints = list(checkpoint_dir.glob("*.ckpt"))
        assert len(checkpoints) > 0


# ============================================================================
# Integration Tests: Multi Species
# ============================================================================


class TestMultiSpeciesIntegration:
    """Integration tests for multi-species training."""

    def test_complete_training_loop(self, temp_paths):
        """Test complete multi-species training loop."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        trainer = L.Trainer(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        trainer.fit(model, datamodule)

        assert trainer.current_epoch == 2

    def test_multi_species_validation(self, temp_paths):
        """Test multi-species training with validation."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        trainer.fit(model, datamodule)

        assert trainer.current_epoch == 1


# ============================================================================
# Integration Tests: Edge Cases
# ============================================================================


class TestIntegrationEdgeCases:
    """Test edge cases in integration."""

    def test_small_batch_size(self, temp_paths):
        """Test training with batch size 1."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=1,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        # Should work without error
        trainer.fit(model, datamodule)

    def test_fast_dev_run(self, temp_paths):
        """Test Lightning's fast_dev_run for sanity check."""
        zarr_root, index_dir = temp_paths

        datamodule = EnformerDataModule(
            zarr_root=zarr_root,
            index_dir=index_dir,
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = EnformerLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
        )

        trainer = L.Trainer(
            fast_dev_run=True,
            accelerator="cpu",
            devices=1,
            logger=False,
        )

        # Should run 1 batch of train/val without error
        trainer.fit(model, datamodule)
