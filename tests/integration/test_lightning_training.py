"""
Integration tests for the training pipeline.
"""

import tempfile
from collections.abc import Mapping
from pathlib import Path

import lightning as L
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.models.lightning_module import BaseLightningModule

LEARNING_RATE = 1e-4

# Minimal metrics configs
_ENFORMER_TRAIN_METRICS = [{"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"}]
_ENFORMER_VAL_METRICS = [
    {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
    {"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"},
]


class MockEnformerModel(torch.nn.Module):
    """Mock Enformer model for testing."""

    def __init__(self, species_list, target_names):
        super().__init__()
        # Convert to plain list to avoid OmegaConf issues
        if isinstance(species_list, list):
            self.species_list = list(species_list)
        else:
            self.species_list = [species_list]

        self.target_names = target_names
        self.dummy_param = torch.nn.Parameter(torch.randn(1))

        # Determine number of tracks based on target_names structure
        if isinstance(target_names, Mapping):
            self.num_tracks = {species: len(names) for species, names in target_names.items()}
        else:
            self.num_tracks = len(target_names)

    def forward(self, seq):
        B = seq.size(0)

        if isinstance(self.num_tracks, Mapping):
            # Multi-species: return dict
            outputs = {}
            for species in self.species_list:
                # Handle both string keys and potential index access
                if species in self.num_tracks:
                    num_tracks = self.num_tracks[species]
                else:
                    # Fallback: try to get from target_names
                    num_tracks = len(self.target_names[species])

                base = torch.rand(B, 896, num_tracks) * self.dummy_param.abs()
                outputs[species] = torch.nn.functional.softplus(base) + 1e-6
            return outputs
        else:
            # Single-species: return tensor
            base = torch.rand(B, 896, self.num_tracks) * self.dummy_param.abs()
            return torch.nn.functional.softplus(base) + 1e-6


class MockSingleSpecieDataset:
    def __init__(
        self,
        zarr_root,
        split,
        species,
        split_config,
        augmentations=None,
        target_array="target",
        verify_annotations=True,
        _validation=None,
        selection=None,
    ):
        self.zarr_root = zarr_root
        self.selection = selection
        self.split_config = split_config
        self.split = split
        self.species = species
        self.augmentations = augmentations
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
    def __init__(
        self,
        zarr_root,
        split,
        species_list,
        split_config,
        augmentations=None,
        target_array="target",
        verify_annotations=True,
        _validation=None,
        selection=None,
    ):
        self.zarr_root = zarr_root
        self.selection = selection
        self.split_config = split_config
        self.split = split
        self.species_list = species_list
        self.augmentations = augmentations
        self.celltype_names = {
            "human": ["track1", "track2"],
            "mouse": ["trackA", "trackB", "trackC"],
        }
        self.dataset_sizes = dict.fromkeys(species_list, len(self))

    def __len__(self):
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
    def __init__(self, dataset_sizes, seed, samples_per_specie=None):
        self.samples_per_specie = samples_per_specie or min(dataset_sizes.values())

    def __len__(self):
        return self.samples_per_specie

    def __iter__(self):
        return iter(range(self.samples_per_specie))


def mock_collate_multispecies_random(batch):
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


@pytest.fixture
def temp_paths():
    with tempfile.TemporaryDirectory() as tmpdir:
        zarr_root = Path(tmpdir) / "zarr"
        # index_dir removed
        zarr_root.mkdir()
        # index_dir removed
        yield zarr_root


@pytest.fixture(autouse=True)
def mock_all_components(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.resolve_store_path", str)
    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.ValidationSession", MagicMock())
    monkeypatch.setattr("regrex.data.loading.lightning_datamodule.prepare_validation", MagicMock())
    monkeypatch.setattr(
        "regrex.models.enformer.create_enformer",
        lambda target_names, species_list=None, **kwargs: MockEnformerModel(
            species_list or (list(target_names.keys()) if isinstance(target_names, Mapping) else ["Homo_sapiens"]),
            target_names,
        ),
    )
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


class TestSingleSpeciesIntegration:
    def test_complete_training_loop(self, temp_paths):
        zarr_root = temp_paths

        # Create datamodule
        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        # Setup to get target names
        datamodule.setup(stage="train")

        # Create model
        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create(
                {
                    "_target_": "torch.optim.Adam",
                    "lr": LEARNING_RATE * 10,
                }
            ),  # Higher LR for observable change
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE * 10,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
        )

        # Create checkpoint callback
        checkpoint_dir = temp_paths / "checkpoints"
        checkpoint_callback = L.pytorch.callbacks.ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="test-{epoch:02d}",
            save_top_k=1,
            monitor="val__loss",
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


class TestMultiSpeciesIntegration:
    def test_complete_training_loop(self, temp_paths):
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        model = BaseLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="multi-species",
            species=["human", "mouse"],
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")
        model = BaseLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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

    @pytest.mark.slow
    def test_multi_species_validation_when_rank_has_no_rows_for_species(self):
        from datetime import timedelta

        from lightning.pytorch.strategies import DDPStrategy
        from torch.utils.data import DataLoader

        from regrex.data.loading.zarr_dataset import collate_multispecies_random
        from tests.evaluation.test_predictor import _MultiHeadModel, _MultiSpeciesDataset

        vocabularies = {"human": ["h"], "mouse": ["m0", "m1"]}
        dataset = _MultiSpeciesDataset(vocabularies, rows={"human": 4, "mouse": 1})
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate_multispecies_random)
        module = BaseLightningModule(
            mode="multi-species",
            species=["human", "mouse"],
            target_names=vocabularies,
            model_config={},
            optimizer_config={},
            scheduler_config=None,
            loss_fn_config=None,
            learning_rate=0.0,
            train_metrics_config=[],
            val_metrics_config=[
                {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
                {"_target_": "regrex.training.metrics.PearsonCorrPerSequencePerTarget"},
            ],
            network=_MultiHeadModel(vocabularies),
            loss_fn=torch.nn.MSELoss(),
        )
        trainer = L.Trainer(
            accelerator="cpu",
            devices=2,
            strategy=DDPStrategy(start_method="spawn", timeout=timedelta(seconds=30)),
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )

        (result,) = trainer.validate(module, dataloaders=loader, verbose=False)

        torch.testing.assert_close(torch.tensor(result["val__loss"]), torch.tensor(2.0))
        torch.testing.assert_close(torch.tensor(result["val__loss__human"]), torch.tensor(1.0))
        torch.testing.assert_close(torch.tensor(result["val__loss__mouse"]), torch.tensor(4.0))
        torch.testing.assert_close(torch.tensor(result["val__mae__mouse"]), torch.tensor(2.0))
        torch.testing.assert_close(torch.tensor(result["val__corr__mouse__m1"]), torch.tensor(0.0))


class TestIntegrationEdgeCases:
    def test_small_batch_size(self, temp_paths):
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=1,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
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
        zarr_root = temp_paths

        datamodule = ZarrDataModule(
            zarr_root=zarr_root,
            split_config={
                "method": "chromosome",
                "train_chroms": ["chr1"],
                "val_chroms": ["chr2"],
                "test_chroms": ["chr3"],
            },
            mode="single-species",
            species="Homo_sapiens",
            batch_size=2,
            num_workers=0,
        )

        datamodule.setup(stage="train")

        model = BaseLightningModule(
            mode="single-species",
            species="Homo_sapiens",
            target_names=datamodule.train_dataset.celltype_names,
            model_config={"_target_": "regrex.models.enformer.create_enformer"},
            optimizer_config=OmegaConf.create({"_target_": "torch.optim.Adam", "lr": LEARNING_RATE}),
            scheduler_config={
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "mode": "min",
                "factor": 0.5,
                "patience": 2,
            },
            loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False, "reduction": "mean"},
            learning_rate=LEARNING_RATE,
            train_metrics_config=_ENFORMER_TRAIN_METRICS,
            val_metrics_config=_ENFORMER_VAL_METRICS,
        )

        trainer = L.Trainer(
            fast_dev_run=True,
            accelerator="cpu",
            devices=1,
            logger=False,
        )

        # Should run 1 batch of train/val without error
        trainer.fit(model, datamodule)
