"""
LightningDataModule for single-species and multi-species sequence-to-function training.
"""

from pathlib import Path
from typing import Literal

import lightning as L
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from enhancerdesigner.data.zarr_dataset import (
    DecimaDataset,
    MultiSpecieEpochSampler,
    MultiSpecieRandomDataset,
    SingleSpecieDataset,
    collate_multispecies_random,
)
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


class EnformerDataModule(L.LightningDataModule):
    """
    DataModule for both single-species and multi-species training.
    """

    def __init__(
        self,
        zarr_root: str | Path,
        mode: Literal["single-species", "multi-species"],
        species: str | list[str],
        split_config: dict,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = False,
        samples_per_specie: int | None = None,  # for multi-species random sampling
        seed: int = 42,  # for multi-species random sampling
    ):
        """Initialize the data module.

        Args:
            zarr_root: Path to the root zarr store.
            mode: ``"single-species"`` or ``"multi-species"``.
            species: Species name(s) to load.
            split_config: Train/val/test split configuration.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin GPU memory for faster transfers.
            drop_last: Drop the last incomplete batch.
            samples_per_specie: Samples per species per epoch (multi-species only).
            seed: Random seed for multi-species sampling.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["split_config"])
        self.hparams["split_config"] = (
            OmegaConf.to_container(split_config, resolve=True)
            if hasattr(split_config, "_metadata")
            else dict(split_config)
        )

        self.zarr_root = Path(zarr_root)
        self.mode = mode
        self.split_config = split_config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.samples_per_specie = samples_per_specie
        self.seed = seed
        self.pin_memory = pin_memory
        self.drop_last = drop_last

        # Normalize species to list
        if isinstance(species, str):
            self.species = [species]
        else:
            self.species = species

        self.train_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.val_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.test_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        """Create datasets for each split.

        Called on every GPU in distributed training.

        Args:
            stage: ``"train"``, ``"test"``, or ``None`` (both).
        """
        if stage == "train" or stage is None:
            if self.mode == "single-species":
                self.train_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="train",
                    species=self.species[0],
                    split_config=self.split_config,
                )
                self.val_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species=self.species[0],
                    split_config=self.split_config,
                )
            elif self.mode == "multi-species":
                self.train_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="train",
                    species_list=self.species,
                    split_config=self.split_config,
                    samples_per_specie=self.samples_per_specie,
                    seed=self.seed,
                )
                self.val_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species_list=self.species,
                    split_config=self.split_config,
                    samples_per_specie=None,
                    seed=self.seed,
                )
            else:
                msg = f"Unknown mode: {self.mode}"
                logger.error(msg)
                raise ValueError(msg)

        if stage == "test" or stage is None:
            if self.mode == "single-species":
                self.test_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="test",
                    species=self.species[0],
                    split_config=self.split_config,
                )
            elif self.mode == "multi-species":
                self.test_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="test",
                    species_list=self.species,
                    split_config=self.split_config,
                    samples_per_specie=None,
                    seed=self.seed,
                )
            else:
                msg = f"Unknown mode: {self.mode}"
                logger.error(msg)
                raise ValueError(msg)

    def train_dataloader(self) -> DataLoader:
        """Create train dataloader.

        Returns:
            Configured ``DataLoader`` for the training split.
        """
        if self.mode == "single-species":
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
                persistent_workers=(self.num_workers > 0),
            )
        elif self.mode == "multi-species":
            # Use custom sampler to handle epoch tracking
            sampler = MultiSpecieEpochSampler(self.train_dataset, shuffle=True)  # type: ignore[arg-type]

            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
                persistent_workers=(self.num_workers > 0),
                collate_fn=collate_multispecies_random,
            )
        else:
            msg = f"Unknown mode: {self.mode}"
            logger.error(msg)
            raise ValueError(msg)

    def val_dataloader(self) -> DataLoader:
        """Create validation dataloader.

        Returns:
            Configured ``DataLoader`` for the validation split.
        """
        if self.mode == "single-species":
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=(self.num_workers > 0),
            )
        elif self.mode == "multi-species":
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=(self.num_workers > 0),
                collate_fn=collate_multispecies_random,
            )
        else:
            msg = f"Unknown mode: {self.mode}"
            logger.error(msg)
            raise ValueError(msg)

    def test_dataloader(self) -> DataLoader | None:
        """Create test dataloader.

        Returns:
            Configured ``DataLoader`` for the test split, or ``None`` if no test dataset.
        """
        if self.test_dataset is None:
            return None

        if self.mode == "single-species":
            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=(self.num_workers > 0),
            )
        elif self.mode == "multi-species":
            assert isinstance(self.test_dataset, MultiSpecieRandomDataset)
            sampler = MultiSpecieEpochSampler(self.test_dataset, shuffle=False)

            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=(self.num_workers > 0),
                collate_fn=collate_multispecies_random,
            )
        else:
            msg = f"Unknown mode: {self.mode}"
            logger.error(msg)
            raise ValueError(msg)


class DecimaDataModule(L.LightningDataModule):
    """DataModule for gene-centric Decima training.

    Each sample is one (gene, window) pair: an integer-encoded sequence, a
    binary gene-body mask, and a target vector of log(CPM+1) pseudobulk
    expression values.  Wraps :class:`DecimaDataset`.

    Args:
        zarr_root: Path to zarr store built by ``scripts/build_decima_zarr.py``.
        split_config: Train/val/test split config (``method: chromosome``
            with ``train_chroms``, ``val_chroms``, ``test_chroms`` lists).
        batch_size: Genes per batch (Decima paper used 4 with 5× gradient accumulation).
        num_workers: DataLoader worker processes.
        pin_memory: Pin GPU memory for faster transfers.
        drop_last: Drop the last incomplete training batch.
        augment_shift: Max random window shift (bp) applied during training.
            Requires sequences stored with extra context on both sides.
    """

    def __init__(
        self,
        zarr_root: str | Path,
        split_config: dict,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
        augment_shift: int = 0,
        species: str = "Homo_sapiens",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["split_config"])
        self.hparams["split_config"] = (
            OmegaConf.to_container(split_config, resolve=True)
            if hasattr(split_config, "_metadata")
            else dict(split_config)
        )

        self.zarr_root = Path(zarr_root)
        self.split_config = split_config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.augment_shift = augment_shift
        self.species = species

        self.train_dataset: DecimaDataset | None = None
        self.val_dataset: DecimaDataset | None = None
        self.test_dataset: DecimaDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        """Instantiate datasets.  Called on every GPU in DDP.

        Args:
            stage: ``"train"``, ``"test"``, or ``None`` (both).
        """
        if stage in ("train", None):
            self.train_dataset = DecimaDataset(
                zarr_root=self.zarr_root,
                split="train",
                split_config=self.split_config,
                augment_shift=self.augment_shift,
            )
            self.val_dataset = DecimaDataset(
                zarr_root=self.zarr_root,
                split="val",
                split_config=self.split_config,
                augment_shift=self.augment_shift,  # slices centre window; no random shift applied
            )

        if stage in ("test", None):
            self.test_dataset = DecimaDataset(
                zarr_root=self.zarr_root,
                split="test",
                split_config=self.split_config,
                augment_shift=self.augment_shift,  # slices centre window; no random shift applied
            )

    @property
    def celltype_names(self) -> list[str]:
        """Pseudobulk names from the train dataset.  Available after :meth:`setup`."""
        if self.train_dataset is None:
            msg = "celltype_names is not available before setup() is called"
            logger.error(msg)
            raise RuntimeError(msg)
        return self.train_dataset.celltype_names

    def train_dataloader(self) -> DataLoader:
        """Shuffled training DataLoader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            persistent_workers=(self.num_workers > 0),
        )

    def val_dataloader(self) -> DataLoader:
        """Deterministic validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=(self.num_workers > 0),
        )

    def test_dataloader(self) -> DataLoader | None:
        """Deterministic test DataLoader.  Returns ``None`` if not set up."""
        if self.test_dataset is None:
            return None
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=(self.num_workers > 0),
        )
