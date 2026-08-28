"""
LightningDataModule for single-species and multi-species sequence-to-function training.
"""

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import lightning as L
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from regrex.data.augmentations import Augmentation
from regrex.data.dataset import resolve_store_path
from regrex.data.zarr_dataset import (
    MultiSpecieEpochSampler,
    MultiSpecieRandomDataset,
    SingleSpecieDataset,
    collate_multispecies_random,
)
from regrex.utils.logger import setup_logger
from regrex.utils.remote_paths import is_remote

logger = setup_logger(__name__)


class ZarrDataModule(L.LightningDataModule):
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
        augmentations: Sequence[str | Mapping | Augmentation] | None = None,
        target_array: str = "target",
        verify_tables: bool = True,
    ):
        """Initialize the data module.

        Args:
            zarr_root: Dataset directory (``dataset_dir/{one *.zarr, tables/}``) or the
                ``*.zarr`` store inside it.
            mode: ``"single-species"`` or ``"multi-species"``.
            species: Species name(s) to load.
            split_config: Train/val/test split configuration.
            target_array: Source or published derived target array to load.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin GPU memory for faster transfers.
            drop_last: Drop the last incomplete batch.
            samples_per_specie: Samples per species per epoch (multi-species only).
            seed: Random seed for multi-species sampling.
            augmentations: Ordered list of augmentations applied to the train dataset
                only; val/test are never augmented. Each entry is a bare name (e.g.
                ``"reverse_complement"``) or a single-key mapping of name to its params
                (e.g. ``{"stochastic_shift": {"max_shift": 4, "p_no_shift": 0.25}}``).
                See `regrex.data.augmentations` for the registry and
                `SingleSpecieDataset` for how the list is applied.
            verify_tables: Verify sidecar tables registered in the dataset's table
                inventory once per dataset construction.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["split_config"])
        self.hparams["split_config"] = (
            OmegaConf.to_container(split_config, resolve=True)
            if hasattr(split_config, "_metadata")
            else dict(split_config)
        )
        # Hydra passes list/dict args (e.g. species, augmentations) as OmegaConf objects.
        # torch>=2.6 loads checkpoints with weights_only=True, which refuses to unpickle
        # omegaconf globals -- leaving them here breaks checkpoint resume. Store plain types.
        for _key, _val in list(self.hparams.items()):
            if OmegaConf.is_config(_val):
                self.hparams[_key] = OmegaConf.to_container(_val, resolve=True)

        self.zarr_root = self._resolve_root(zarr_root)
        self.mode = mode
        self.split_config = split_config
        self.target_array = target_array
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.samples_per_specie = samples_per_specie
        self.seed = seed
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.augmentations = augmentations
        self.verify_tables = verify_tables

        # Normalize species to list
        if isinstance(species, str):
            self.species = [species]
        else:
            self.species = species

        self.train_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.val_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.test_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None

    @staticmethod
    def _resolve_root(zarr_root: str | Path) -> str | Path:
        """Resolve a dataset directory to its Zarr store, tolerating data that is not there yet.

        A LightningDataModule may legitimately be constructed before the dataset exists
        (``prepare_data`` downloads it), so a missing store defers resolution to
        :meth:`setup` rather than failing construction. An ambiguous dataset directory is
        a configuration error and still raises immediately.
        """
        try:
            store_path = resolve_store_path(zarr_root)
        except FileNotFoundError:
            logger.warning(
                "No Zarr store found under %s yet; deferring store resolution to setup().",
                zarr_root,
            )
            return zarr_root if is_remote(zarr_root) else Path(zarr_root)
        return store_path if is_remote(store_path) else Path(store_path)

    def setup(self, stage: str | None = None) -> None:
        """Create datasets for each split.

        Called on every GPU in distributed training.

        Args:
            stage: ``"train"``, ``"test"``, or ``None`` (both).
        """
        self.zarr_root = self._resolve_root(self.zarr_root)
        if stage == "train" or stage is None:
            if self.mode == "single-species":
                self.train_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="train",
                    species=self.species[0],
                    split_config=self.split_config,
                    target_array=self.target_array,
                    augmentations=self.augmentations,
                    verify_tables=self.verify_tables,
                )
                self.val_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species=self.species[0],
                    split_config=self.split_config,
                    target_array=self.target_array,
                    verify_tables=self.verify_tables,
                )
            elif self.mode == "multi-species":
                self.train_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="train",
                    species_list=self.species,
                    split_config=self.split_config,
                    target_array=self.target_array,
                    samples_per_specie=self.samples_per_specie,
                    seed=self.seed,
                    augmentations=self.augmentations,
                    verify_tables=self.verify_tables,
                )
                self.val_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species_list=self.species,
                    split_config=self.split_config,
                    target_array=self.target_array,
                    samples_per_specie=None,
                    seed=self.seed,
                    verify_tables=self.verify_tables,
                )
            else:
                msg = f"Unknown mode: {self.mode}"
                logger.error(msg)
                raise ValueError(msg)

            if self.val_dataset is not None and len(self.val_dataset) == 0:
                logger.info("Validation split is empty; skipping validation.")
                self.val_dataset = None

        if stage == "test" or stage is None:
            if self.mode == "single-species":
                self.test_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="test",
                    species=self.species[0],
                    split_config=self.split_config,
                    target_array=self.target_array,
                    verify_tables=self.verify_tables,
                )
            elif self.mode == "multi-species":
                self.test_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="test",
                    species_list=self.species,
                    split_config=self.split_config,
                    target_array=self.target_array,
                    samples_per_specie=None,
                    seed=self.seed,
                    verify_tables=self.verify_tables,
                )
            else:
                msg = f"Unknown mode: {self.mode}"
                logger.error(msg)
                raise ValueError(msg)

            if self.test_dataset is not None and len(self.test_dataset) == 0:
                logger.info("Test split is empty; skipping test.")
                self.test_dataset = None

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

    def val_dataloader(self) -> DataLoader | None:
        """Create validation dataloader.

        Returns:
            Configured ``DataLoader`` for the validation split, or ``None`` if no val dataset.
        """
        if self.val_dataset is None:
            return None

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


class EnformerDataModule(ZarrDataModule):
    """Deprecated alias for :class:`ZarrDataModule`."""

    def __init__(self, *args, **kwargs) -> None:
        warnings.warn(
            "EnformerDataModule is deprecated and will be removed in a future release. Use ZarrDataModule instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
