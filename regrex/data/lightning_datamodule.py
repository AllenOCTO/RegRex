"""
LightningDataModule for single-species and multi-species sequence-to-function training.
"""

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, cast

import lightning as L
import zarr
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from regrex.data.augmentations import Augmentation
from regrex.data.target_processing import TargetPipeline
from regrex.data.target_storage import stored_target_output_space, validate_runtime_pipeline_space
from regrex.data.target_transforms import build_target_pipeline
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
        target_processing: Mapping[str, Mapping] | None = None,
    ):
        """Initialize the data module.

        Args:
            zarr_root: Path to the root zarr store.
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
            target_processing: Optional per-species target-processing spec. ``None``
                (the default) is a no-op: raw targets are used unchanged, byte for byte.
                When set, it maps a species name to
                ``{"output_space": <str>, "transforms": [<spec>, ...]}`` where each spec is
                consumed by :func:`regrex.data.target_transforms.build_target_transform`.
                :meth:`setup` builds one
                :class:`~regrex.data.target_processing.TargetPipeline` per species into
                :attr:`target_pipelines`; the batch processors apply it on-device.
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

        self.zarr_root = zarr_root if is_remote(zarr_root) else Path(zarr_root)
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
        # Store as a plain container: OmegaConf globals break weights_only checkpoint load.
        self.target_processing: Mapping[str, Mapping] | None = (
            cast("Mapping[str, Mapping]", OmegaConf.to_container(target_processing, resolve=True))
            if OmegaConf.is_config(target_processing)
            else target_processing
        )

        # Normalize species to list
        if isinstance(species, str):
            self.species = [species]
        else:
            self.species = species

        self.train_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.val_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.test_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        # Built once in setup() from target_processing; empty means the no-op path.
        self.target_pipelines: dict[str, TargetPipeline] = {}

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
                    target_array=self.target_array,
                    augmentations=self.augmentations,
                )
                self.val_dataset = SingleSpecieDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species=self.species[0],
                    split_config=self.split_config,
                    target_array=self.target_array,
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
                )
                self.val_dataset = MultiSpecieRandomDataset(
                    zarr_root=self.zarr_root,
                    split="val",
                    species_list=self.species,
                    split_config=self.split_config,
                    target_array=self.target_array,
                    samples_per_specie=None,
                    seed=self.seed,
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
                )
            else:
                msg = f"Unknown mode: {self.mode}"
                logger.error(msg)
                raise ValueError(msg)

            if self.test_dataset is not None and len(self.test_dataset) == 0:
                logger.info("Test split is empty; skipping test.")
                self.test_dataset = None

        # Pipelines are split-independent and read metadata off the datasets just built,
        # so they are resolved once here rather than per split.
        self._build_target_pipelines()

    def _read_celltype_names(self, dataset: SingleSpecieDataset) -> list[str]:
        """Return a dataset's target track names in ``C``-axis order.

        Read from the dataset that already resolved the *selected* target array, so a
        published derived array's own ``celltype_names`` are used rather than those of a
        hardcoded ``"target"`` array, and no second Zarr lookup is opened here.
        """
        return [str(name) for name in cast("Sequence[object]", dataset.celltype_names)]

    def _species_datasets(self) -> dict[str, SingleSpecieDataset]:
        """Map each species to one already-constructed per-species dataset.

        Any split serves: track metadata and the stored target space are split-independent.
        """
        resolved: dict[str, SingleSpecieDataset] = {}
        for dataset in (self.train_dataset, self.val_dataset, self.test_dataset):
            if dataset is None:
                continue
            if isinstance(dataset, MultiSpecieRandomDataset):
                for species, per_species in dataset.datasets.items():
                    resolved.setdefault(str(species), per_species)
            else:
                resolved.setdefault(dataset.species, dataset)
        return resolved

    def _build_target_pipelines(self) -> None:
        """Build one :class:`TargetPipeline` per configured species (idempotent).

        Runs on every rank at the end of :meth:`setup`, reusing the datasets it just built
        so the track order comes from the *selected* target array and the store is opened
        once. Each pipeline is validated against that track order, the configured output
        space, and the stored target space, so a misconfigured spec fails at setup rather
        than mid-training.

        TODO(#389): pipelines are built from config only. The data-fitted
        ``TargetFitter.fit()`` lifecycle (fit-once, persist, reuse) is out of scope here
        and blocked on #389; wire it in once that lands.
        """
        if self.target_processing is None or self.target_pipelines:
            return

        unknown = sorted(set(self.target_processing) - set(self.species))
        if unknown:
            msg = f"target_processing names species {unknown} not in configured species {self.species}"
            logger.error(msg)
            raise ValueError(msg)

        datasets = self._species_datasets()
        for species, spec in self.target_processing.items():
            if "transforms" not in spec or "output_space" not in spec:
                msg = f"target_processing[{species!r}] must define 'transforms' and 'output_space'"
                logger.error(msg)
                raise ValueError(msg)
            dataset = datasets.get(species)
            if dataset is None:
                msg = (
                    f"target_processing[{species!r}] is configured but no dataset was built for it; "
                    "every configured split is empty for this species"
                )
                logger.error(msg)
                raise ValueError(msg)
            track_names = self._read_celltype_names(dataset)
            pipeline = build_target_pipeline(spec["transforms"], track_names)
            if pipeline is None:
                logger.info("target_processing[%s] has no transforms; leaving raw targets.", species)
                continue
            pipeline.validate_target_space(track_names=track_names, output_space=str(spec["output_space"]))
            validate_runtime_pipeline_space(
                pipeline,
                # SingleSpecieDataset resolved this group when it opened the store; zarr's
                # __getitem__ return type is a union, so narrow it back to the group it is.
                stored_target_output_space(cast("zarr.Group", dataset.specie_group), dataset.target_array),
                context=f"species {species!r} target array {dataset.target_array!r}",
            )
            self.target_pipelines[species] = pipeline
            logger.info(
                "Built target pipeline for %s: %s -> %s (%d tracks, fingerprint %s)",
                species,
                pipeline.input_space,
                pipeline.output_space,
                len(track_names),
                pipeline.fingerprint[:12],
            )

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
