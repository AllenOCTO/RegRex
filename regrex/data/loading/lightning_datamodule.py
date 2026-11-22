"""
LightningDataModule for single-species and multi-species sequence-to-function training.
"""

import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import lightning as L
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from regrex.data.loading.augmentations import Augmentation
from regrex.data.loading.zarr_dataset import (
    MultiSpecieEpochSampler,
    MultiSpecieRandomDataset,
    SingleSpecieDataset,
    SingleSpecieStepSampler,
    collate_multispecies_random,
)
from regrex.data.storage.data_view import selected_positions, selection_for_species
from regrex.data.storage.dataset import open_dataset, resolve_store_path
from regrex.data.storage.validation import prepare_validation, reuse_certificate, validation_errors, validation_group
from regrex.data.storage.validation_session import ValidationReport, ValidationSession
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

SplitName = Literal["train", "val", "test"]
SpeciesBatching = Literal["paired", "single"]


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
        verify_annotations: bool = True,
        validation_certificate: str | None = None,
        validation_timeout: float = 300,
        selection: Mapping[str, object] | None = None,
        *,
        species_batching: SpeciesBatching = "paired",
    ) -> None:
        """Initialize the data module.

        Args:
            zarr_root: Dataset directory or the ``*.zarr`` store inside it.
            mode: ``"single-species"`` or ``"multi-species"``.
            species: Species name(s) to load.
            split_config: Train/val/test split configuration.
            target_array: Source or published derived target array to load.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin GPU memory for faster transfers.
            drop_last: Drop the last incomplete batch.
            samples_per_specie: Samples per species per epoch (multi-species, train only).
            seed: Random seed for multi-species sampling.
            augmentations: Ordered list of augmentations applied to the train dataset
                only; val/test are never augmented. Each entry is a bare name (e.g.
                ``"reverse_complement"``) or a single-key mapping of name to its params
                (e.g. ``{"stochastic_shift": {"max_shift": 4, "p_no_shift": 0.25}}``).
                See `regrex.data.loading.augmentations` for the registry and
                `SingleSpecieDataset` for how the list is applied.
            verify_annotations: Verify sequence and tracks annotations once per species
                per setup operation, sharing verified annotations across splits. Also
                controls track integrity verification during model metadata discovery.
            validation_certificate: External local certificate path; otherwise discover a sibling certificate.
            validation_timeout: Distributed validation collective timeout in seconds.
            selection: Recorded Data selection; only its named species is subset in multi-species mode.
            species_batching: How multi-species training batches are formed. ``"paired"``
                (default) bundles every species in each step and draws ``samples_per_specie``
                rows of each per epoch. ``"single"`` gives each optimizer step one species and
                uses every training row of every species at most once per epoch, leaving out
                short tails, in a seeded order shared by all ranks (see
                `SingleSpecieStepSampler`). ``"single"`` requires
                ``mode="multi-species"`` and ``samples_per_specie=None``. Validation and test
                loaders are the same in both modes.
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

        # Kept as configured: the dataset constructors resolve it in setup(), so data may appear
        # after construction (e.g. in prepare_data) and remote URLs are passed through untouched.
        self.zarr_root = zarr_root
        self.mode = mode
        self.split_config = split_config
        self.target_array = target_array
        self.selection = selection
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.samples_per_specie = samples_per_specie
        self.seed = seed
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.augmentations = augmentations
        self.verify_annotations = verify_annotations
        self.validation_certificate = validation_certificate
        self.validation_timeout = validation_timeout
        self._run_validation: dict[str, Any] | None = None
        self._validation_run_active = False
        self._validation_run_managed = False
        self._training_config: DictConfig | None = None

        if species_batching not in ("paired", "single"):
            msg = f"species_batching must be 'paired' or 'single'; got {species_batching!r}."
            logger.error(msg)
            raise ValueError(msg)
        if species_batching == "single" and mode != "multi-species":
            msg = (
                f"species_batching='single' selects one species per step in multi-species training; "
                f"mode is {mode!r}. Set mode='multi-species' or leave species_batching='paired'."
            )
            logger.error(msg)
            raise ValueError(msg)
        if species_batching == "single" and samples_per_specie is not None:
            msg = (
                f"species_batching='single' uses every training row of every species each epoch, so "
                f"samples_per_specie={samples_per_specie} has no meaning. Set samples_per_specie=null, "
                "or use species_batching='paired' to subsample."
            )
            logger.error(msg)
            raise ValueError(msg)
        self.species_batching = species_batching

        # Normalize species to list
        if isinstance(species, str):
            self.species = [species]
        else:
            self.species = species

        self.train_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.val_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.test_dataset: SingleSpecieDataset | MultiSpecieRandomDataset | None = None
        self.validation_report: ValidationReport | None = None

    def _make_dataset(
        self, split: SplitName, validation: ValidationSession
    ) -> SingleSpecieDataset | MultiSpecieRandomDataset:
        """Construct the dataset for one split, sharing kwargs across single/multi-species modes.

        Augmentations apply only to the ``"train"`` split; val/test are never augmented.

        Raises:
            ValueError: ``self.mode`` is neither ``"single-species"`` nor ``"multi-species"``.
        """
        is_train = split == "train"
        common: dict[str, Any] = {
            "zarr_root": self.zarr_root,
            "split": split,
            "split_config": self.split_config,
            "target_array": self.target_array,
            "selection": self.selection,
            "verify_annotations": self.verify_annotations,
            "_validation": validation,
            "augmentations": self.augmentations if is_train else None,
        }
        if self.mode == "single-species":
            return SingleSpecieDataset(species=self.species[0], **common)
        if self.mode == "multi-species":
            return MultiSpecieRandomDataset(species_list=self.species, **common)
        msg = f"Unknown mode: {self.mode}"
        logger.error(msg)
        raise ValueError(msg)

    def begin_validation_run(self) -> None:
        """Start an explicit run spanning fits; pair with ``end_validation_run()``."""
        self._run_validation = None
        self._validation_run_active = True
        self._validation_run_managed = True

    def set_training_requirements(self, cfg: DictConfig) -> None:
        """Bind task requirements for rank-local checking at every training setup."""
        self._training_config = deepcopy(cfg)

    def end_validation_run(self) -> None:
        """Discard receipts when an explicitly managed training invocation ends."""
        self._run_validation = None
        self._validation_run_active = False
        self._validation_run_managed = False

    def model_metadata(self) -> tuple[list[str] | dict[str, list[str]], int]:
        """Discover model geometry and track labels before distributed workers launch, without DNA scans."""
        dataset = open_dataset(self.zarr_root)
        infos = {info.name: info for info in dataset.species}
        selections = selection_for_species(self.selection, self.species, label="Training loader")
        lengths = {infos[name].input_length for name in self.species}
        if len(lengths) != 1:
            message = "Training species must have the same input length."
            logger.error(message)
            raise ValueError(message)
        validation = ValidationSession(dataset.store_path, self.species)
        try:
            if self.verify_annotations:
                reuse_certificate(validation, certificate_path=self.validation_certificate)
            names = {
                name: validation.resolve(name, "tracks", verify=self.verify_annotations).read()["track_id"].tolist()
                for name in self.species
            }
            for name, selection in selections.items():
                positions = selected_positions(
                    dataset.store_path,
                    name,
                    selection,
                    n_tracks=len(names[name]),
                    n_sequences=infos[name].n_samples,
                    label=f"[{name}] loader",
                    require_nonempty=True,
                )
                if "tracks" in positions:
                    names[name] = [names[name][i] for i in positions["tracks"]]
            validation.finish()
        finally:
            validation.close()
        return (names[self.species[0]] if self.mode == "single-species" else names), next(iter(lengths))

    def setup(self, stage: str | None = None) -> None:
        """Create datasets for each split.

        Called on every GPU after distributed initialization. Ranks share integrity
        evidence only with a matching filesystem fingerprint; otherwise each verifies
        its own store. All ranks check run-specific requirements. Concurrent writes
        are unsupported.

        Args:
            stage: ``"fit"``/``"train"``, ``"test"``, or ``None`` (both).
        """
        if stage == "fit":
            stage = "train"
            if not self._validation_run_managed:
                self._run_validation = None
                self._validation_run_active = True
        if stage not in ("train", "test", None):
            return
        self.validation_report = None
        # Clear affected datasets first. Publish replacements only after the entire setup
        # succeeds, so a failing validation cannot leave a partially usable training pair.
        if stage in ("train", None):
            self.train_dataset = self.val_dataset = None
        if stage in ("test", None):
            self.test_dataset = None
        validation = None
        try:
            with validation_group(self.validation_timeout) as group:
                with validation_errors(group):
                    validation = ValidationSession(resolve_store_path(self.zarr_root), self.species)
                assert validation is not None
                receipt = None
                if self.verify_annotations:
                    receipt = prepare_validation(
                        validation,
                        certificate_path=self.validation_certificate,
                        receipt=self._run_validation if self._validation_run_active else None,
                        group=group,
                    )
                train = val = test = None
                with validation_errors(group):
                    if stage in ("train", None):
                        train = self._make_dataset("train", validation)
                        val = self._make_dataset("val", validation)
                        if len(val) == 0:
                            logger.info("Validation split is empty; skipping validation.")
                            val = None
                    if stage in ("test", None):
                        test = self._make_dataset("test", validation)
                        if len(test) == 0:
                            logger.info("Test split is empty; skipping test.")
                            test = None
                    if train is not None and self._training_config is not None:
                        from regrex.training.data_requirements import validate_data_requirements

                        validate_data_requirements(self._training_config, self, training=train)
                    validation.finish()
            if self._validation_run_active:
                self._run_validation = receipt
        except Exception:
            self.end_validation_run()
            if validation is not None:
                validation._completed = False
            raise
        finally:
            if validation is not None:
                validation.close()
                self.validation_report = validation.report
        if stage in ("train", None):
            self.train_dataset, self.val_dataset = train, val
        if stage in ("test", None):
            self.test_dataset = test

    def teardown(self, stage: str) -> None:
        """Keep fit's receipt for its held-out test or an explicitly managed next stage."""
        if stage != "fit":
            self.end_validation_run()

    @property
    def input_length(self) -> int:
        """Model input length in bp of the training split (available after :meth:`setup`).

        Raises:
            RuntimeError: If called before ``setup(stage="train")``.
            ValueError: If multi-species training datasets disagree on the length.
        """
        if self.train_dataset is None:
            msg = "ZarrDataModule.input_length is available after setup(stage='train')."
            logger.error(msg)
            raise RuntimeError(msg)
        if isinstance(self.train_dataset, MultiSpecieRandomDataset):
            lengths = {species: dataset.input_length for species, dataset in self.train_dataset.datasets.items()}
            if len(set(lengths.values())) != 1:
                msg = f"Training species have different input lengths {lengths}; one model needs one input length."
                logger.error(msg)
                raise ValueError(msg)
            return next(iter(lengths.values()))
        return self.train_dataset.input_length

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
        elif self.mode == "multi-species" and self.species_batching == "single":
            return self._single_species_step_dataloader()
        elif self.mode == "multi-species":
            assert isinstance(self.train_dataset, MultiSpecieRandomDataset)
            sampler = MultiSpecieEpochSampler(
                self.train_dataset.dataset_sizes, seed=self.seed, samples_per_specie=self.samples_per_specie
            )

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

    def _single_species_step_dataloader(self) -> DataLoader:
        """Build the train loader whose every batch, on every rank, holds one species.

        The sampler owns the distributed split, using the attached trainer's world size and rank
        (or the initialised process group outside a trainer).

        Raises:
            ValueError: The trainer accumulates gradients over several batches, or wraps the model
                in DDP without ``find_unused_parameters`` or with ``static_graph`` (other species'
                heads get no gradient, and which ones changes per step).
        """
        assert isinstance(self.train_dataset, MultiSpecieRandomDataset)
        trainer = self.trainer
        if trainer is not None:
            if trainer.accumulate_grad_batches != 1:
                msg = (
                    "species_batching='single' takes one optimizer step per single-species batch; "
                    f"trainer.accumulate_grad_batches={trainer.accumulate_grad_batches} would mix species "
                    "in one step. Set accumulate_grad_batches=1, or raise batch_size instead."
                )
                logger.error(msg)
                raise ValueError(msg)
            wrapped = getattr(trainer.strategy, "model", None)
            if isinstance(wrapped, DistributedDataParallel) and (
                not wrapped.find_unused_parameters or wrapped.static_graph
            ):
                msg = (
                    "species_batching='single' leaves the other species' heads without gradients in each "
                    "step, and which heads are unused changes from step to step. DDP needs "
                    "find_unused_parameters=True and static_graph=False for that (found "
                    f"find_unused_parameters={wrapped.find_unused_parameters}, static_graph={wrapped.static_graph}). "
                    "Use trainer=ddp (DDPStrategy with find_unused_parameters: true) instead of strategy 'auto'/'ddp'."
                )
                logger.error(msg)
                raise ValueError(msg)
        sampler = SingleSpecieStepSampler(
            self.train_dataset.dataset_sizes,
            batch_size=self.batch_size,
            seed=self.seed,
            num_replicas=trainer.world_size if trainer is not None else None,
            rank=trainer.global_rank if trainer is not None else None,
            drop_last=self.drop_last,
        )
        return DataLoader(
            self.train_dataset,
            batch_size=None,  # each sampler item is already one rank's batch
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=(self.num_workers > 0),
            collate_fn=collate_multispecies_random,
        )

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
            return DataLoader(
                self.test_dataset,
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


class EnformerDataModule(ZarrDataModule):
    """Deprecated alias for :class:`ZarrDataModule`."""

    def __init__(self, *args, **kwargs) -> None:
        warnings.warn(
            "EnformerDataModule is deprecated and will be removed in a future release. Use ZarrDataModule instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
