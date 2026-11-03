"""Base data module for file-backed sequence tables (CRE-style, usually small sets).

Shared foundation for the supervised sequence-to-target data modules that read a table
(CSV/TSV) of DNA sequences paired with target column(s):
:class:`~regrex.data.loading.sequence_classification.SequenceClassificationDataModule`
(categorical) and :class:`~regrex.data.loading.sequence_regression.SequenceRegressionDataModule`
(continuous). It owns the parts that do not depend on the target type — reading and
cleaning the table, splitting into train/val/test, and serving dataloaders — and delegates
the target-specific pieces to three hooks (:meth:`_target_columns`, :meth:`_prepare`,
:meth:`_build_dataset`). Sequence encoding / crop-pad / validation is handled by the
:class:`~regrex.data.inputs.sequence_data.SequenceData` subclass each hook builds.

Distinct from the zarr/BigWig genomic-track path
(:class:`~regrex.data.loading.lightning_datamodule.ZarrDataModule`): this is for smaller,
file-backed sets of individual sequences (e.g. designed CREs, MPRA libraries).

The split strategy is a :class:`~regrex.data.preparation.splitters.Splitter` instance passed at
construction.  See :mod:`regrex.data.preparation.splitters` for built-in strategies and how to add
a new one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sized
from pathlib import Path
from typing import Self, cast

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from regrex.data.inputs.sequence_data import SequenceData
from regrex.data.preparation.splitters import Splitter
from regrex.data.preparation.table_export import TablePreparation, export_table
from regrex.data.preparation.table_preparation import (
    AnnotationColumn,
    PreparedTable,
    TablePreparationMode,
    TableSpecification,
    TargetRecipe,
    prepare_table,
)
from regrex.data.preparation.table_source import read_table
from regrex.data.storage.sequence_integrity import DuplicateSequencePolicy
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class SequenceItemDataset(Dataset):
    """Per-item adapter over prepared arrays serving ``{"seq", "target", "content_mask"}``.

    ``__getitem__`` returns ``{"seq": LongTensor (input_length,), "target": FloatTensor (1, C),
    "content_mask": BoolTensor (input_length,)}``. ``content_mask`` is ``True`` at real
    biological positions and ``False`` at padding (polarity per
    :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`); it is carried through the
    batch for mask-aware pooling. ``celltype_names`` is the name ``train.py`` reads to size
    the finetuning head.

    The tensors are the dataset's values; nothing is encoded, cropped, padded or converted here.
    :func:`from_sequence_data` adapts an in-memory :class:`~regrex.data.inputs.sequence_data.SequenceData`
    container, and the table datamodules pass the rows of a
    :class:`~regrex.data.preparation.table_preparation.PreparedTable`.
    """

    def __init__(
        self, seqs: torch.Tensor, targets: torch.Tensor, content_masks: torch.Tensor, celltype_names: list[str]
    ) -> None:
        if (
            seqs.ndim != 2
            or content_masks.shape != seqs.shape
            or targets.ndim != 3
            or targets.shape[0] != seqs.shape[0]
        ):
            msg = (
                f"SequenceItemDataset needs seqs (N, L), content_masks (N, L) and targets (N, 1, C); got "
                f"{tuple(seqs.shape)}, {tuple(content_masks.shape)} and {tuple(targets.shape)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        self._seqs = seqs
        self._targets = targets
        self._content_masks = content_masks
        self._celltype_names = list(celltype_names)

    @classmethod
    def from_sequence_data(cls, data: SequenceData, targets: torch.Tensor, celltype_names: list[str]) -> Self:
        """Adapt a sequence container: its integer encoding, its content mask and a precomputed ``(N, 1, C)`` target."""
        return cls(data.integer_encoded, targets, data.content_mask, celltype_names)

    @property
    def celltype_names(self) -> list[str]:
        return self._celltype_names

    def __len__(self) -> int:
        return int(self._seqs.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "seq": self._seqs[idx],
            "target": self._targets[idx],
            "content_mask": self._content_masks[idx],
        }


class SequenceTableDataModule(L.LightningDataModule):
    """Read a CSV/TSV of sequences + target(s), prepare it, split it and serve dataloaders.

    Subclasses name the target recipe; everything else (the ``configured`` preparation,
    per-split datasets over the prepared arrays, dataloaders and :meth:`to_store`) is shared.
    The split strategy is an injected :class:`~regrex.data.preparation.splitters.Splitter` — the datamodule
    has no split-specific parameters of its own.
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        input_length: int,
        splitter: Splitter,
        *,
        batch_size: int = 16,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = True,
        seed: int = 42,
        species: str = "Homo_sapiens",
        mode: str = "single-species",
    ) -> None:
        """Initialize the shared table-backed data module.

        Args:
            table_path: Path to a ``.csv`` or ``.tsv``/``.tab`` table.
            sequence_column: Column holding DNA strings.
            input_length: Model input length; sequences are center cropped/padded to it.
            splitter: Strategy that produces train/val/test row indices.  See
                :mod:`regrex.data.preparation.splitters` for built-in options.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Random seed forwarded to the splitter for reproducibility.
            species: Species group name used by :meth:`to_store`; also read by ``train.py``.
            mode: Must be ``"single-species"`` (accepted so ``cfg.mode = ${data.mode}``
                resolves).
        """
        super().__init__()
        if input_length <= 0:
            msg = f"input_length must be positive, got {input_length}"
            logger.error(msg)
            raise ValueError(msg)
        if batch_size <= 0:
            msg = f"batch_size must be positive, got {batch_size}"
            logger.error(msg)
            raise ValueError(msg)
        if num_workers < 0:
            msg = f"num_workers must be non-negative, got {num_workers}"
            logger.error(msg)
            raise ValueError(msg)
        if mode != "single-species":
            msg = f"{type(self).__name__} supports mode='single-species' only, got {mode!r}"
            logger.error(msg)
            raise ValueError(msg)

        self.table_path = Path(table_path)
        self.sequence_column = sequence_column
        self.input_length = input_length
        self.splitter = splitter
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.seed = seed
        self.species = species
        self.mode = mode

        self.train_dataset: Dataset | None = None
        self.val_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------
    def _target_recipe(self) -> TargetRecipe:
        """The target recipe (continuous columns or a categorical column) this datamodule serves."""
        raise NotImplementedError

    def _install(self, prepared: PreparedTable) -> None:
        """Record derived state from the prepared table before datasets are built (optional)."""

    # ------------------------------------------------------------------
    # Shared implementation
    # ------------------------------------------------------------------
    def _specification(self) -> TableSpecification:
        """The table specification built from this datamodule's configuration.

        ``setup()`` and :meth:`to_store` prepare the table from it, so the datasets served and the
        store written describe the same sequence column, input length, targets, splitter and seed.
        """
        return TableSpecification(
            sequence_column=self.sequence_column,
            sequence_length=self.input_length,
            target=self._target_recipe(),
            splitter=self.splitter,
            seed=self.seed,
        )

    def _prepare(self) -> PreparedTable:
        """Read the table and prepare it under the ``configured`` policy.

        Reading is shared with stored preparation (:func:`~regrex.data.preparation.table_source.read_table`):
        every cell is text, and NUL bytes or repeated header names fail instead of silently
        truncating or renaming fields. The ``configured`` policy
        (:data:`~regrex.data.preparation.table_preparation.PREPARATION_MODES`) is this datamodule's explicit
        normalization, crop/pad and split handling; the prepared arrays are what the datasets serve.
        """
        return prepare_table(read_table(self.table_path), self._specification(), preparation="configured")

    def setup(self, stage: str | None = None) -> None:
        """Load the table, prepare and split it, and build the train/val/(test) datasets.

        Each dataset holds the prepared rows of its split (tensor subsets materialized by indexing, in
        the splitter's order); no
        sequence is encoded, cropped or padded again and no target is converted again.
        """
        prepared = self._prepare()
        self._install(prepared)
        seqs = torch.from_numpy(prepared.seq.astype(np.int64))
        masks = torch.from_numpy(prepared.content_masks())
        targets = torch.from_numpy(prepared.target)
        names = list(prepared.track_ids)

        def subset(idx: np.ndarray | None) -> Dataset | None:
            if idx is None or len(idx) == 0:
                return None
            rows = torch.as_tensor(np.asarray(idx, dtype=np.int64))
            return SequenceItemDataset(seqs[rows], targets[rows], masks[rows], names)

        split = prepared.split_indices
        self.train_dataset = subset(split.train)
        self.val_dataset = subset(split.val)
        self.test_dataset = subset(split.test)

        if self.train_dataset is None:
            msg = (
                f"Training split is empty after {self.splitter.describe()}; nothing to train on. "
                "Check the split assignment (e.g. a missing 'train' label) or the table contents."
            )
            logger.error(msg)
            raise ValueError(msg)

        if self.val_dataset is None:
            logger.info("Validation split is empty; skipping validation.")
        logger.info(
            "%s: %d train / %d val / %d test",
            self.splitter.describe(),
            len(cast(Sized, self.train_dataset)) if self.train_dataset else 0,
            len(cast(Sized, self.val_dataset)) if self.val_dataset else 0,
            len(cast(Sized, self.test_dataset)) if self.test_dataset else 0,
        )

    def to_store(
        self,
        output_path: str | Path,
        *,
        preparation: TablePreparationMode = "strict",
        duplicate_sequence_policy: DuplicateSequencePolicy,
        id_column: str | None = None,
        annotations: Mapping[str, AnnotationColumn] | None = None,
        split_name: str = "split",
        description: str | None = None,
    ) -> TablePreparation:
        """Write this datamodule's table to a new dataset store that ``regrex.Data(path)`` opens.

        The sequence column, input length, targets, species, splitter and seed come from this
        datamodule; only the destination and the export settings below are given here. The table
        is read from ``table_path`` now and prepared once, whether or not ``setup()`` has run, and
        nothing on the datamodule changes: no datasets, no cached table, no splitter state. A
        table changed between calls therefore gives a different store; the same table gives the
        rows ``setup()`` would serve (:func:`~regrex.data.preparation.table_preparation.prepare_table` is the
        one preparation behind both). Batching, shuffling, ``drop_last`` and training augmentation
        play no part: the store holds rows in source order.

        ``preparation="strict"`` stores the table exactly and fails on anything this datamodule
        would clean, drop, crop or pad; ``preparation="configured"`` stores what ``setup()`` would
        serve (the same cleaning, crop/pad geometry, class order and split membership), with the
        fill marked in the stored geometry so ``content_mask`` is ``True`` only at biological
        positions. See :func:`~regrex.data.preparation.table_export.prepare_table_store` for the policies,
        the store layout and the recorded provenance.

        Args:
            output_path: New local store path; must not exist.
            preparation: ``"strict"`` or ``"configured"``.
            duplicate_sequence_policy: ``"reject"``, ``"allow"`` or ``"auto"`` for the final stored
                sequences (cropping included).
            id_column: Unique non-blank IDs; ``None`` generates IDs naming the source row.
            annotations: Further source columns to store, by name.
            split_name: Stored split variable when the splitter generates assignments.
            description: One line describing the sequences annotation.

        Returns:
            The written store's summary; open ``report.store_path`` with ``regrex.Data`` and
            choose ``report.split_column``.

        Raises:
            FileExistsError: ``output_path`` exists.
            ValueError: The table is invalid under ``preparation``; see ``prepare_table_store``.
        """
        specification = dataclasses.replace(
            self._specification(),
            split_name=split_name,
            id_column=id_column,
            annotations={} if annotations is None else dict(annotations),
        )
        return export_table(
            self.table_path,
            output_path,
            species=self.species,
            specification=specification,
            preparation=preparation,
            duplicate_sequence_policy=duplicate_sequence_policy,
            description=description,
            produced_by=f"{type(self).__module__}.{type(self).__qualname__}.to_store",
        )

    def _loader(self, dataset: Dataset | None, *, shuffle: bool, drop_last: bool) -> DataLoader | None:
        if dataset is None:
            return None
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=drop_last,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        loader = self._loader(self.train_dataset, shuffle=True, drop_last=self.drop_last)
        if loader is None:
            msg = "train_dataset is None — did you call setup()?"
            logger.error(msg)
            raise RuntimeError(msg)
        return loader

    def val_dataloader(self) -> DataLoader | None:
        return self._loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader | None:
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)
