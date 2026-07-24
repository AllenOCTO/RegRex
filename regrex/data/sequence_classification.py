"""Sequence-to-label classification data.

Loads a table (CSV/TSV) of DNA sequences paired with a categorical label column and
serves integer-encoded sequences with one-hot targets for finetuning a GAP/scalar
classifier (e.g. DilatedCNN) with ``CrossEntropyLoss`` and the classification metrics.

Table reading, splitting, and dataloaders come from
:class:`~regrex.data.sequence_table.SequenceTableDataModule`; this module supplies the
categorical target hooks. Encoding is delegated to
:class:`~regrex.data.labeled_sequence_data.LabeledSequenceData`
(a :class:`~regrex.data.sequence_data.SequenceData` subclass), so it reuses the shared
crop/pad/validate path. Two conventions keep it compatible with the existing training
pipeline unchanged:

* Padding uses ``N`` (``pad_value=N_INDEX``, one-hot ``[0, 0, 0, 0]``) rather than
  ``-1``. Masked pooling has since landed: a GAP model excludes fill from its pool via
  ``content_mask`` (so short sequences are no longer diluted) and the loss-side bin
  mask keeps a single-bin sample on any content (so it is no longer dropped). The pad
  value therefore no longer affects masking; ``N`` padding is retained only pending the
  follow-up flip to the pad-token.
* Targets are shaped ``(1, C)`` (one bin, C classes) so ``process_single_batch``'s
  crop/mask path is a no-op and ``select_valid_bins`` yields ``(B, C)`` logits and
  one-hot targets — exactly what ``CrossEntropyLoss`` (class-probability targets)
  expects.

All three split modes from :class:`~regrex.data.sequence_table.SequenceTableDataModule`
are supported. The default (``split_mode="kfold"``) uses stratified K-fold: fold ``fold``
is held out for validation. ``split_mode="random"`` draws ``n_splits`` independent
stratified train/val splits and selects one via ``fold``. ``split_mode="column"`` assigns
rows by the values in ``split_column`` (e.g. a species-based split).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.labeled_sequence_data import LabeledSequenceData
from regrex.data.sequence_table import SequenceItemDataset, SequenceTableDataModule
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class SequenceClassificationDataset(SequenceItemDataset):
    """Per-item adapter over a ``LabeledSequenceData`` with one-hot ``(1, C)`` targets.

    Serves ``{"seq", "target", "content_mask"}``; see :class:`SequenceItemDataset` for the
    shared item contract. ``celltype_names`` here are the class names.
    """

    def __init__(self, data: LabeledSequenceData) -> None:
        super().__init__(data, data.one_hot_targets(), data.celltype_names)


class SequenceClassificationDataModule(SequenceTableDataModule):
    """Sequence-to-label classification from a CSV/TSV table, with flexible split modes.

    Default (``split_mode="kfold"``): fold ``fold`` (0-based) is held out for validation;
    remaining folds train. ``split_mode="random"`` draws ``n_splits`` independent stratified
    splits; ``split_mode="column"`` assigns rows by ``split_column`` values.
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        label_column: str,
        input_length: int,
        split_mode: str = "kfold",
        split_column: str | None = None,
        val_fraction: float = 0.2,
        n_splits: int = 5,
        fold: int = 0,
        class_names: list[str] | None = None,
        batch_size: int = 16,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = True,
        seed: int = 42,
        species: str = "Homo_sapiens",
        mode: str = "single-species",
    ) -> None:
        """Initialize the data module.

        Args:
            table_path: Path to a ``.csv`` or ``.tsv``/``.tab`` table.
            sequence_column: Column holding DNA strings.
            label_column: Column holding categorical labels.
            input_length: Model input length; sequences are center cropped/padded to it.
            split_mode: One of ``"kfold"`` (default), ``"random"``, or ``"column"``.
            split_column: Column with split labels (required when ``split_mode="column"``).
            val_fraction: Fraction held out for validation in ``"random"`` mode.
            n_splits: Number of folds / random draws.
            fold: Held-out validation fold index (``0 <= fold < n_splits``).
            class_names: Fixed class order (e.g. ordinal). If ``None``, sorted unique
                labels are used. Every observed label must appear here.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch — avoids a size-1
                batch breaking BatchNorm in train mode. Ignored for validation.
            seed: Seed for the stratified split shuffle.
            species: Species tag; inert for this single-species classifier but read
                by ``train.py`` (``cfg.data.species``) for interface parity.
            mode: Must be ``"single-species"``; classification uses the single-species
                training path. Accepted so ``cfg.mode = ${data.mode}`` resolves.
        """
        super().__init__(
            table_path=table_path,
            sequence_column=sequence_column,
            input_length=input_length,
            split_mode=split_mode,
            split_column=split_column,
            val_fraction=val_fraction,
            n_splits=n_splits,
            fold=fold,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            seed=seed,
            species=species,
            mode=mode,
        )
        self.save_hyperparameters()
        self.label_column = label_column
        self.class_names = list(class_names) if class_names is not None else None
        self._resolved_class_names: list[str] = []
        self._name_to_idx: dict[str, int] = {}
        self._labels: np.ndarray | None = None

    def _target_columns(self) -> list[str]:
        return [self.label_column]

    def _prepare(self, df: pd.DataFrame) -> None:
        """Resolve/validate classes and compute integer labels for stratification."""
        raw_labels = df[self.label_column].tolist()
        class_names = self.class_names if self.class_names is not None else sorted(set(raw_labels))
        unknown = sorted(set(raw_labels) - set(class_names))
        if unknown:
            msg = f"Labels not in class_names {class_names}: {unknown}"
            logger.error(msg)
            raise ValueError(msg)
        self._resolved_class_names = class_names
        self._name_to_idx = {name: i for i, name in enumerate(class_names)}
        self._labels = np.array([self._name_to_idx[label] for label in raw_labels])

        if self.split_mode == "kfold":
            min_count = np.bincount(self._labels, minlength=len(class_names)).min()
            if min_count < self.n_splits:
                msg = (
                    f"Smallest class has {min_count} samples < n_splits={self.n_splits}; "
                    "stratified K-fold needs at least n_splits samples per class."
                )
                logger.error(msg)
                raise ValueError(msg)

    def _stratify_labels(self) -> np.ndarray | None:
        return self._labels

    def _build_dataset(self, df: pd.DataFrame) -> SequenceClassificationDataset:
        labels = np.array([self._name_to_idx[label] for label in df[self.label_column].tolist()])
        data = LabeledSequenceData(
            sequences=df[self.sequence_column].tolist(),
            labels=labels,
            class_names=self._resolved_class_names,
            input_length=self.input_length,
            pad_value=N_INDEX,
        )
        return SequenceClassificationDataset(data)
