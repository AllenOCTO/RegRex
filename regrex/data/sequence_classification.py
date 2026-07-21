"""Sequence-to-label classification data.

Loads a table (CSV/TSV) of DNA sequences paired with a categorical label column and
serves integer-encoded sequences with one-hot targets for finetuning a GAP/scalar
classifier (e.g. DilatedCNN) with ``CrossEntropyLoss`` and the classification metrics.

Encoding is delegated to :class:`~regrex.data.labeled_sequence_data.LabeledSequenceData`
(a :class:`~regrex.data.sequence_data.SequenceData` subclass), so the datamodule reuses
the shared crop/pad/validate path. Two conventions keep it compatible with the existing
training pipeline unchanged:

* Padding uses ``N`` (``pad_value=N_INDEX``, one-hot ``[0, 0, 0, 0]``) rather than
  ``-1``. A GAP model has a single output bin spanning the whole input, and
  :func:`regrex.training.batch_utils.create_bin_mask_from_sequence` drops any bin that
  is majority ``-1`` padding — so ``-1`` padding would silently discard every short
  sequence. ``N`` padding keeps every sample valid (at the cost of diluting the GAP for
  short sequences — an interim behaviour until masked pooling lands).
* Targets are shaped ``(1, C)`` (one bin, C classes) so ``process_single_batch``'s
  crop/mask path is a no-op and ``select_valid_bins`` yields ``(B, C)`` logits and
  one-hot targets — exactly what ``CrossEntropyLoss`` (class-probability targets)
  expects.

Splitting is stratified K-fold: fold ``fold`` is held out for validation and the
remaining folds form the training set. Run all folds (varying ``fold``) to obtain
out-of-fold predictions for a robust estimate on small datasets.
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from regrex.data.labeled_sequence_data import LabeledSequenceData
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class SequenceClassificationDataset(Dataset):
    """Thin adapter serving per-item ``{"seq", "target", "content_mask"}`` from a ``LabeledSequenceData``.

    ``__getitem__`` returns ``{"seq": LongTensor[input_length], "target": FloatTensor[1, C],
    "content_mask": BoolTensor[input_length]}``. ``content_mask`` is ``True`` at real
    biological positions and ``False`` at padding (polarity per
    :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`); it is carried through the
    batch for mask-aware pooling but does not affect the loss in this path yet.
    Exposes ``celltype_names`` (the class names, ``C`` entries) — the name ``train.py``
    reads to size the finetuning head and label per-class logging.
    """

    def __init__(self, data: LabeledSequenceData) -> None:
        """Wrap a ``LabeledSequenceData``; one-hot targets and content mask are precomputed once."""
        self._data = data
        self._seqs = data.integer_encoded
        self._targets = data.one_hot_targets()
        self._content_masks = data.content_mask

    @property
    def celltype_names(self) -> list[str]:
        return self._data.celltype_names

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "seq": self._seqs[idx],
            "target": self._targets[idx],
            "content_mask": self._content_masks[idx],
        }


class SequenceClassificationDataModule(L.LightningDataModule):
    """Stratified K-fold sequence-to-label classification from a CSV/TSV table.

    Fold ``fold`` (0-based) is held out for validation; the remaining folds train.
    There is no separate test split — for a held-out estimate on small data, run
    every ``fold`` and pool the validation (out-of-fold) predictions.
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        label_column: str,
        input_length: int,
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
            n_splits: Number of stratified folds.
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
        super().__init__()
        if input_length <= 0:
            msg = f"input_length must be positive, got {input_length}"
            logger.error(msg)
            raise ValueError(msg)
        if n_splits < 2:
            msg = f"n_splits must be >= 2 for stratified K-fold, got {n_splits}"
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
        self.save_hyperparameters()
        self.table_path = Path(table_path)
        self.sequence_column = sequence_column
        self.label_column = label_column
        self.input_length = input_length
        self.n_splits = n_splits
        self.fold = fold
        self.class_names = list(class_names) if class_names is not None else None
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.seed = seed
        self.species = species
        if mode != "single-species":
            msg = f"SequenceClassificationDataModule supports mode='single-species' only, got {mode!r}"
            logger.error(msg)
            raise ValueError(msg)
        # Consumed by cfg.mode = ${data.mode} and the single-species training path.
        self.mode = mode
        self.train_dataset: SequenceClassificationDataset | None = None
        self.val_dataset: SequenceClassificationDataset | None = None
        self.test_dataset: SequenceClassificationDataset | None = None

    def _load_table(self) -> pd.DataFrame:
        """Read the table and drop rows with a blank sequence or label."""
        if not self.table_path.exists():
            msg = f"table_path does not exist: {self.table_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        sep = "\t" if self.table_path.suffix.lower() in (".tsv", ".tab") else ","
        # keep_default_na=False so a literal label like "None" is kept as a class
        # (not coerced to NaN) and empty cells stay as "" for the blank filter below.
        df = pd.read_csv(self.table_path, sep=sep, keep_default_na=False, dtype=str)
        for col in (self.sequence_column, self.label_column):
            if col not in df.columns:
                msg = f"Column '{col}' not found in {self.table_path}; have {list(df.columns)}"
                logger.error(msg)
                raise ValueError(msg)
        df = df[[self.sequence_column, self.label_column]].copy()
        # Strip once up front so whitespace-padded values (" ACGT ", " Weak ") don't
        # slip past the blank check and later fail validation or split into duplicate
        # class names. Sequences drop *all* whitespace (internal newlines/spaces from
        # wrapped or copy-pasted cells are not biological); labels only trim edges so a
        # legitimate internal space (e.g. "No activity") is preserved.
        raw_seq = df[self.sequence_column]
        df[self.sequence_column] = raw_seq.str.replace(r"\s+", "", regex=True)
        n_internal_ws = int((df[self.sequence_column] != raw_seq.str.strip()).sum())
        if n_internal_ws:
            logger.warning("Removed internal whitespace (e.g. newlines) from %d sequence(s)", n_internal_ws)
        df[self.label_column] = df[self.label_column].str.strip()
        blank = df[self.sequence_column].eq("") | df[self.label_column].eq("")
        n_blank = int(blank.sum())
        if n_blank:
            logger.info("Dropping %d rows with blank sequence or label", n_blank)
        return df[~blank].reset_index(drop=True)

    def setup(self, stage: str | None = None) -> None:
        """Load the table, resolve classes, and build the fold's train/val datasets."""
        if not 0 <= self.fold < self.n_splits:
            msg = f"fold must be in [0, {self.n_splits}), got {self.fold}"
            logger.error(msg)
            raise ValueError(msg)

        df = self._load_table()
        sequences = df[self.sequence_column].tolist()
        raw_labels = df[self.label_column].tolist()

        class_names = self.class_names if self.class_names is not None else sorted(set(raw_labels))
        name_to_idx = {name: i for i, name in enumerate(class_names)}
        unknown = sorted(set(raw_labels) - set(class_names))
        if unknown:
            msg = f"Labels not in class_names {class_names}: {unknown}"
            logger.error(msg)
            raise ValueError(msg)
        y = np.array([name_to_idx[label] for label in raw_labels])

        min_count = np.bincount(y, minlength=len(class_names)).min()
        if min_count < self.n_splits:
            msg = (
                f"Smallest class has {min_count} samples < n_splits={self.n_splits}; "
                "stratified K-fold needs at least n_splits samples per class."
            )
            logger.error(msg)
            raise ValueError(msg)

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        train_idx, val_idx = list(skf.split(np.zeros(len(y)), y))[self.fold]

        def build(indices: np.ndarray) -> SequenceClassificationDataset:
            data = LabeledSequenceData(
                sequences=[sequences[i] for i in indices],
                labels=y[indices],
                class_names=class_names,
                input_length=self.input_length,
                pad_value=N_INDEX,
            )
            return SequenceClassificationDataset(data)

        self.train_dataset = build(train_idx)
        self.val_dataset = build(val_idx)
        logger.info(
            "Fold %d/%d: %d train / %d val, %d classes: %s",
            self.fold,
            self.n_splits,
            len(self.train_dataset),
            len(self.val_dataset),
            len(class_names),
            class_names,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader | None:
        """No dedicated test split — use out-of-fold validation across all folds."""
        return None
