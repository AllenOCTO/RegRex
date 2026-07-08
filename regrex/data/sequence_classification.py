"""Sequence-to-label classification data.

Loads a table (CSV/TSV) of DNA sequences paired with a categorical label column and
serves integer-encoded sequences with one-hot targets for finetuning a GAP/scalar
classifier (e.g. DilatedCNN) with ``CrossEntropyLoss`` and the classification metrics.

Two conventions make this work with the existing training pipeline unchanged:

* Sequences are center cropped/padded to the model ``input_length``; padding uses
  ``N`` (index 4, one-hot ``[0, 0, 0, 0]``) rather than ``-1``. A GAP model has a
  single output bin spanning the whole input, and
  :func:`regrex.training.batch_utils.create_bin_mask_from_sequence` drops any bin
  that is majority ``-1`` padding — so ``-1`` padding would silently discard every
  short sequence. ``N`` padding keeps every sample valid.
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

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, seq_to_indices, validate_dna_sequence

logger = setup_logger(__name__)


def encode_to_length(seq: str, input_length: int) -> np.ndarray:
    """Integer-encode a DNA string and center crop/pad to ``input_length``.

    Padding uses ``N`` (:data:`N_INDEX`, one-hot ``[0, 0, 0, 0]``) so a GAP model's
    single output bin stays valid under
    :func:`regrex.training.batch_utils.create_bin_mask_from_sequence`.

    Args:
        seq: DNA string, ``A/C/G/T/N`` only (case-insensitive). Padding (``.``) and
            other IUPAC codes are rejected: a ``.`` encodes to ``-1`` and would
            silently mask out the sole bin of a short sequence.
        input_length: Target length ``L`` after crop/pad.

    Returns:
        ``int64`` array of shape ``(input_length,)`` with values in ``{0..4}``.

    Raises:
        ValueError: If ``seq`` contains characters other than ``A/C/G/T/N``.
    """
    seq = seq.upper()
    if not validate_dna_sequence(seq, allow_n=True, allow_padding=False):
        msg = f"Invalid DNA sequence (allowed A/C/G/T/N, case-insensitive): {seq[:50]!r}"
        logger.error(msg)
        raise ValueError(msg)
    idx = seq_to_indices(seq).astype(np.int64)
    length = idx.shape[0]
    if length == input_length:
        return idx
    if length > input_length:
        start = (length - input_length) // 2
        return idx[start : start + input_length]
    pad_total = input_length - length
    left = pad_total // 2
    right = pad_total - left
    return np.concatenate([np.full(left, N_INDEX, dtype=np.int64), idx, np.full(right, N_INDEX, dtype=np.int64)])


class SequenceClassificationDataset(Dataset):
    """One split of (sequence, one-hot label) pairs.

    ``__getitem__`` returns ``{"seq": LongTensor[input_length], "target": FloatTensor[1, C]}``.
    Exposes ``celltype_names`` (the class names, ``C`` entries) — the name
    ``train.py`` reads to size the finetuning head and label per-class logging.
    """

    def __init__(
        self,
        sequences: list[str],
        labels: np.ndarray,
        class_names: list[str],
        input_length: int,
    ) -> None:
        """Initialize the dataset.

        Args:
            sequences: DNA strings for this split.
            labels: Integer class indices ``(N,)`` into ``class_names``.
            class_names: Ordered class names; index ``i`` is class ``class_names[i]``.
            input_length: Sequence length after crop/pad.
        """
        if len(sequences) != len(labels):
            msg = f"sequences ({len(sequences)}) and labels ({len(labels)}) length mismatch"
            logger.error(msg)
            raise ValueError(msg)
        self.class_names = list(class_names)
        self.celltype_names = self.class_names
        self.num_classes = len(self.class_names)
        self.input_length = input_length
        # All rows share input_length, so store one contiguous (N, L) tensor rather
        # than a list of 1-D tensors: less per-item overhead, faster collation.
        if sequences:
            self.seqs = torch.stack([torch.from_numpy(encode_to_length(s, input_length)) for s in sequences])
        else:
            self.seqs = torch.empty((0, input_length), dtype=torch.long)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def __len__(self) -> int:
        return self.seqs.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        target = torch.zeros(1, self.num_classes, dtype=torch.float32)
        target[0, self.labels[idx]] = 1.0
        return {"seq": self.seqs[idx], "target": target}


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
        # class names.
        df[self.sequence_column] = df[self.sequence_column].str.strip()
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

        self.train_dataset = SequenceClassificationDataset(
            [sequences[i] for i in train_idx], y[train_idx], class_names, self.input_length
        )
        self.val_dataset = SequenceClassificationDataset(
            [sequences[i] for i in val_idx], y[val_idx], class_names, self.input_length
        )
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
