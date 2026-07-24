"""Base data module for file-backed sequence tables (CRE-style, usually small sets).

Shared foundation for the supervised sequence-to-target data modules that read a table
(CSV/TSV) of DNA sequences paired with target column(s):
:class:`~regrex.data.sequence_classification.SequenceClassificationDataModule`
(categorical) and :class:`~regrex.data.sequence_regression.SequenceRegressionDataModule`
(continuous). It owns the parts that do not depend on the target type — reading and
cleaning the table, splitting into train/val/test, and serving dataloaders — and delegates
the target-specific pieces to three hooks (:meth:`_target_columns`, :meth:`_prepare`,
:meth:`_build_dataset`). Sequence encoding / crop-pad / validation is handled by the
:class:`~regrex.data.sequence_data.SequenceData` subclass each hook builds.

Distinct from the zarr/BigWig genomic-track path
(:class:`~regrex.data.lightning_datamodule.ZarrDataModule`): this is for smaller,
file-backed sets of individual sequences (e.g. designed CREs, MPRA libraries).

Splitting supports three modes (``split_mode``):

* **``"kfold"``** (default): ``StratifiedKFold`` when :meth:`_stratify_labels` returns
  labels, plain ``KFold`` otherwise. Fold ``fold`` of ``n_splits`` is held out for
  validation; no test split.
* **``"random"``**: ``StratifiedShuffleSplit`` (or ``ShuffleSplit`` for regression) with
  ``test_size=val_fraction``. Each of the ``n_splits`` random draws is independent;
  ``fold`` selects which draw is used. Useful for averaging multiple 80/20 random splits.
* **``"column"``**: a ``split_column`` in the CSV assigns rows to ``"train"`` / ``"val"``
  / ``"test"`` by value. Supports arbitrary fixed splits (e.g. species-stratified).
  Requires ``split_column`` to be set.

"""

from __future__ import annotations

from collections.abc import Sized
from pathlib import Path
from typing import cast

import lightning as L
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from regrex.data.sequence_data import SequenceData
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class SequenceItemDataset(Dataset):
    """Shared per-item adapter serving ``{"seq", "target", "content_mask"}``.

    Both the classification and regression datasets are the same thin adapter over a
    :class:`~regrex.data.sequence_data.SequenceData` — only the target accessor differs.
    Subclasses pass the precomputed ``(N, 1, T)`` target tensor and ``celltype_names``;
    the integer-encoded sequences and content mask come from the shared ``SequenceData``.

    ``__getitem__`` returns ``{"seq": LongTensor[input_length], "target": FloatTensor[1, T],
    "content_mask": BoolTensor[input_length]}``. ``content_mask`` is ``True`` at real
    biological positions and ``False`` at padding (polarity per
    :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`); it is carried through the
    batch for mask-aware pooling. ``celltype_names`` is the name ``train.py`` reads to size
    the finetuning head.
    """

    def __init__(self, data: SequenceData, targets: torch.Tensor, celltype_names: list[str]) -> None:
        self._seqs = data.integer_encoded
        self._targets = targets
        self._content_masks = data.content_mask
        self._celltype_names = list(celltype_names)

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
    """Read a CSV/TSV of sequences + target(s), split, and serve dataloaders.

    Subclasses implement the target-specific hooks; everything else (table cleaning,
    splitting, dataloaders) is shared. See the module docstring for the split modes.
    """

    _VALID_SPLIT_MODES: frozenset[str] = frozenset({"kfold", "random", "column"})

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        input_length: int,
        *,
        split_column: str | None = None,
        split_labels: tuple[str, str, str] = ("train", "val", "test"),
        split_mode: str = "kfold",
        val_fraction: float = 0.2,
        n_splits: int = 5,
        fold: int = 0,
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
            split_column: Column holding split labels (required for ``split_mode="column"``).
            split_labels: ``(train, val, test)`` values expected in ``split_column``
                (case-insensitive). A missing/empty test group yields no test split.
            split_mode: One of ``"kfold"`` (default), ``"random"``, or ``"column"``.
                See the module docstring for semantics.
            val_fraction: Fraction of data held out for validation in ``"random"`` mode.
                Ignored for ``"kfold"`` and ``"column"``.
            n_splits: Number of folds / random draws for ``"kfold"`` and ``"random"`` modes.
            fold: Which split to use as validation, ``0 <= fold < n_splits``.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Random seed for reproducible splits.
            species: Species tag; inert here but read by ``train.py`` for interface parity.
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
        if split_mode not in self._VALID_SPLIT_MODES:
            msg = f"split_mode must be one of {sorted(self._VALID_SPLIT_MODES)}, got {split_mode!r}"
            logger.error(msg)
            raise ValueError(msg)
        if split_mode == "column" and split_column is None:
            msg = "split_mode='column' requires split_column to be set"
            logger.error(msg)
            raise ValueError(msg)
        if split_column is not None and split_mode != "column":
            msg = (
                f"split_column={split_column!r} is set but split_mode={split_mode!r} — "
                "the column will be ignored. Set split_mode='column' to split by this column."
            )
            logger.error(msg)
            raise ValueError(msg)
        if not (0.0 < val_fraction < 1.0):
            msg = f"val_fraction must be in (0, 1), got {val_fraction}"
            logger.error(msg)
            raise ValueError(msg)
        if split_mode == "kfold" and n_splits < 2:
            msg = f"n_splits must be >= 2 for split_mode='kfold', got {n_splits}"
            logger.error(msg)
            raise ValueError(msg)
        if split_mode == "random" and n_splits < 1:
            msg = f"n_splits must be >= 1 for split_mode='random', got {n_splits}"
            logger.error(msg)
            raise ValueError(msg)
        if mode != "single-species":
            msg = f"{type(self).__name__} supports mode='single-species' only, got {mode!r}"
            logger.error(msg)
            raise ValueError(msg)

        self.table_path = Path(table_path)
        self.sequence_column = sequence_column
        self.input_length = input_length
        self.split_column = split_column
        self.split_labels = tuple(s.lower() for s in split_labels)
        self.split_mode = split_mode
        self.val_fraction = val_fraction
        self.n_splits = n_splits
        self.fold = fold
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
    def _target_columns(self) -> list[str]:
        """Column name(s) — besides the sequence — required from the table."""
        raise NotImplementedError

    def _prepare(self, df: pd.DataFrame) -> None:
        """Cache any derived state from the full table before splitting (optional).

        Called once in :meth:`setup` after loading and before splitting — e.g. resolve
        and validate class names for classification. Default: no-op.
        """

    def _stratify_labels(self) -> np.ndarray | None:
        """Per-row labels used to stratify K-fold, or ``None`` for a plain ``KFold``."""
        return None

    def _build_dataset(self, df: pd.DataFrame) -> Dataset:
        """Build a ``Dataset`` from a split's subset (already row-sliced, index-reset)."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Shared implementation
    # ------------------------------------------------------------------
    def _load_table(self) -> pd.DataFrame:
        """Read the table; strip whitespace and drop rows with a blank sequence/target."""
        if not self.table_path.exists():
            msg = f"table_path does not exist: {self.table_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        sep = "\t" if self.table_path.suffix.lower() in (".tsv", ".tab") else ","
        # keep_default_na=False so literal values (e.g. label "None") stay strings and
        # empty cells stay "" for the blank filter below.
        df = pd.read_csv(self.table_path, sep=sep, keep_default_na=False, dtype=str)

        target_cols = self._target_columns()
        keep = [self.sequence_column, *target_cols]
        if self.split_column is not None:
            keep.append(self.split_column)
        for col in keep:
            if col not in df.columns:
                msg = f"Column '{col}' not found in {self.table_path}; have {list(df.columns)}"
                logger.error(msg)
                raise ValueError(msg)
        df = df[keep].copy()

        # Sequences drop *all* whitespace (wrapped/copy-pasted newlines are not
        # biological); target columns only trim edges so internal spaces are preserved.
        raw_seq = df[self.sequence_column]
        df[self.sequence_column] = raw_seq.str.replace(r"\s+", "", regex=True)
        n_internal_ws = int((df[self.sequence_column] != raw_seq.str.strip()).sum())
        if n_internal_ws:
            logger.warning("Removed internal whitespace (e.g. newlines) from %d sequence(s)", n_internal_ws)
        for col in target_cols:
            df[col] = df[col].str.strip()

        blank = df[self.sequence_column].eq("")
        for col in target_cols:
            blank = blank | df[col].eq("")
        n_blank = int(blank.sum())
        if n_blank:
            logger.info("Dropping %d rows with a blank sequence or target", n_blank)
        return df[~blank].reset_index(drop=True)

    def _split_indices(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return ``(train_idx, val_idx, test_idx)``; ``test_idx`` is ``None`` except in column mode."""
        if self.split_mode == "column":
            col = df[self.split_column].astype(str).str.strip().str.lower()
            train_label, val_label, test_label = self.split_labels
            train_idx = np.where(col.values == train_label)[0]
            val_idx = np.where(col.values == val_label)[0]
            test_idx = np.where(col.values == test_label)[0]
            # Rows whose split value matches none of the expected labels are dropped from
            # every split. Warn loudly so a typo'd/blank value isn't silently lost.
            matched = len(train_idx) + len(val_idx) + len(test_idx)
            if matched < len(df):
                unknown = sorted(set(col.unique()) - {train_label, val_label, test_label})
                unknown_preview = unknown[:10]
                logger.warning(
                    "%d row(s) had an unrecognized %r value and were dropped from all splits. Unknown values (showing %d/%d): %s",
                    len(df) - matched,
                    self.split_column,
                    len(unknown_preview),
                    len(unknown),
                    unknown_preview,
                )
            return train_idx, val_idx, (test_idx if len(test_idx) else None)

        if not 0 <= self.fold < self.n_splits:
            msg = f"fold must be in [0, {self.n_splits}), got {self.fold}"
            logger.error(msg)
            raise ValueError(msg)

        X = np.zeros(len(df))
        y = self._stratify_labels()

        if self.split_mode == "random":
            splitter: KFold | StratifiedKFold | ShuffleSplit | StratifiedShuffleSplit = (
                StratifiedShuffleSplit(n_splits=self.n_splits, test_size=self.val_fraction, random_state=self.seed)
                if y is not None
                else ShuffleSplit(n_splits=self.n_splits, test_size=self.val_fraction, random_state=self.seed)
            )
        else:  # kfold
            splitter = (
                StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
                if y is not None
                else KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
            )

        splits = list(splitter.split(X, y) if y is not None else splitter.split(X))
        train_idx, val_idx = splits[self.fold]
        return train_idx, val_idx, None

    def setup(self, stage: str | None = None) -> None:
        """Load the table, split it, and build the train/val/(test) datasets."""
        df = self._load_table()
        self._prepare(df)
        train_idx, val_idx, test_idx = self._split_indices(df)

        def subset(idx: np.ndarray | None) -> Dataset | None:
            if idx is None or len(idx) == 0:
                return None
            return self._build_dataset(df.iloc[idx].reset_index(drop=True))

        self.train_dataset = subset(train_idx)
        self.val_dataset = subset(val_idx)
        self.test_dataset = subset(test_idx)

        if self.train_dataset is None:
            if self.split_mode == "column":
                split_src = f"split column {self.split_column!r}"
            else:
                split_src = f"fold {self.fold}"
            msg = (
                f"Training split is empty after {split_src}; nothing to train on. "
                "Check the split assignment (e.g. a missing 'train' label) or the table contents."
            )
            logger.error(msg)
            raise ValueError(msg)

        if self.val_dataset is None:
            logger.info("Validation split is empty; skipping validation.")
        if self.split_mode == "column":
            split_desc = f"split_mode=column split_column={self.split_column!r}"
        elif self.split_mode == "random":
            split_desc = f"split_mode=random fold={self.fold}/{self.n_splits} val_fraction={self.val_fraction}"
        else:
            split_desc = f"split_mode=kfold fold={self.fold}/{self.n_splits}"
        logger.info(
            "%s: %d train / %d val / %d test",
            split_desc,
            len(cast(Sized, self.train_dataset)) if self.train_dataset else 0,
            len(cast(Sized, self.val_dataset)) if self.val_dataset else 0,
            len(cast(Sized, self.test_dataset)) if self.test_dataset else 0,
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
