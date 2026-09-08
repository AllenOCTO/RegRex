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

The split strategy is a :class:`~regrex.data.splitters.Splitter` instance passed at
construction.  See :mod:`regrex.data.splitters` for built-in strategies and how to add
a new one.
"""

from __future__ import annotations

from collections.abc import Sized
from pathlib import Path
from typing import cast

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from regrex.data.sequence_data import SequenceData
from regrex.data.splitters import SplitIndices, Splitter
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class SequenceItemDataset(Dataset):
    """Shared per-item adapter serving ``{"seq", "target", "content_mask"}``.

    Both the classification and regression datasets are the same thin adapter over a
    :class:`~regrex.data.sequence_data.SequenceData` — only the target accessor differs.
    Subclasses pass the precomputed ``(N, 1, C)`` target tensor and ``celltype_names``;
    the integer-encoded sequences and content mask come from the shared ``SequenceData``.

    ``__getitem__`` returns ``{"seq": LongTensor (input_length,), "target": FloatTensor (1, C),
    "content_mask": BoolTensor (input_length,)}``. ``content_mask`` is ``True`` at real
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
    splitting, dataloaders) is shared.  The split strategy is an injected
    :class:`~regrex.data.splitters.Splitter` — the datamodule has no split-specific
    parameters of its own.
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
                :mod:`regrex.data.splitters` for built-in options.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Random seed forwarded to the splitter for reproducibility.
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
    def _target_columns(self) -> list[str]:
        """Column name(s) — besides the sequence — required from the table."""
        raise NotImplementedError

    def _prepare(self, df: pd.DataFrame) -> None:
        """Cache any derived state from the full table before splitting (optional).

        Called once in :meth:`setup` after loading and before splitting — e.g. resolve
        and validate class names for classification. Default: no-op.
        """

    def _stratify_labels(self) -> np.ndarray | None:
        """Per-row labels used to stratify the split, or ``None`` for unstratified."""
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
        # Dedupe while preserving order: a splitter may name a column that is also the
        # sequence or a target column, which would otherwise yield duplicate df columns.
        keep = list(dict.fromkeys([self.sequence_column, *target_cols, *self.splitter.extra_columns()]))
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

        blank = self._drop_mask(df, target_cols)
        n_blank = int(blank.sum())
        if n_blank:
            logger.info("Dropping %d rows with a blank sequence or target", n_blank)
        return df[~blank].reset_index(drop=True)

    def _drop_mask(self, df: pd.DataFrame, target_cols: list[str]) -> pd.Series:
        """Boolean mask of rows to drop: a blank sequence, or any blank target column.

        Subclasses may relax the target condition (e.g. masked multi-task keeps a row that
        has at least one measured target). ``df`` columns are still string-typed here.
        """
        blank = df[self.sequence_column].eq("")
        for col in target_cols:
            blank = blank | df[col].eq("")
        return blank

    def _split_indices(self, df: pd.DataFrame) -> SplitIndices:
        """Delegate to the injected splitter."""
        return self.splitter.split(df, stratify_labels=self._stratify_labels(), seed=self.seed)

    def setup(self, stage: str | None = None) -> None:
        """Load the table, split it, and build the train/val/(test) datasets."""
        df = self._load_table()
        self._prepare(df)
        split = self._split_indices(df)

        def subset(idx: np.ndarray | None) -> Dataset | None:
            if idx is None or len(idx) == 0:
                return None
            return self._build_dataset(df.iloc[idx].reset_index(drop=True))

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
