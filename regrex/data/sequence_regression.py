"""Sequence-to-value regression data.

Loads a table (CSV/TSV) of DNA sequences paired with one or more continuous target
columns and serves integer-encoded sequences with ``(1, T)`` float targets for finetuning
a GAP/scalar regressor (e.g. an AlphaGenome encoder + MLP head) with ``MSELoss`` and
correlation metrics — the MPRA-activity counterpart of
:class:`~regrex.data.sequence_classification.SequenceClassificationDataModule`.

Table reading, splitting, and dataloaders come from
:class:`~regrex.data.sequence_table.SequenceTableDataModule`; this module supplies the
continuous target hooks. Encoding is delegated to
:class:`~regrex.data.regression_sequence_data.RegressionSequenceData`
(a :class:`~regrex.data.sequence_data.SequenceData` subclass).

Splitting is either by an explicit split column (e.g. lentiMPRA folds pre-mapped to
train/val/test by ``scripts/mpra/prepare_lentimpra.py``) or K-fold when no split column is
given. Targets are shaped ``(1, T)`` so ``process_single_batch``'s crop/mask path is a
no-op and predictions/targets line up as ``(B, T)`` for ``MSELoss``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from regrex.data.regression_sequence_data import RegressionSequenceData
from regrex.data.sequence_table import SequenceTableDataModule
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class SequenceRegressionDataset(Dataset):
    """Thin adapter serving per-item ``{"seq", "target", "content_mask"}`` from a ``RegressionSequenceData``.

    ``__getitem__`` returns ``{"seq": LongTensor[input_length], "target": FloatTensor[1, T],
    "content_mask": BoolTensor[input_length]}``. ``content_mask`` is ``True`` at real
    biological positions and ``False`` at padding (polarity per
    :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`); it is carried through the
    batch for mask-aware pooling but does not affect the loss in this path yet.
    Exposes ``celltype_names`` (the target names, ``T`` entries) — the name ``train.py``
    reads to size the finetuning head and label per-target logging.
    """

    def __init__(self, data: RegressionSequenceData) -> None:
        """Wrap a ``RegressionSequenceData``; ``(N, 1, T)`` targets and content mask are precomputed once."""
        self._data = data
        self._seqs = data.integer_encoded
        self._targets = data.regression_targets()
        self._content_masks = data.content_mask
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


class SequenceRegressionDataModule(SequenceTableDataModule):
    """Sequence-to-value regression from a CSV/TSV table with continuous target column(s).

    Split either by an explicit ``split_column`` (values train/val/test) or, when it is
    ``None``, by K-fold (``fold`` held out for validation, no test split).
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        target_columns: str | list[str],
        input_length: int,
        split_column: str | None = None,
        split_labels: tuple[str, str, str] = ("train", "val", "test"),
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
        """Initialize the data module.

        Args:
            table_path: Path to a ``.csv`` or ``.tsv``/``.tab`` table.
            sequence_column: Column holding DNA strings.
            target_columns: One column name or a list of continuous target columns.
            input_length: Model input length; sequences are center cropped/padded to it.
            split_column: If set, split by this column's values (see ``split_labels``);
                if ``None``, use stratification-free K-fold with ``n_splits``/``fold``.
            split_labels: ``(train, val, test)`` values expected in ``split_column``.
            n_splits: Number of folds (K-fold mode only).
            fold: Held-out validation fold index (K-fold mode only).
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Seed for the K-fold shuffle.
            species: Species tag; read by ``train.py`` for interface parity.
            mode: Must be ``"single-species"`` (so ``cfg.mode = ${data.mode}`` resolves).
        """
        super().__init__(
            table_path=table_path,
            sequence_column=sequence_column,
            input_length=input_length,
            split_column=split_column,
            split_labels=split_labels,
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
        self.target_columns = [target_columns] if isinstance(target_columns, str) else list(target_columns)
        if not self.target_columns:
            msg = "target_columns must be non-empty"
            logger.error(msg)
            raise ValueError(msg)

    def _target_columns(self) -> list[str]:
        return self.target_columns

    def _build_dataset(self, df: pd.DataFrame) -> SequenceRegressionDataset:
        try:
            targets = df[self.target_columns].astype(np.float32).to_numpy()
        except ValueError as exc:
            msg = f"target column(s) {self.target_columns} must be numeric: {exc}"
            logger.error(msg)
            raise ValueError(msg) from exc
        if not np.isfinite(targets).all():
            n_bad = int((~np.isfinite(targets)).any(axis=1).sum())
            msg = f"{n_bad} row(s) have a non-finite (NaN/inf) value in target column(s) {self.target_columns}"
            logger.error(msg)
            raise ValueError(msg)
        data = RegressionSequenceData(
            sequences=df[self.sequence_column].tolist(),
            targets=targets,
            target_names=self.target_columns,
            input_length=self.input_length,
            pad_value=N_INDEX,
        )
        return SequenceRegressionDataset(data)
