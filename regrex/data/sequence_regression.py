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

All three split modes from the base class are supported. ``split_mode="column"`` is the
typical choice for MPRA datasets with pre-defined folds (e.g. lentiMPRA). Targets are
shaped ``(1, T)`` so ``process_single_batch``'s crop/mask path is a no-op and
predictions/targets line up as ``(B, T)`` for ``MSELoss``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.regression_sequence_data import RegressionSequenceData
from regrex.data.sequence_table import SequenceItemDataset, SequenceTableDataModule
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class SequenceRegressionDataset(SequenceItemDataset):
    """Per-item adapter over a ``RegressionSequenceData`` with continuous ``(1, T)`` targets.

    Serves ``{"seq", "target", "content_mask"}``; see :class:`SequenceItemDataset` for the
    shared item contract. ``celltype_names`` here are the target/track names.
    """

    def __init__(self, data: RegressionSequenceData) -> None:
        super().__init__(data, data.regression_targets(), data.celltype_names)


class SequenceRegressionDataModule(SequenceTableDataModule):
    """Sequence-to-value regression from a CSV/TSV table with continuous target column(s).

    Supports all three split modes: ``"kfold"`` (default), ``"random"``, and ``"column"``.
    ``split_mode`` must be set explicitly; setting ``split_column`` without
    ``split_mode="column"`` raises a ``ValueError``.
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        target_columns: str | list[str],
        input_length: int,
        split_mode: str = "kfold",
        split_column: str | None = None,
        split_labels: tuple[str, str, str] = ("train", "val", "test"),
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
        """Initialize the data module.

        Args:
            table_path: Path to a ``.csv`` or ``.tsv``/``.tab`` table.
            sequence_column: Column holding DNA strings.
            target_columns: One column name or a list of continuous target columns.
            input_length: Model input length; sequences are center cropped/padded to it.
            split_mode: One of ``"kfold"`` (default), ``"random"``, or ``"column"``.
            split_column: Column with split labels (required when ``split_mode="column"``).
            split_labels: ``(train, val, test)`` values expected in ``split_column``.
            val_fraction: Fraction held out for validation in ``"random"`` mode.
            n_splits: Number of folds / random draws.
            fold: Held-out validation fold index (``0 <= fold < n_splits``).
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Random seed for reproducible splits.
            species: Species tag; read by ``train.py`` for interface parity.
            mode: Must be ``"single-species"`` (so ``cfg.mode = ${data.mode}`` resolves).
        """
        super().__init__(
            table_path=table_path,
            sequence_column=sequence_column,
            input_length=input_length,
            split_mode=split_mode,
            split_column=split_column,
            split_labels=split_labels,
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
