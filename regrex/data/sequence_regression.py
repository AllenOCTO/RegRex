"""Sequence-to-value regression data.

Loads a table (CSV/TSV) of DNA sequences paired with one or more continuous target
columns and serves integer-encoded sequences with ``(1, C)`` float targets for finetuning
a GAP/scalar regressor (e.g. an AlphaGenome encoder + MLP head) with ``MSELoss`` and
correlation metrics — the MPRA-activity counterpart of
:class:`~regrex.data.sequence_classification.SequenceClassificationDataModule`.

Table reading, splitting, and dataloaders come from
:class:`~regrex.data.sequence_table.SequenceTableDataModule`; this module supplies the
continuous target hooks. Encoding is delegated to
:class:`~regrex.data.regression_sequence_data.RegressionSequenceData`
(a :class:`~regrex.data.sequence_data.SequenceData` subclass).

The split strategy is a :class:`~regrex.data.splitters.Splitter` passed at construction.
:class:`~regrex.data.splitters.ColumnSplitter` is the typical choice for MPRA datasets
with pre-defined folds. Targets are shaped
``(1, C)`` so ``process_single_batch``'s crop/mask path is a no-op and predictions/targets
line up as ``(B, C)`` for ``MSELoss``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.regression_sequence_data import RegressionSequenceData
from regrex.data.sequence_table import SequenceItemDataset, SequenceTableDataModule
from regrex.data.splitters import Splitter
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class SequenceRegressionDataset(SequenceItemDataset):
    """Per-item adapter over a ``RegressionSequenceData`` with continuous ``(1, C)`` targets.

    Serves ``{"seq", "target", "content_mask"}``; see :class:`SequenceItemDataset` for the
    shared item contract. ``celltype_names`` here are the target/track names.
    """

    def __init__(self, data: RegressionSequenceData) -> None:
        super().__init__(data, data.regression_targets(), data.celltype_names)


class SequenceRegressionDataModule(SequenceTableDataModule):
    """Sequence-to-value regression from a CSV/TSV table with continuous target column(s).

    The split strategy is a :class:`~regrex.data.splitters.Splitter` instance.
    See :mod:`regrex.data.splitters` for the three built-in strategies.
    """

    def __init__(
        self,
        table_path: str | Path,
        sequence_column: str,
        target_columns: str | list[str],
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
        allow_nan_targets: bool = False,
    ) -> None:
        """Initialize the data module.

        Args:
            table_path: Path to a ``.csv`` or ``.tsv``/``.tab`` table.
            sequence_column: Column holding DNA strings.
            target_columns: One column name or a list of continuous target columns.
            input_length: Model input length; sequences are center cropped/padded to it.
            splitter: Split strategy.  See :mod:`regrex.data.splitters`.
            batch_size: Samples per batch.
            num_workers: DataLoader worker processes.
            pin_memory: Pin memory for GPU transfer.
            drop_last: Drop the last (incomplete) training batch.
            seed: Seed forwarded to the splitter for reproducibility.
            species: Species tag; read by ``train.py`` for interface parity.
            mode: Must be ``"single-species"`` (so ``cfg.mode = ${data.mode}`` resolves).
            allow_nan_targets: If ``True``, keep ``NaN`` target entries (a track a sample did
                not measure) for masked multi-task training instead of raising; ``inf`` is
                still rejected. Defaults to ``False`` (all targets must be finite).
        """
        super().__init__(
            table_path=table_path,
            sequence_column=sequence_column,
            input_length=input_length,
            splitter=splitter,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            seed=seed,
            species=species,
            mode=mode,
        )
        self.save_hyperparameters(ignore=["splitter"])
        # The Splitter object itself is ignored (it round-trips to a lifeless dict); record a
        # human-readable summary so a checkpoint alone reveals which split produced it.
        self.hparams["split"] = self.splitter.describe()
        self.target_columns = [target_columns] if isinstance(target_columns, str) else list(target_columns)
        if not self.target_columns:
            msg = "target_columns must be non-empty"
            logger.error(msg)
            raise ValueError(msg)
        self.allow_nan_targets = allow_nan_targets

    def _target_columns(self) -> list[str]:
        return self.target_columns

    def _drop_mask(self, df: pd.DataFrame, target_cols: list[str]) -> pd.Series:
        """Keep rows with at least one measured target when ``allow_nan_targets`` is set."""
        if not self.allow_nan_targets:
            return super()._drop_mask(df, target_cols)
        blank_seq = df[self.sequence_column].eq("")
        if not target_cols:
            return blank_seq
        return blank_seq | df[target_cols].eq("").all(axis=1)

    def _build_dataset(self, df: pd.DataFrame) -> SequenceRegressionDataset:
        target_df = df[self.target_columns]
        if self.allow_nan_targets:
            target_df = target_df.replace("", np.nan)  # blank cell == unmeasured track -> NaN
        try:
            targets = target_df.astype(np.float32).to_numpy()
        except ValueError as exc:
            msg = f"target column(s) {self.target_columns} must be numeric: {exc}"
            logger.error(msg)
            raise ValueError(msg) from exc
        if self.allow_nan_targets:
            # NaN marks an unmeasured (masked) track for multi-task; still reject inf.
            if np.isinf(targets).any():
                n_bad = int(np.isinf(targets).any(axis=1).sum())
                msg = f"{n_bad} row(s) have an infinite value in target column(s) {self.target_columns}"
                logger.error(msg)
                raise ValueError(msg)
        elif not np.isfinite(targets).all():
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
