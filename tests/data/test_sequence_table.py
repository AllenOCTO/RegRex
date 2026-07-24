"""Tests for the shared :class:`SequenceTableDataModule` base.

The K-fold path, table loading, and dataloaders are also exercised through
``SequenceClassificationDataModule`` (see ``test_sequence_classification.py``); here we
cover the base directly via a minimal concrete subclass, focusing on the split-column
mode (used by the regression datamodule) and shared cleaning behavior.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

from regrex.data.sequence_table import SequenceTableDataModule


class _TinyDataset(Dataset):
    def __init__(self, df: pd.DataFrame) -> None:
        self.seqs = df["seq"].tolist()
        self.tgts = df["y"].astype(float).tolist()

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"seq": self.seqs[idx], "target": torch.tensor(self.tgts[idx])}


class _TableDM(SequenceTableDataModule):
    """Minimal concrete subclass wiring the base hooks to a trivial dataset."""

    def __init__(self, table_path: str, **kwargs) -> None:
        super().__init__(table_path=table_path, sequence_column="seq", input_length=8, **kwargs)

    def _target_columns(self) -> list[str]:
        return ["y"]

    def _build_dataset(self, df: pd.DataFrame) -> _TinyDataset:
        return _TinyDataset(df)


def _write(tmp_path, rows) -> str:
    path = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_split_column_train_val_test(tmp_path):
    rows = (
        [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 5
        + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
        + [{"seq": "ACGTACGT", "y": 3.0, "split": "test"}] * 3
    )
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 5
    assert len(dm.val_dataset) == 2
    assert len(dm.test_dataset) == 3
    assert dm.test_dataloader() is not None
    batch = next(iter(dm.train_dataloader()))
    assert "seq" in batch and "target" in batch


def test_split_column_is_case_insensitive(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "TRAIN"}] * 3 + [{"seq": "ACGTACGT", "y": 2.0, "split": "Val"}] * 2
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 3
    assert len(dm.val_dataset) == 2


def test_split_column_no_test_group(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 4 + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    dm.setup()
    assert dm.test_dataset is None
    assert dm.test_dataloader() is None


def test_kfold_without_split_column(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(10)]
    dm = _TableDM(_write(tmp_path, rows), n_splits=5, fold=0)
    dm.setup()
    assert len(dm.train_dataset) == 8
    assert len(dm.val_dataset) == 2
    assert dm.test_dataset is None  # K-fold has no test split


def test_blank_sequence_row_dropped(tmp_path):
    rows = [
        {"seq": "ACGTACGT", "y": 1.0, "split": "train"},
        {"seq": "", "y": 2.0, "split": "train"},
        {"seq": "ACGT", "y": 3.0, "split": "val"},
    ]
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 1  # blank-sequence row dropped


def test_kfold_requires_n_splits_ge_2(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 4
    try:
        _TableDM(_write(tmp_path, rows), n_splits=1)
    except ValueError:
        return
    raise AssertionError("expected ValueError for n_splits < 2 in K-fold mode")


def test_unrecognized_split_value_warns(tmp_path, caplog):
    """Rows with a split value matching no expected label are dropped with a warning."""
    rows = (
        [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 3
        + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
        + [{"seq": "ACGTACGT", "y": 3.0, "split": "validation"}] * 2  # typo -> unrecognized
    )
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    with caplog.at_level(logging.WARNING):
        dm.setup()
    assert len(dm.train_dataset) == 3
    assert len(dm.val_dataset) == 2
    assert "unrecognized" in caplog.text
    assert "'validation'" in caplog.text  # the offending value is surfaced


def test_empty_train_split_raises(tmp_path):
    """An empty training split fails fast in setup(), not later in train_dataloader()."""
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "val"}] * 3
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    with pytest.raises(ValueError, match="Training split is empty"):
        dm.setup()


# ---------------------------------------------------------------------------
# split_mode="column" explicit
# ---------------------------------------------------------------------------


def test_column_mode_explicit(tmp_path):
    """split_mode='column' routes by split_column values — train/val/test."""
    rows = (
        [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 5
        + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
        + [{"seq": "ACGTACGT", "y": 3.0, "split": "test"}] * 3
    )
    dm = _TableDM(_write(tmp_path, rows), split_mode="column", split_column="split", batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 5
    assert len(dm.val_dataset) == 2
    assert len(dm.test_dataset) == 3


def test_column_mode_requires_split_column(tmp_path):
    """split_mode='column' without split_column is an immediate ValueError."""
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 3
    with pytest.raises(ValueError, match="split_column"):
        _TableDM(_write(tmp_path, rows), split_mode="column")


# ---------------------------------------------------------------------------
# split_mode="random"
# ---------------------------------------------------------------------------


def test_random_mode_val_fraction(tmp_path):
    """val set size ≈ val_fraction * N."""
    n = 100
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(n)]
    dm = _TableDM(_write(tmp_path, rows), split_mode="random", val_fraction=0.2, n_splits=5, fold=0)
    dm.setup()
    # With 100 rows and val_fraction=0.2, ShuffleSplit yields exactly 20 val rows.
    assert len(dm.val_dataset) == 20
    assert len(dm.train_dataset) == 80
    assert dm.test_dataset is None


def test_random_mode_different_folds_give_different_splits(tmp_path):
    """Different fold indices select different random draws — val sets differ."""
    n = 50
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(n)]

    val_fingerprints = set()
    for fold in range(3):
        dm = _TableDM(_write(tmp_path, rows), split_mode="random", val_fraction=0.2, n_splits=5, fold=fold)
        dm.setup()
        val_fingerprints.add(frozenset(dm.val_dataset.tgts))
    # Different folds sample different subsets; all three fingerprints should differ.
    assert len(val_fingerprints) == 3


def test_random_mode_no_test_split(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(20)]
    dm = _TableDM(_write(tmp_path, rows), split_mode="random", val_fraction=0.2, n_splits=3, fold=0)
    dm.setup()
    assert dm.test_dataset is None


# ---------------------------------------------------------------------------
# split_mode validation
# ---------------------------------------------------------------------------


def test_split_column_without_column_mode_raises(tmp_path):
    """Setting split_column while split_mode != 'column' is a configuration error."""
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 4
    with pytest.raises(ValueError, match="split_column.*ignored"):
        _TableDM(_write(tmp_path, rows), split_column="split")  # split_mode defaults to "kfold"


def test_unknown_split_mode_raises(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 4
    with pytest.raises(ValueError, match="split_mode"):
        _TableDM(_write(tmp_path, rows), split_mode="stratified")


def test_invalid_val_fraction_raises(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 4
    with pytest.raises(ValueError, match="val_fraction"):
        _TableDM(_write(tmp_path, rows), split_mode="random", val_fraction=1.5)
