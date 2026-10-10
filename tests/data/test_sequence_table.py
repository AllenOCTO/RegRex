"""Tests for the shared :class:`SequenceTableDataModule` base.

Split behaviour is exercised through the injected :class:`~regrex.data.splitters.Splitter`;
see ``test_splitters.py`` for splitter-in-isolation tests.  Here we cover the base
directly via a minimal concrete subclass, verifying table reading, cleaning, and
dataloader assembly with all three splitter types.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

from regrex.data.sequence_table import SequenceTableDataModule
from regrex.data.splitters import ColumnSplitter, KFoldSplitter, RandomSplitter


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

    def __init__(self, table_path: str, splitter=None, **kwargs) -> None:
        super().__init__(
            table_path=table_path,
            sequence_column="seq",
            input_length=8,
            splitter=splitter if splitter is not None else KFoldSplitter(),
            **kwargs,
        )

    def _target_columns(self) -> list[str]:
        return ["y"]

    def _build_dataset(self, df: pd.DataFrame) -> _TinyDataset:
        return _TinyDataset(df)


def _write(tmp_path, rows) -> str:
    path = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


# ---------------------------------------------------------------------------
# ColumnSplitter mode
# ---------------------------------------------------------------------------


def test_split_column_train_val_test(tmp_path):
    rows = (
        [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 5
        + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
        + [{"seq": "ACGTACGT", "y": 3.0, "split": "test"}] * 3
    )
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 5
    assert len(dm.val_dataset) == 2
    assert len(dm.test_dataset) == 3
    assert dm.test_dataloader() is not None
    batch = next(iter(dm.train_dataloader()))
    assert "seq" in batch and "target" in batch


def test_split_column_is_case_insensitive(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "TRAIN"}] * 3 + [{"seq": "ACGTACGT", "y": 2.0, "split": "Val"}] * 2
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 3
    assert len(dm.val_dataset) == 2


def test_split_column_no_test_group(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 4 + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    dm.setup()
    assert dm.test_dataset is None
    assert dm.test_dataloader() is None


def test_unrecognized_split_value_warns(tmp_path, caplog):
    """Rows with a split value matching no expected label are dropped with a warning."""
    rows = (
        [{"seq": "ACGTACGT", "y": 1.0, "split": "train"}] * 3
        + [{"seq": "ACGTACGT", "y": 2.0, "split": "val"}] * 2
        + [{"seq": "ACGTACGT", "y": 3.0, "split": "validation"}] * 2  # typo -> unrecognized
    )
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    with caplog.at_level(logging.WARNING):
        dm.setup()
    assert len(dm.train_dataset) == 3
    assert len(dm.val_dataset) == 2
    assert "unrecognized" in caplog.text
    assert "'validation'" in caplog.text  # the offending value is surfaced


def test_empty_train_split_raises(tmp_path):
    """An empty training split fails fast in setup(), not later in train_dataloader()."""
    rows = [{"seq": "ACGTACGT", "y": 1.0, "split": "val"}] * 3
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    with pytest.raises(ValueError, match="Training split is empty"):
        dm.setup()


# ---------------------------------------------------------------------------
# KFoldSplitter mode
# ---------------------------------------------------------------------------


def test_kfold_without_split_column(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(10)]
    dm = _TableDM(_write(tmp_path, rows), splitter=KFoldSplitter(n_splits=5, fold=0))
    dm.setup()
    assert len(dm.train_dataset) == 8
    assert len(dm.val_dataset) == 2
    assert dm.test_dataset is None  # K-fold has no test split


def test_kfold_requires_n_splits_ge_2(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 4
    with pytest.raises(ValueError, match="n_splits"):
        _TableDM(_write(tmp_path, rows), splitter=KFoldSplitter(n_splits=1))


# ---------------------------------------------------------------------------
# RandomSplitter mode
# ---------------------------------------------------------------------------


def test_random_mode_val_fraction(tmp_path):
    """val set size equals val_fraction * N."""
    n = 100
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(n)]
    dm = _TableDM(_write(tmp_path, rows), splitter=RandomSplitter(val_fraction=0.2, n_splits=5, fold=0))
    dm.setup()
    assert len(dm.val_dataset) == 20
    assert len(dm.train_dataset) == 80
    assert dm.test_dataset is None


def test_random_mode_different_folds_give_different_splits(tmp_path):
    """Different fold indices select different random draws — val sets differ."""
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(50)]
    val_fingerprints = set()
    for fold in range(3):
        dm = _TableDM(_write(tmp_path, rows), splitter=RandomSplitter(val_fraction=0.2, n_splits=5, fold=fold))
        dm.setup()
        val_fingerprints.add(frozenset(dm.val_dataset.tgts))
    assert len(val_fingerprints) >= 2


def test_random_mode_no_test_split(tmp_path):
    rows = [{"seq": "ACGTACGT", "y": float(i)} for i in range(20)]
    dm = _TableDM(_write(tmp_path, rows), splitter=RandomSplitter(val_fraction=0.2, n_splits=3, fold=0))
    dm.setup()
    assert dm.test_dataset is None


# ---------------------------------------------------------------------------
# Table cleaning
# ---------------------------------------------------------------------------


def test_split_column_overlapping_sequence_column(tmp_path):
    """A split_column that collides with the sequence column must not crash on duplicate
    df columns; the keep-list is deduped so cleaning runs and the clear domain error wins."""
    rows = [{"seq": "ACGTACGT", "y": 1.0}] * 4
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("seq"))
    # DNA values match no train/val/test label -> every row dropped -> clear empty-train error
    # (not a pandas "duplicate columns" / .str-on-DataFrame failure).
    with pytest.raises(ValueError, match="Training split is empty"):
        dm.setup()


def test_blank_sequence_row_dropped(tmp_path):
    rows = [
        {"seq": "ACGTACGT", "y": 1.0, "split": "train"},
        {"seq": "", "y": 2.0, "split": "train"},
        {"seq": "ACGT", "y": 3.0, "split": "val"},
    ]
    dm = _TableDM(_write(tmp_path, rows), splitter=ColumnSplitter("split"), batch_size=2)
    dm.setup()
    assert len(dm.train_dataset) == 1  # blank-sequence row dropped


# ---------------------------------------------------------------------------
# Shared lossless reading: the in-memory path now rejects what pandas would silently alter
# ---------------------------------------------------------------------------


def test_nul_byte_in_a_field_is_rejected_not_truncated(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("seq,y,split\nACGTACGT,1.0,train\nACGT\x00ACGT,2.0,train\nACGTACGT,3.0,val\n")
    dm = _TableDM(str(path), splitter=ColumnSplitter("split"), batch_size=2)
    with pytest.raises(ValueError, match=r"row 1 \(line 3\) column 'seq' contains a NUL byte"):
        dm.setup()


def test_repeated_header_names_are_rejected_not_renamed(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("seq,y,y,split\nACGTACGT,1.0,2.0,train\n")
    dm = _TableDM(str(path), splitter=ColumnSplitter("split"), batch_size=2)
    with pytest.raises(ValueError, match=r"header repeats column name\(s\) \['y'\]"):
        dm.setup()


def test_legacy_normalization_is_preserved_after_shared_reading(tmp_path, caplog):
    """Whitespace in sequences, trimmed targets and blank-row dropping still apply on this path."""
    path = tmp_path / "table.tsv"
    path.write_text("seq\ty\tsplit\nACGT ACGT\t 1.0 \ttrain\n\t2.0\ttrain\nACGTACGT\t3.0\tval\n")
    dm = _TableDM(str(path), splitter=ColumnSplitter("split"), batch_size=2)
    with caplog.at_level(logging.WARNING):
        dm.setup()
    assert len(dm.train_dataset) == 1 and len(dm.val_dataset) == 1
    assert dm.train_dataset.seqs == ["ACGTACGT"] and dm.train_dataset.tgts == [1.0]
    assert "Removed internal whitespace" in caplog.text
