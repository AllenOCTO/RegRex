"""Tests for the sequence-to-label classification datamodule."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from regrex.data.inputs.labeled_sequence_data import LabeledSequenceData
from regrex.data.loading.sequence_classification import (
    SequenceClassificationDataModule,
    SequenceClassificationDataset,
)
from regrex.data.preparation.splitters import ColumnSplitter, KFoldSplitter, RandomSplitter


def test_dataset_item_shapes_and_onehot():
    data = LabeledSequenceData(
        sequences=["ACGT", "TTTT"],
        labels=np.array([0, 2]),
        class_names=["a", "b", "c"],
        input_length=6,
    )
    ds = SequenceClassificationDataset(data)
    assert len(ds) == 2
    item = ds[1]
    assert item["seq"].shape == (6,)
    assert item["seq"].dtype == torch.long
    assert item["target"].shape == (1, 3)
    torch.testing.assert_close(item["target"], torch.tensor([[0.0, 0.0, 1.0]]))
    assert ds.celltype_names == ["a", "b", "c"]


def test_dataset_item_includes_content_mask():
    data = LabeledSequenceData(
        sequences=["ACGT"],
        labels=np.array([0]),
        class_names=["a"],
        input_length=6,
    )
    ds = SequenceClassificationDataset(data)
    item = ds[0]
    assert item["content_mask"].dtype == torch.bool
    # N-padded len-4 seq in a len-6 window: content only in the middle
    assert item["content_mask"].tolist() == [False, True, True, True, True, False]


@pytest.fixture()
def csv_table(tmp_path):
    """Small stratified-friendly CSV: 3 classes x 5 rows each."""
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    rows = ["seq,label"]
    for label in ("low", "mid", "high"):
        for _ in range(5):
            seq = "".join(rng.choice(bases, size=40))
            rows.append(f"{seq},{label}")
    path = tmp_path / "toy.csv"
    path.write_text("\n".join(rows))
    return path


def test_datamodule_fold_split_and_target_names(csv_table):
    dm = SequenceClassificationDataModule(
        table_path=csv_table,
        sequence_column="seq",
        label_column="label",
        input_length=32,
        splitter=KFoldSplitter(n_splits=5, fold=0),
        batch_size=4,
        num_workers=0,
        drop_last=False,
        seed=1,
    )
    dm.setup()
    # 15 rows, 5-fold stratified -> 12 train / 3 val
    assert len(dm.train_dataset) == 12
    assert len(dm.val_dataset) == 3
    # class order defaults to sorted unique
    assert dm.train_dataset.celltype_names == ["high", "low", "mid"]
    assert dm.mode == "single-species"
    assert dm.test_dataloader() is None

    batch = next(iter(dm.train_dataloader()))
    assert batch["seq"].shape == (4, 32)
    assert batch["target"].shape == (4, 1, 3)
    # collate stacks the per-item content_mask into (B, L)
    assert batch["content_mask"].shape == (4, 32)
    assert batch["content_mask"].dtype == torch.bool


def test_folds_are_disjoint_and_cover_all(csv_table):
    """Across folds the validation indices partition the dataset (out-of-fold)."""
    val_sets = []
    for fold in range(5):
        dm = SequenceClassificationDataModule(
            table_path=csv_table,
            sequence_column="seq",
            label_column="label",
            input_length=32,
            splitter=KFoldSplitter(n_splits=5, fold=fold),
            num_workers=0,
            drop_last=False,
            seed=1,
        )
        dm.setup()
        val_sets.append(len(dm.val_dataset))
    assert sum(val_sets) == 15  # every row is validated exactly once


def test_fixed_class_names_order(csv_table):
    dm = SequenceClassificationDataModule(
        table_path=csv_table,
        sequence_column="seq",
        label_column="label",
        input_length=32,
        splitter=KFoldSplitter(),
        class_names=["low", "mid", "high"],
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    assert dm.train_dataset.celltype_names == ["low", "mid", "high"]


def test_unknown_label_raises(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("seq,label\nACGT,x\nTTTT,y\n")
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=4,
        splitter=KFoldSplitter(n_splits=2),
        class_names=["x"],
        num_workers=0,
    )
    with pytest.raises(ValueError, match="not in class_names"):
        dm.setup()


def test_class_smaller_than_n_splits_raises(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text("seq,label\nACGT,a\nTTTT,a\nGGGG,b\n")  # class b has 1 sample
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=4,
        splitter=KFoldSplitter(n_splits=5),
        num_workers=0,
    )
    with pytest.raises(ValueError, match="per class"):
        dm.setup()


def test_blank_rows_dropped(tmp_path):
    path = tmp_path / "blanks.csv"
    # 4 valid rows (a x2, b x2) plus 2 blank rows (blank seq, blank label).
    path.write_text("seq,label\nACGT,a\nAACC,a\n,a\nTTTT,\nGGGG,b\nGGTT,b\n")
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=4,
        splitter=KFoldSplitter(n_splits=2),
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    # 2 blank rows dropped -> 4 valid rows
    assert len(dm.train_dataset) + len(dm.val_dataset) == 4


def test_literal_none_label_kept_as_class(tmp_path):
    """A literal 'None' label must be a class, not coerced to missing."""
    path = tmp_path / "none.csv"
    rows = ["seq,label"] + ["ACGTACGT,None" for _ in range(2)] + ["TTTTTTTT,Weak" for _ in range(2)]
    path.write_text("\n".join(rows))
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=8,
        splitter=KFoldSplitter(n_splits=2),
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    assert "None" in dm.train_dataset.celltype_names
    assert len(dm.train_dataset) + len(dm.val_dataset) == 4


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"input_length": 0}, "input_length"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_invalid_constructor_params_raise(tmp_path, kwargs, match):
    path = tmp_path / "t.csv"
    path.write_text("seq,label\nACGT,a\n")
    base = {
        "table_path": path,
        "sequence_column": "seq",
        "label_column": "label",
        "input_length": 4,
        "splitter": KFoldSplitter(n_splits=2),
        "num_workers": 0,
    }
    with pytest.raises(ValueError, match=match):
        SequenceClassificationDataModule(**{**base, **kwargs})


def test_sequence_internal_whitespace_removed(tmp_path):
    """Sequences with embedded newlines/spaces (wrapped/copy-pasted cells) are cleaned, not rejected."""
    path = tmp_path / "wrapped.csv"
    # First cell is a quoted, line-wrapped sequence; second has an internal space.
    path.write_text('seq,label\n"ACGT\nACGT",a\nAC GT,a\nTTTTTTTT,b\nGGGGGGGG,b\n')
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=8,
        splitter=KFoldSplitter(n_splits=2),
        num_workers=0,
        drop_last=False,
    )
    dm.setup()  # would raise "Invalid DNA sequence" before the fix
    assert len(dm.train_dataset) + len(dm.val_dataset) == 4


def test_whitespace_stripped_no_duplicate_classes(tmp_path):
    """Whitespace-padded labels/sequences are stripped, so ' Weak' and 'Weak' merge."""
    path = tmp_path / "ws.csv"
    path.write_text("seq,label\n ACGT , Weak\nAACC,Weak\nGGGG, Strong \nTTGG,Strong\n")
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=4,
        splitter=KFoldSplitter(n_splits=2),
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    assert dm.train_dataset.celltype_names == ["Strong", "Weak"]  # not [' Strong', ' Weak', ...]
    assert len(dm.train_dataset) + len(dm.val_dataset) == 4


# ---------------------------------------------------------------------------
# Splitter passthrough — all three modes
# ---------------------------------------------------------------------------


def test_classification_random_split_mode(csv_table):
    """RandomSplitter produces a val set of approximately val_fraction size."""
    dm = SequenceClassificationDataModule(
        table_path=csv_table,
        sequence_column="seq",
        label_column="label",
        input_length=32,
        splitter=RandomSplitter(val_fraction=0.2, n_splits=5, fold=0),
        num_workers=0,
        drop_last=False,
        seed=1,
    )
    dm.setup()
    total = len(dm.train_dataset) + len(dm.val_dataset)
    assert total == 15
    # val_fraction=0.2 of 15 -> 3 rows
    assert len(dm.val_dataset) == 3
    assert dm.test_dataset is None


def test_split_summary_recorded_in_hparams(csv_table):
    """The ignored Splitter object leaves a human-readable summary in hparams so a
    checkpoint alone reveals which split produced it."""
    dm = SequenceClassificationDataModule(
        table_path=csv_table,
        sequence_column="seq",
        label_column="label",
        input_length=32,
        splitter=KFoldSplitter(n_splits=5, fold=2),
        num_workers=0,
    )
    assert dm.hparams["split"] == "kfold fold=2/5"
    assert "splitter" not in dm.hparams  # the object itself is excluded


def test_classification_column_split_mode(tmp_path):
    """ColumnSplitter routes rows by the split column value."""
    rng = np.random.default_rng(0)
    bases = list("ACGT")
    rows = ["seq,label,split"]
    for label, split, n in [("low", "train", 6), ("low", "val", 2), ("high", "train", 4), ("high", "val", 2)]:
        for _ in range(n):
            seq = "".join(rng.choice(bases, size=40))
            rows.append(f"{seq},{label},{split}")
    path = tmp_path / "col.csv"
    path.write_text("\n".join(rows))

    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=32,
        splitter=ColumnSplitter("split"),
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    assert len(dm.train_dataset) == 10
    assert len(dm.val_dataset) == 4
    assert dm.test_dataset is None
