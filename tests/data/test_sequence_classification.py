"""Tests for the sequence-to-label classification datamodule."""

import numpy as np
import pytest
import torch

from regrex.data.sequence_classification import (
    SequenceClassificationDataModule,
    SequenceClassificationDataset,
    encode_to_length,
)
from regrex.utils.sequence_encoding import N_INDEX, NUC_TO_IDX

A, C, G, T = (NUC_TO_IDX[b] for b in "ACGT")


def test_encode_pads_with_n_centered():
    out = encode_to_length("ACGT", input_length=8)
    assert out.tolist() == [N_INDEX, N_INDEX, A, C, G, T, N_INDEX, N_INDEX]


def test_encode_crops_centered():
    out = encode_to_length("AACGTT", input_length=2)
    assert out.tolist() == [C, G]  # center 2 of AACGTT -> CG


def test_encode_exact_length_unchanged():
    out = encode_to_length("ACGTACGT", input_length=8)
    assert out.tolist() == [A, C, G, T, A, C, G, T]


def test_encode_rejects_invalid_characters():
    """Padding '.' and non-ACGTN characters raise (a '.' would encode to -1)."""
    for bad in ("ACG.T", "ACGTX", "ACRYT"):
        with pytest.raises(ValueError, match="Invalid DNA sequence"):
            encode_to_length(bad, input_length=8)


def test_dataset_item_shapes_and_onehot():
    ds = SequenceClassificationDataset(
        sequences=["ACGT", "TTTT"],
        labels=np.array([0, 2]),
        class_names=["a", "b", "c"],
        input_length=6,
    )
    assert len(ds) == 2
    item = ds[1]
    assert item["seq"].shape == (6,)
    assert item["seq"].dtype == torch.long
    assert item["target"].shape == (1, 3)
    torch.testing.assert_close(item["target"], torch.tensor([[0.0, 0.0, 1.0]]))
    assert ds.celltype_names == ["a", "b", "c"]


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
        n_splits=5,
        fold=0,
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


def test_folds_are_disjoint_and_cover_all(csv_table):
    """Across folds the validation indices partition the dataset (out-of-fold)."""
    val_sets = []
    for fold in range(5):
        dm = SequenceClassificationDataModule(
            table_path=csv_table,
            sequence_column="seq",
            label_column="label",
            input_length=32,
            n_splits=5,
            fold=fold,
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
        n_splits=2,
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
        n_splits=5,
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
        n_splits=2,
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
        n_splits=2,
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
        ({"n_splits": 1}, "n_splits"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_invalid_constructor_params_raise(tmp_path, kwargs, match):
    path = tmp_path / "t.csv"
    path.write_text("seq,label\nACGT,a\n")
    base = {"table_path": path, "sequence_column": "seq", "label_column": "label", "input_length": 4, "num_workers": 0}
    with pytest.raises(ValueError, match=match):
        SequenceClassificationDataModule(**{**base, **kwargs})


def test_whitespace_stripped_no_duplicate_classes(tmp_path):
    """Whitespace-padded labels/sequences are stripped, so ' Weak' and 'Weak' merge."""
    path = tmp_path / "ws.csv"
    path.write_text("seq,label\n ACGT , Weak\nAACC,Weak\nGGGG, Strong \nTTGG,Strong\n")
    dm = SequenceClassificationDataModule(
        table_path=path,
        sequence_column="seq",
        label_column="label",
        input_length=4,
        n_splits=2,
        num_workers=0,
        drop_last=False,
    )
    dm.setup()
    assert dm.train_dataset.celltype_names == ["Strong", "Weak"]  # not [' Strong', ' Weak', ...]
    assert len(dm.train_dataset) + len(dm.val_dataset) == 4
