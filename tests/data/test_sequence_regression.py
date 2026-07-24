"""Tests for RegressionSequenceData and SequenceRegressionDataModule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from regrex.data.regression_sequence_data import RegressionSequenceData
from regrex.data.sequence_regression import SequenceRegressionDataModule

SEQ = "ACGTACGT"  # 8 bp


# --------------------------------------------------------------------------- #
# RegressionSequenceData
# --------------------------------------------------------------------------- #
def test_single_target_shape_and_values():
    data = RegressionSequenceData([SEQ, SEQ], targets=[1.5, 2.5], target_names=["y"], input_length=8)
    assert data.num_targets == 1
    assert data.celltype_names == ["y"]
    t = data.regression_targets()
    assert t.shape == (2, 1, 1)
    torch.testing.assert_close(t[:, 0, 0], torch.tensor([1.5, 2.5]))


def test_multi_target_shape():
    data = RegressionSequenceData(
        [SEQ, SEQ, SEQ],
        targets=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        target_names=["a", "b"],
        input_length=8,
    )
    assert data.num_targets == 2
    assert data.celltype_names == ["a", "b"]
    assert data.regression_targets().shape == (3, 1, 2)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        RegressionSequenceData([SEQ], targets=[1.0, 2.0], target_names=["y"], input_length=8)


def test_target_dim_mismatch_raises():
    with pytest.raises(ValueError, match="target_names"):
        RegressionSequenceData(
            [SEQ, SEQ], targets=np.array([[1.0, 2.0], [3.0, 4.0]]), target_names=["y"], input_length=8
        )


def test_getitem_preserves_targets():
    data = RegressionSequenceData([SEQ, SEQ, SEQ], targets=[1.0, 2.0, 3.0], target_names=["y"], input_length=8)
    sub = data[[0, 2]]
    assert isinstance(sub, RegressionSequenceData)
    assert len(sub) == 2
    torch.testing.assert_close(sub.regression_targets()[:, 0, 0], torch.tensor([1.0, 3.0]))


# --------------------------------------------------------------------------- #
# SequenceRegressionDataModule
# --------------------------------------------------------------------------- #
def _write(tmp_path, rows) -> str:
    path = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _make_dm(tmp_path, rows, **kwargs) -> SequenceRegressionDataModule:
    return SequenceRegressionDataModule(
        _write(tmp_path, rows),
        sequence_column="seq",
        target_columns=kwargs.pop("target_columns", ["y"]),
        input_length=8,
        batch_size=kwargs.pop("batch_size", 2),
        **kwargs,
    )


def test_split_column_sizes_and_batch(tmp_path):
    rows = (
        [{"seq": SEQ, "y": 1.0, "split": "train"}] * 5
        + [{"seq": SEQ, "y": 2.0, "split": "val"}] * 2
        + [{"seq": SEQ, "y": 3.0, "split": "test"}] * 3
    )
    dm = _make_dm(tmp_path, rows, split_mode="column", split_column="split")
    dm.setup()
    assert len(dm.train_dataset) == 5
    assert len(dm.val_dataset) == 2
    assert len(dm.test_dataset) == 3
    assert dm.train_dataset.celltype_names == ["y"]
    batch = next(iter(dm.train_dataloader()))
    assert batch["seq"].shape == (2, 8)
    assert batch["target"].shape == (2, 1, 1)
    assert batch["content_mask"].shape == (2, 8)
    assert batch["content_mask"].dtype == torch.bool
    assert batch["content_mask"].all()  # fixed-length 8 bp seqs == input_length -> no padding


def test_target_values_round_trip(tmp_path):
    # A non-empty train split is required (the base fails fast on an empty train split);
    # the test-split rows come first so their target order is unambiguous.
    rows = [
        {"seq": SEQ, "y": 0.25, "split": "test"},
        {"seq": SEQ, "y": -0.75, "split": "test"},
    ] + [{"seq": SEQ, "y": 1.0, "split": "train"}] * 2
    dm = _make_dm(tmp_path, rows, split_mode="column", split_column="split")
    dm.setup()
    targets = dm.test_dataset._targets  # (N, 1, 1)
    torch.testing.assert_close(targets[:, 0, 0], torch.tensor([0.25, -0.75]))


def test_kfold_without_split_column(tmp_path):
    rows = [{"seq": SEQ, "y": float(i)} for i in range(10)]
    dm = _make_dm(tmp_path, rows, n_splits=5, fold=0)
    dm.setup()
    assert len(dm.train_dataset) == 8
    assert len(dm.val_dataset) == 2
    assert dm.test_dataset is None  # K-fold has no test split


def test_multi_target_columns(tmp_path):
    rows = [{"seq": SEQ, "a": 1.0, "b": 2.0, "split": "train"}] * 4
    dm = _make_dm(tmp_path, rows, target_columns=["a", "b"], split_mode="column", split_column="split")
    dm.setup()
    assert dm.train_dataset.celltype_names == ["a", "b"]
    assert next(iter(dm.train_dataloader()))["target"].shape == (2, 1, 2)


def test_string_target_column_normalized(tmp_path):
    rows = [{"seq": SEQ, "y": 1.0, "split": "train"}] * 3
    dm = _make_dm(tmp_path, rows, target_columns="y", split_mode="column", split_column="split")
    assert dm.target_columns == ["y"]
    dm.setup()
    assert dm.train_dataset.celltype_names == ["y"]


def test_non_numeric_target_raises(tmp_path):
    rows = [{"seq": SEQ, "y": "high", "split": "train"}] * 3
    dm = _make_dm(tmp_path, rows, split_mode="column", split_column="split")
    with pytest.raises(ValueError, match="numeric"):
        dm.setup()


def test_non_finite_target_raises(tmp_path):
    rows = [{"seq": SEQ, "y": 1.0, "split": "train"}, {"seq": SEQ, "y": "nan", "split": "train"}]
    dm = _make_dm(tmp_path, rows, split_column="split", split_mode="column")
    with pytest.raises(ValueError, match="non-finite"):
        dm.setup()


# ---------------------------------------------------------------------------
# split_mode passthrough
# ---------------------------------------------------------------------------


def test_regression_random_split_mode(tmp_path):
    """split_mode='random' produces val set ≈ val_fraction and no test split."""
    n = 50
    rows = [{"seq": SEQ, "y": float(i)} for i in range(n)]
    dm = _make_dm(tmp_path, rows, split_mode="random", val_fraction=0.2, n_splits=5, fold=0)
    dm.setup()
    assert len(dm.val_dataset) == 10  # 20 % of 50
    assert len(dm.train_dataset) == 40
    assert dm.test_dataset is None


def test_regression_column_split_mode(tmp_path):
    """split_mode='column' with explicit split_column works end-to-end."""
    rows = (
        [{"seq": SEQ, "y": 1.0, "split": "train"}] * 6
        + [{"seq": SEQ, "y": 2.0, "split": "val"}] * 2
        + [{"seq": SEQ, "y": 3.0, "split": "test"}] * 2
    )
    dm = _make_dm(tmp_path, rows, split_mode="column", split_column="split")
    dm.setup()
    assert len(dm.train_dataset) == 6
    assert len(dm.val_dataset) == 2
    assert len(dm.test_dataset) == 2
