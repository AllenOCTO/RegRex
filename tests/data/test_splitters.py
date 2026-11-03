"""Tests for the three concrete Splitter strategies.

All tests work on a tiny in-memory DataFrame or a raw numpy array — no CSV or
datamodule instantiation needed.  This is the payoff of moving validation and split
logic into self-contained dataclasses.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from regrex.data.preparation.splitters import (
    ColumnSplitter,
    KFoldSplitter,
    RandomSplitter,
    SplitIndices,
    split_assignments,
)

N = 50  # dataset size used across parametric tests


def _df(n: int = N, with_split_col: bool = False, split_values: list[str] | None = None) -> pd.DataFrame:
    rows = {"seq": [f"ACGT{i:04d}" for i in range(n)], "y": list(range(n))}
    if with_split_col:
        rows["split"] = split_values or (["train"] * (n // 2) + ["val"] * (n // 2))
    return pd.DataFrame(rows)


def _labels(n: int = N, n_classes: int = 2) -> np.ndarray:
    return np.array([i % n_classes for i in range(n)])


# ---------------------------------------------------------------------------
# KFoldSplitter
# ---------------------------------------------------------------------------


class TestKFoldSplitter:
    def test_default_construction(self) -> None:
        sp = KFoldSplitter()
        assert sp.n_splits == 5
        assert sp.fold == 0

    def test_n_splits_lt_2_raises(self) -> None:
        with pytest.raises(ValueError, match="n_splits"):
            KFoldSplitter(n_splits=1)

    def test_fold_out_of_bounds_raises(self) -> None:
        with pytest.raises(ValueError, match="fold"):
            KFoldSplitter(n_splits=5, fold=5)

    def test_split_sizes_plain(self) -> None:
        sp = KFoldSplitter(n_splits=5, fold=0)
        idx = sp.split(_df(), stratify_labels=None, seed=42)
        assert isinstance(idx, SplitIndices)
        assert len(idx.train) + len(idx.val) == N
        assert idx.test is None

    def test_split_disjoint(self) -> None:
        sp = KFoldSplitter(n_splits=5, fold=2)
        idx = sp.split(_df(), stratify_labels=None, seed=42)
        assert len(set(idx.train) & set(idx.val)) == 0

    def test_folds_partition_dataset(self) -> None:
        val_all = []
        for fold in range(5):
            idx = KFoldSplitter(n_splits=5, fold=fold).split(_df(), stratify_labels=None, seed=0)
            val_all.extend(idx.val.tolist())
        assert sorted(val_all) == list(range(N))  # every row validated exactly once

    def test_stratified_with_labels(self) -> None:
        labels = _labels(N, n_classes=4)
        sp = KFoldSplitter(n_splits=5, fold=0)
        idx = sp.split(_df(), stratify_labels=labels, seed=0)
        # Each class should be roughly equally represented in the val set
        val_class_counts = np.bincount(labels[idx.val], minlength=4)
        assert val_class_counts.min() >= 1

    def test_describe(self) -> None:
        assert KFoldSplitter(n_splits=5, fold=2).describe() == "kfold fold=2/5"

    def test_extra_columns_empty(self) -> None:
        assert KFoldSplitter().extra_columns() == []


# ---------------------------------------------------------------------------
# RandomSplitter
# ---------------------------------------------------------------------------


class TestRandomSplitter:
    def test_default_construction(self) -> None:
        sp = RandomSplitter()
        assert sp.val_fraction == 0.2

    def test_val_fraction_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="val_fraction"):
            RandomSplitter(val_fraction=1.5)

    def test_val_fraction_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="val_fraction"):
            RandomSplitter(val_fraction=0.0)

    def test_n_splits_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="n_splits"):
            RandomSplitter(n_splits=0)

    def test_fold_out_of_bounds_raises(self) -> None:
        with pytest.raises(ValueError, match="fold"):
            RandomSplitter(n_splits=3, fold=3)

    def test_n_splits_one_is_valid(self) -> None:
        sp = RandomSplitter(n_splits=1, fold=0)
        idx = sp.split(_df(), stratify_labels=None, seed=0)
        assert len(idx.val) > 0

    def test_val_size_matches_fraction(self) -> None:
        sp = RandomSplitter(val_fraction=0.2, n_splits=5, fold=0)
        idx = sp.split(_df(100), stratify_labels=None, seed=42)
        assert len(idx.val) == 20
        assert len(idx.train) == 80
        assert idx.test is None

    def test_different_folds_give_different_val_sets(self) -> None:
        fingerprints = {
            frozenset(RandomSplitter(n_splits=5, fold=f).split(_df(), stratify_labels=None, seed=0).val.tolist())
            for f in range(5)
        }
        assert len(fingerprints) >= 2  # at least two draws should differ

    def test_same_seed_is_reproducible(self) -> None:
        sp = RandomSplitter(n_splits=3, fold=1)
        idx_a = sp.split(_df(), stratify_labels=None, seed=7)
        idx_b = sp.split(_df(), stratify_labels=None, seed=7)
        np.testing.assert_array_equal(idx_a.val, idx_b.val)

    def test_stratified_with_labels(self) -> None:
        labels = _labels(N, n_classes=2)
        idx = RandomSplitter(val_fraction=0.2).split(_df(), stratify_labels=labels, seed=0)
        val_class_counts = np.bincount(labels[idx.val], minlength=2)
        # Stratified: both classes should appear in val
        assert val_class_counts.min() >= 1

    def test_describe(self) -> None:
        sp = RandomSplitter(val_fraction=0.25, n_splits=3, fold=1)
        assert sp.describe() == "random fold=1/3 val_fraction=0.25"

    def test_extra_columns_empty(self) -> None:
        assert RandomSplitter().extra_columns() == []


# ---------------------------------------------------------------------------
# ColumnSplitter
# ---------------------------------------------------------------------------


class TestColumnSplitter:
    def test_split_column_required(self) -> None:
        with pytest.raises(TypeError):
            ColumnSplitter()  # type: ignore[call-arg]

    def test_empty_split_column_raises(self) -> None:
        with pytest.raises(ValueError, match="split_column"):
            ColumnSplitter(split_column="")

    def test_basic_routing(self) -> None:
        df = _df(10, with_split_col=True, split_values=["train"] * 6 + ["val"] * 2 + ["test"] * 2)
        idx = ColumnSplitter(split_column="split").split(df, stratify_labels=None, seed=0)
        assert len(idx.train) == 6
        assert len(idx.val) == 2
        assert idx.test is not None and len(idx.test) == 2

    def test_no_test_group_gives_none(self) -> None:
        df = _df(8, with_split_col=True, split_values=["train"] * 5 + ["val"] * 3)
        idx = ColumnSplitter(split_column="split").split(df, stratify_labels=None, seed=0)
        assert idx.test is None

    def test_case_insensitive(self) -> None:
        df = _df(6, with_split_col=True, split_values=["TRAIN"] * 4 + ["Val"] * 2)
        idx = ColumnSplitter(split_column="split").split(df, stratify_labels=None, seed=0)
        assert len(idx.train) == 4
        assert len(idx.val) == 2

    def test_unknown_value_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        df = _df(8, with_split_col=True, split_values=["train"] * 4 + ["val"] * 2 + ["typo"] * 2)
        with caplog.at_level(logging.WARNING):
            idx = ColumnSplitter(split_column="split").split(df, stratify_labels=None, seed=0)
        assert "unrecognized" in caplog.text
        assert len(idx.train) + len(idx.val) == 6  # typo rows dropped

    def test_stratify_labels_ignored(self) -> None:
        df = _df(6, with_split_col=True, split_values=["train"] * 4 + ["val"] * 2)
        labels = _labels(6, n_classes=2)
        idx = ColumnSplitter(split_column="split").split(df, stratify_labels=labels, seed=0)
        assert len(idx.train) == 4  # labels don't change column routing

    def test_custom_split_labels(self) -> None:
        df = _df(6, with_split_col=True, split_values=["mouse"] * 4 + ["human"] * 2)
        idx = ColumnSplitter(split_column="split", split_labels=("mouse", "human", "other")).split(
            df, stratify_labels=None, seed=0
        )
        assert len(idx.train) == 4
        assert len(idx.val) == 2
        assert idx.test is None

    def test_extra_columns(self) -> None:
        assert ColumnSplitter(split_column="split").extra_columns() == ["split"]

    def test_describe(self) -> None:
        assert ColumnSplitter(split_column="fold").describe() == "column split_column='fold'"


class TestColumnSplitterStrict:
    """``strict=True`` matches values exactly and fails on unknown values instead of dropping rows."""

    def test_exact_match_keeps_every_row(self):
        df = pd.DataFrame({"split": ["train", "val", "test", "train"]})
        split = ColumnSplitter("split", strict=True).split(df, stratify_labels=None, seed=0)
        assert split.train.tolist() == [0, 3] and split.val.tolist() == [1] and split.test.tolist() == [2]

    def test_case_and_whitespace_are_not_normalized(self):
        df = pd.DataFrame({"split": ["train", "Val", "test"]})
        with pytest.raises(ValueError, match=r"row 1 has 'split' = 'Val', which is not one of"):
            ColumnSplitter("split", strict=True).split(df, stratify_labels=None, seed=0)

    def test_legacy_default_still_normalizes_and_warns(self, caplog):
        df = pd.DataFrame({"split": ["train", " Val", "test", "validation"]})
        with caplog.at_level(logging.WARNING):
            split = ColumnSplitter("split").split(df, stratify_labels=None, seed=0)
        assert split.val.tolist() == [1] and "unrecognized" in caplog.text

    def test_describe_marks_strict(self):
        assert ColumnSplitter("split", strict=True).describe() == "column split_column='split' strict"


class TestSplitAssignments:
    def test_full_coverage_in_source_order(self):
        split = SplitIndices(np.array([3, 0]), np.array([1]), np.array([2]))
        assert split_assignments(split, 4, label="t").tolist() == ["train", "val", "test", "train"]

    def test_missing_test_split_is_fine_when_rows_are_covered(self):
        split = SplitIndices(np.array([0, 2]), np.array([1]), None)
        assert split_assignments(split, 3, label="t").tolist() == ["train", "val", "train"]

    @pytest.mark.parametrize(
        ("split", "match"),
        [
            (SplitIndices(np.array([0, 1]), np.array([1]), None), r"row 1 is assigned to both 'train' and 'val'"),
            (SplitIndices(np.array([0]), np.array([1]), None), r"1 row\(s\) are in no split \(first: row 2\)"),
            (SplitIndices(np.array([0, 3]), np.array([1, 2]), None), r"outside \[0, 3\)"),
        ],
    )
    def test_overlap_gaps_and_bounds_fail(self, split, match):
        with pytest.raises(ValueError, match=match):
            split_assignments(split, 3, label="t")
