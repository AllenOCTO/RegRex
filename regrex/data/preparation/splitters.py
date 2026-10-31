"""Pluggable split strategies for :class:`~regrex.data.loading.sequence_table.SequenceTableDataModule`.

Each strategy is a ``@dataclass`` that validates its own parameters in ``__post_init__``
and implements :class:`Splitter`.  Pass an instance as the ``splitter`` argument to the
datamodule — the module has no split-specific parameters of its own.

Adding a new strategy: one new :class:`Splitter` subclass + one config preset.
No edits to the datamodule are needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple, NoReturn

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(exc_type: type[Exception], message: str) -> NoReturn:
    logger.error(message)
    raise exc_type(message)


class SplitIndices(NamedTuple):
    """Row indices produced by :meth:`Splitter.split`.

    Attributes:
        train: Integer row indices for the training split.
        val: Integer row indices for the validation split.
        test: Integer row indices for the test split, or ``None`` when the strategy
            defines no test split (``KFoldSplitter`` and ``RandomSplitter``).
    """

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray | None


class Splitter(ABC):
    """Strategy that maps a loaded ``DataFrame`` to train/val/test row indices.

    Subclass and implement :meth:`split`.  All concrete splitters are ``@dataclass``\\s
    that validate their own parameters in ``__post_init__``, so misconfiguration is
    caught at construction time (i.e. at Hydra ``instantiate`` time, before any data is
    touched).  Illegal parameter combinations are structurally impossible rather than
    detected by cross-parameter guards.
    """

    @abstractmethod
    def split(self, df: pd.DataFrame, *, stratify_labels: np.ndarray | None, seed: int) -> SplitIndices:
        """Return row indices for train/val/test splits.

        Contract for every strategy, built in or custom: read ``df`` only (never mutate it or
        the labels), be deterministic for ``seed``, and return 1-D integer arrays of distinct row
        positions in ``[0, len(df))`` with no row in two splits. The order within an array is the
        order a per-split dataset serves. A row in no array is left out by the configured
        preparation and rejected by strict export. Returned membership is validated by
        :func:`split_assignments`; the strategy need not re-validate it.

        Args:
            df: The full (already-cleaned) table.  Strategies read only the columns
                returned by :meth:`extra_columns` from it.
            stratify_labels: Integer class labels of the rows (classification);
                ``None`` for regression.  Strategies that do not stratify ignore this
                argument.
            seed: Global random seed forwarded from the datamodule.
        """

    def extra_columns(self) -> list[str]:
        """Table columns needed beyond the sequence and target columns.

        The shared table preparation requires these columns to be present.  Default:
        empty (kfold and random need no extra columns).
        """
        return []

    def describe(self) -> str:
        """One-line label used in ``setup()`` log messages and error text."""
        return type(self).__name__


@dataclass
class KFoldSplitter(Splitter):
    """Stratified (classification) or plain (regression) K-fold cross-validation.

    Fold ``fold`` is held out as validation; the remaining ``n_splits - 1`` folds train.
    Across all ``n_splits`` folds, the validation sets partition the dataset exactly once
    (no overlap, full coverage) — suitable for out-of-fold prediction.
    """

    n_splits: int = 5
    fold: int = 0

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            msg = f"KFoldSplitter: n_splits must be >= 2, got {self.n_splits}"
            logger.error(msg)
            raise ValueError(msg)
        if not 0 <= self.fold < self.n_splits:
            msg = f"KFoldSplitter: fold must be in [0, {self.n_splits}), got {self.fold}"
            logger.error(msg)
            raise ValueError(msg)

    def split(self, df: pd.DataFrame, *, stratify_labels: np.ndarray | None, seed: int) -> SplitIndices:
        X = np.zeros(len(df))
        if stratify_labels is not None:
            sk: StratifiedKFold | KFold = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=seed)
            splits = list(sk.split(X, stratify_labels))
        else:
            sk = KFold(n_splits=self.n_splits, shuffle=True, random_state=seed)
            splits = list(sk.split(X))
        train_idx, val_idx = splits[self.fold]
        return SplitIndices(train_idx, val_idx, None)

    def describe(self) -> str:
        return f"kfold fold={self.fold}/{self.n_splits}"


@dataclass
class RandomSplitter(Splitter):
    """N independent random train/val draws of fixed fractional size.

    Each of the ``n_splits`` draws is a fresh stratified (classification) or plain
    (regression) random split; ``fold`` selects which draw to use.

    Unlike :class:`KFoldSplitter`, draws are **independent** and the validation sets
    are **not disjoint** across folds — do not pool validation predictions across folds
    as out-of-fold coverage.  Use this strategy to average multiple random 80/20 splits
    and estimate variance without the exhaustive-coverage constraint of K-fold.
    """

    val_fraction: float = 0.2
    n_splits: int = 5
    fold: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.val_fraction < 1.0):
            msg = f"RandomSplitter: val_fraction must be in (0, 1), got {self.val_fraction}"
            logger.error(msg)
            raise ValueError(msg)
        if self.n_splits < 1:
            msg = f"RandomSplitter: n_splits must be >= 1, got {self.n_splits}"
            logger.error(msg)
            raise ValueError(msg)
        if not 0 <= self.fold < self.n_splits:
            msg = f"RandomSplitter: fold must be in [0, {self.n_splits}), got {self.fold}"
            logger.error(msg)
            raise ValueError(msg)

    def split(self, df: pd.DataFrame, *, stratify_labels: np.ndarray | None, seed: int) -> SplitIndices:
        X = np.zeros(len(df))
        if stratify_labels is not None:
            ss: StratifiedShuffleSplit | ShuffleSplit = StratifiedShuffleSplit(
                n_splits=self.n_splits, test_size=self.val_fraction, random_state=seed
            )
            splits = list(ss.split(X, stratify_labels))
        else:
            ss = ShuffleSplit(n_splits=self.n_splits, test_size=self.val_fraction, random_state=seed)
            splits = list(ss.split(X))
        train_idx, val_idx = splits[self.fold]
        return SplitIndices(train_idx, val_idx, None)

    def describe(self) -> str:
        return f"random fold={self.fold}/{self.n_splits} val_fraction={self.val_fraction}"


@dataclass
class ColumnSplitter(Splitter):
    """Assign rows to train/val/test by string values in a CSV column.

    Suitable for any pre-defined split: MPRA cross-validation folds mapped to
    train/val/test labels, species-stratified holdout (mouse rows → ``"train"``, human
    rows → ``"val"``), or temporally-ordered splits.

    ``split_column`` is a required field — constructing ``ColumnSplitter`` without it
    is a ``TypeError``, so the "split_column set but wrong mode" footgun from the
    flat-params API is structurally impossible.

    By default values are matched after trimming whitespace and ignoring case, and rows
    whose value matches no label are dropped from every split with a warning (the
    in-memory datamodules' behavior). ``strict=True`` matches values exactly and fails on
    the first unknown value, so a stored split keeps every row and its literal label.
    """

    split_column: str
    split_labels: tuple[str, str, str] = ("train", "val", "test")
    strict: bool = False

    def __post_init__(self) -> None:
        if not self.split_column:
            msg = "ColumnSplitter: split_column must be a non-empty string"
            logger.error(msg)
            raise ValueError(msg)

    def extra_columns(self) -> list[str]:
        return [self.split_column]

    def split(self, df: pd.DataFrame, *, stratify_labels: np.ndarray | None, seed: int) -> SplitIndices:
        raw = df[self.split_column].astype(str)
        if self.strict:
            col, labels = raw, tuple(self.split_labels)
        else:
            col, labels = raw.str.strip().str.lower(), tuple(s.lower() for s in self.split_labels)
        train_label, val_label, test_label = labels
        train_idx = np.where(col.values == train_label)[0]
        val_idx = np.where(col.values == val_label)[0]
        test_idx = np.where(col.values == test_label)[0]
        matched = len(train_idx) + len(val_idx) + len(test_idx)
        if matched < len(df):
            unknown = sorted(set(col.unique()) - set(labels))
            unknown_preview = unknown[:10]
            if self.strict:
                bad = np.flatnonzero(~col.isin(labels).to_numpy())
                msg = (
                    f"ColumnSplitter(strict=True): row {int(bad[0])} has {self.split_column!r} = "
                    f"{raw.iloc[int(bad[0])]!r}, which is not one of {list(labels)} "
                    f"({len(bad)} row(s); unknown values: {unknown_preview}). Values are matched exactly "
                    "and never dropped; fix the table or declare the labels it uses."
                )
                logger.error(msg)
                raise ValueError(msg)
            logger.warning(
                "%d row(s) had an unrecognized %r value and were dropped from all splits. "
                "Unknown values (showing %d/%d): %s",
                len(df) - matched,
                self.split_column,
                len(unknown_preview),
                len(unknown),
                unknown_preview,
            )
        return SplitIndices(train_idx, val_idx, test_idx if len(test_idx) else None)

    def describe(self) -> str:
        return f"column split_column={self.split_column!r}" + (" strict" if self.strict else "")


def split_assignments(split: SplitIndices, n_rows: int, *, label: str, allow_unassigned: bool = False) -> np.ndarray:
    """Per-row ``train``/``val``/``test`` assignments in source order from a strategy's indices.

    Verifies that every index is in ``[0, n_rows)`` and that no row is assigned twice. By default
    every row must be assigned, so a stored split keeps each source row exactly once; with
    ``allow_unassigned`` a row no split claims (a tolerant :class:`ColumnSplitter` drops unknown
    values) is returned as ``""`` for the caller to report and exclude.

    Returns:
        A ``str`` object array of shape ``(n_rows,)``.

    Raises:
        ValueError: An index is out of bounds, a row appears in two splits, or (unless
            ``allow_unassigned``) a row is unassigned.
    """
    assignments = np.full(n_rows, "", dtype=object)
    for name, indices in (("train", split.train), ("val", split.val), ("test", split.test)):
        if indices is None:
            continue
        rows = np.asarray(indices)
        if rows.ndim != 1:
            msg = f"{label}: {name} indices must be a 1-D array of row positions; got shape {rows.shape}."
            logger.error(msg)
            raise ValueError(msg)
        if rows.dtype.kind not in "iu":
            msg = (
                f"{label}: {name} indices must be integer row positions; got dtype {rows.dtype}. Boolean masks "
                "and fractional positions are not row indices."
            )
            logger.error(msg)
            raise ValueError(msg)
        rows = rows.astype(np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= n_rows):
            msg = f"{label}: {name} indices fall outside [0, {n_rows}): range [{rows.min()}, {rows.max()}]."
            logger.error(msg)
            raise ValueError(msg)
        repeated = rows[pd.Index(rows).duplicated()]
        if repeated.size:
            msg = f"{label}: row {int(repeated[0])} appears more than once in {name!r}."
            logger.error(msg)
            raise ValueError(msg)
        taken = rows[assignments[rows] != ""]
        if taken.size:
            msg = f"{label}: row {int(taken[0])} is assigned to both {assignments[taken[0]]!r} and {name!r}."
            logger.error(msg)
            raise ValueError(msg)
        assignments[rows] = name
    unassigned = np.flatnonzero(assignments == "")
    if unassigned.size and not allow_unassigned:
        msg = (
            f"{label}: {unassigned.size} row(s) are in no split (first: row {int(unassigned[0])}); a stored "
            "split must assign every row."
        )
        logger.error(msg)
        raise ValueError(msg)
    return assignments


def check_stratified_folds(labels: npt.NDArray[np.int64], num_classes: int, splitter: Splitter, *, label: str) -> None:
    """Reject a stratified K-fold split that some class is too small to fill.

    Raises:
        ValueError: ``splitter`` is a :class:`~regrex.data.preparation.splitters.KFoldSplitter` and the smallest
            class has fewer samples than ``n_splits``.
    """
    if not isinstance(splitter, KFoldSplitter):
        return
    min_count = int(np.bincount(labels, minlength=num_classes).min()) if num_classes else 0
    if min_count < splitter.n_splits:
        _fail(
            ValueError,
            f"{label}: smallest class has {min_count} samples < n_splits={splitter.n_splits}; "
            "stratified K-fold needs at least n_splits samples per class.",
        )
