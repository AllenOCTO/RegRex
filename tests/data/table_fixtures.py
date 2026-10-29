"""A hand-specified supervised table and the values every consumer must produce from it.

The expectations below were written by hand from the documented ``configured`` policy (whitespace
removal, edge-trimmed targets, blank-row drop, centre crop/pad to ``INPUT_LENGTH`` with ``N`` fill,
tolerant split matching, exclusion of rows no split claims) and the centre geometry rules
(``start = (source - target) // 2`` for a crop; the extra fill position of an odd pad is on the
right). They are not derived from any RegRex code, so two consumers agreeing with them is evidence
and two consumers agreeing with each other is not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.preparation.splitters import SplitIndices, Splitter

INPUT_LENGTH = 10
SPECIES = "Homo_sapiens"

#: construct_id, dna as written, activity as written, partition as written, note
ROWS = [
    ("c0", "ACGTACGTAC", "1.5", "train", "exact length"),
    ("c1", "AC NGT", "-0.5", "Train ", "whitespace removed; 5 bp padded 2 left / 3 right; biological N"),
    ("c2", "ACGTACGTACGTAC", " 2.0", "val", "14 bp cropped to [2, 12)"),
    ("c3", "", "0.0", "train", "blank sequence: dropped"),
    ("c4", "acgt", "0.25", "test", "lowercase; 4 bp padded 3 / 3"),
    ("c5", "BAD!", "9.0", "excluded", "invalid DNA, but no split claims it: excluded, never validated"),
    ("c6", "ACGTACGTAC", "not-numeric", "excluded", "invalid target, but excluded before validation"),
    ("c7", "TTTTGGGG", "-1.0", "val", "8 bp padded 1 / 1"),
]
COLUMNS = ["construct_id", "dna", "activity", "partition", "note"]

#: Source rows kept by configured preparation, in source order.
RETAINED_SOURCE_ROWS = [0, 1, 2, 4, 7]
DROPPED = {"blank_sequence_or_target": 1, "unassigned_split": 2}

#: Stored sequences of the retained rows (``N`` is fill or a biological N; the mask tells).
STORED_SEQUENCES = ["ACGTACGTAC", "NNACNGTNNN", "GTACGTACGT", "NNNACGTNNN", "NTTTTGGGGN"]
#: ``^`` content, ``.`` fill.
CONTENT = ["^^^^^^^^^^", "..^^^^^...", "^^^^^^^^^^", "...^^^^...", ".^^^^^^^^."]
PADS = [(0, 0), (2, 3), (0, 0), (3, 3), (1, 1)]
TARGETS = [1.5, -0.5, 2.0, 0.25, -1.0]
IDS = ["c0", "c1", "c2", "c4", "c7"]
SPLITS = ["train", "train", "val", "test", "val"]
SPLIT_SOURCE = ["train", "Train ", "val", "test", "val"]
#: Retained-row positions per split (source order within each split).
MEMBERSHIP = {"train": [0, 1], "val": [2, 4], "test": [3]}

#: Strict-compatible rows only: the exact-length, canonical rows of the same table.
STRICT_ROWS = [
    ROWS[0],
    ("c8", "GGGGCCCCNA", "3.0", "val", "biological N kept as content"),
    ("c9", "TTTTAAAACC", "4.0", "test", ""),
]


def write_table(path: Path, rows=ROWS) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame.to_csv(path, sep="\t", index=False)
    return frame


def masks() -> np.ndarray:
    return np.array([[c == "^" for c in row] for row in CONTENT], dtype=bool)


class ReorderingSplitter(Splitter):
    """A custom strategy over the cleaned frame: train = last then first row, val = third row, rest unused.

    It reads no column, so ``extra_columns()`` is empty; it returns indices in a deliberate
    non-sorted order that per-split datasets must keep. On the fixture table the cleaned frame
    holds source rows ``[0, 1, 2, 4, 5, 6, 7]``, so train is source rows ``[7, 0]``, val is ``[2]``
    and source rows ``1, 4, 5, 6`` are excluded (``5`` and ``6`` hold invalid values).
    """

    def split(self, df: pd.DataFrame, *, stratify_labels: np.ndarray | None, seed: int) -> SplitIndices:
        return SplitIndices(np.array([len(df) - 1, 0]), np.array([2]), None)

    def describe(self) -> str:
        return "reordering"


REORDERED_TRAIN_SOURCE_ROWS = [7, 0]
REORDERED_RETAINED_SOURCE_ROWS = [0, 2, 7]
REORDERED_STORED_SEQUENCES = [STORED_SEQUENCES[0], STORED_SEQUENCES[2], STORED_SEQUENCES[4]]
