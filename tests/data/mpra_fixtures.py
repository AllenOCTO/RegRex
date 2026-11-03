"""Synthetic prepared lentiMPRA tables for tests.

The table mirrors the CSV written by ``scripts/mpra/prepare_lentimpra.py``: distinct random
constructs, a scalar ``mean_value`` with negative and positive activities, the source ``fold``
and the ``split`` the lentiMPRA mapping assigns to it (fold 10 test, fold 1 val, others train).
It proves preparation mechanics, not assay behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.preparation.mpra_preparation import (
    LENTIMPRA_CONSTRUCT_LENGTH,
    LENTIMPRA_TEST_FOLDS,
    LENTIMPRA_VAL_FOLDS,
)

TRAIN_FOLDS = (2, 3, 4)


def lentimpra_table(
    *,
    n_train: int = 6,
    n_val: int = 2,
    n_test: int = 2,
    construct_length: int = LENTIMPRA_CONSTRUCT_LENGTH,
    seed: int = 0,
) -> pd.DataFrame:
    """A deterministic table with ``n_train``/``n_val``/``n_test`` rows, interleaved by split."""
    rng = np.random.default_rng(seed)
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    order = rng.permutation(len(splits))
    split = [splits[i] for i in order]
    fold_of = {"val": LENTIMPRA_VAL_FOLDS[0], "test": LENTIMPRA_TEST_FOLDS[0]}
    fold = [fold_of.get(name, TRAIN_FOLDS[i % len(TRAIN_FOLDS)]) for i, name in enumerate(split)]
    constructs: list[str] = []
    while len(constructs) < len(split):
        candidate = "".join(rng.choice(list("ACGT"), construct_length))
        if candidate not in constructs:
            constructs.append(candidate)
    mean_value = np.round(rng.normal(0.0, 2.0, len(split)), 4)
    mean_value[0] = -abs(mean_value[0]) - 0.5
    return pd.DataFrame({"seq": constructs, "mean_value": mean_value, "fold": fold, "split": split})


def write_lentimpra_table(path: str | Path, **kwargs: int) -> pd.DataFrame:
    """Write :func:`lentimpra_table` as a CSV at ``path`` and return the frame."""
    table = lentimpra_table(**kwargs)
    table.to_csv(path, index=False)
    return table
