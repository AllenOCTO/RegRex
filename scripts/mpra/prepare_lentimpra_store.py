"""Write a prepared lentiMPRA CSV to a persistent dataset store that ``regrex.Data`` opens.

Takes the CSV written by ``scripts/mpra/prepare_lentimpra.py`` (281 bp constructs with ``seq``,
``mean_value``, ``split`` and ``fold`` columns) and writes a new Zarr store. Constructs, row order
and splits are kept as supplied; see ``regrex.data.preparation.mpra_preparation.prepare_mpra_store`` and
``docs/guides/data-preparation/tables.md``.

Example:
    uv run python scripts/mpra/prepare_lentimpra_store.py \\
        --table data/lentimpra/HepG2_train.csv --out data/lentimpra/HepG2.zarr
"""

import argparse
from pathlib import Path

from regrex.data.preparation.mpra_preparation import (
    LENTIMPRA_CONSTRUCT_LENGTH,
    LENTIMPRA_TEST_FOLDS,
    LENTIMPRA_VAL_FOLDS,
    prepare_mpra_store,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True, help="Prepared CSV, one construct per row")
    parser.add_argument("--out", type=Path, required=True, help="New store path (must not exist), e.g. HepG2.zarr")
    parser.add_argument("--species", default="Homo_sapiens", help="Species group name (default: Homo_sapiens)")
    parser.add_argument("--sequence-column", default="seq")
    parser.add_argument("--target-column", default="mean_value")
    parser.add_argument("--split-column", default="split")
    folds = parser.add_mutually_exclusive_group()
    folds.add_argument("--fold-column", default="fold", help="Source fold column checked against the mapping")
    folds.add_argument("--no-fold", action="store_true", help="The table has no fold column")
    parser.add_argument("--test-fold", type=int, nargs="+", default=list(LENTIMPRA_TEST_FOLDS))
    parser.add_argument("--val-fold", type=int, nargs="+", default=list(LENTIMPRA_VAL_FOLDS))
    parser.add_argument("--id-column", default=None, help="Unique construct IDs (default: generated row IDs)")
    parser.add_argument("--construct-length", type=int, default=LENTIMPRA_CONSTRUCT_LENGTH)
    args = parser.parse_args()

    prepare_mpra_store(
        args.table,
        args.out,
        species=args.species,
        sequence_column=args.sequence_column,
        target_column=args.target_column,
        split_column=args.split_column,
        fold_column=None if args.no_fold else args.fold_column,
        test_folds=args.test_fold,
        val_folds=args.val_fold,
        id_column=args.id_column,
        construct_length=args.construct_length,
    )


if __name__ == "__main__":
    main()
