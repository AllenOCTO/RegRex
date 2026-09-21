#!/usr/bin/env python3
"""Add native Zarr tables to a dataset that still keeps its coords/specificity as Parquet sidecars.

The migration is explicit and non-destructive: it writes ``<species>/tables/<kind>`` inside the
store and registers it in the dataset table inventory. Parquet files, sequence/target arrays and
the dataset schema version are left untouched, and tables that are already native are skipped, so
an interrupted run can be repeated. After migration readers prefer the native table (a registered
table never falls back to the sidecar); eval caches are re-keyed once because the native digest
differs from the Parquet byte digest.

Usage:
    python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir --dry-run
    python scripts/migrate_dataset_tables.py --dataset /path/to/dataset_dir
    python scripts/migrate_dataset_tables.py --dataset gs://bucket/ds/data.zarr --species human
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from regrex.data.table_inventory import TABLE_KINDS
from regrex.data.table_migration import migrate_tables_to_native
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__, show_stats=False, level="INFO")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Migrate legacy Parquet sidecars of a RegRex dataset to native Zarr tables",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="The *.zarr store, or a dataset directory containing exactly one (local path or fsspec URL)",
    )
    parser.add_argument("--species", nargs="+", help="Species to migrate (default: all)")
    parser.add_argument("--kinds", nargs="+", choices=TABLE_KINDS, default=list(TABLE_KINDS), help="Tables to migrate")
    parser.add_argument(
        "--tables-dir",
        help="Directory of unregistered legacy sidecars (default: <dataset_dir>/tables). "
        "Registered sidecars are read from where the inventory says they live.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate every source table; write nothing")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the migration and log one line per species/table."""
    args = parse_args(argv)
    results = migrate_tables_to_native(
        args.dataset, species=args.species, kinds=args.kinds, tables_dir=args.tables_dir, dry_run=args.dry_run
    )
    for result in results:
        logger.info(
            "[%s] %-11s %-14s rows=%d  source=%s",
            result.species,
            result.kind,
            result.status,
            result.n_rows,
            result.source,
        )
    if args.dry_run:
        logger.info("Dry run: nothing was written.")


if __name__ == "__main__":
    main()
