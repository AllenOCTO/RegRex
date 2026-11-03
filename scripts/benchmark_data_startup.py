#!/usr/bin/env python3
"""Opt-in, read-only startup measurements against an existing RegRex store.

No dataset construction, training, workers, persistent cache, or timing thresholds.
Run from the repository environment; use --help for scenarios and prerequisites.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import TYPE_CHECKING
from unittest.mock import patch

import zarr

from regrex.api.data import Data
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage import annotation_storage, annotations, dataset_store, sequence_integrity, validation
from regrex.training.composition import training_data
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import xarray as xr

logger = setup_logger(__name__)
SCENARIOS = ("independent_train_val", "shared_setup_train", "positional_preview", "training_data_projection")


@dataclass
class Counters:
    """Calls count attempts; loads/hash rows count successful returns only."""

    stored_sequence_hash_calls: int = 0
    stored_sequence_hash_rows: int = 0
    stored_sequence_hash_batches: int = 0
    stored_sequence_hash_peak_batch_rows: int = 0
    read_annotation_calls: int = 0
    read_annotation_loads: int = 0
    annotation_digest_calls: int = 0
    annotation_schema_calls: int = 0
    check_store_alignment_calls: int = 0
    alignment_id_rows: int = 0
    projection_calls: int = 0
    projection_rows: int = 0
    projection_values: int = 0
    root_metadata_opens: int = 0
    layout_species_visits: int = 0
    array_metadata_visits: int = 0
    annotation_presence_checks: int = 0
    file_fingerprint_calls: int = 0
    file_fingerprint_seconds: float = 0


@contextmanager
def _count_work() -> Iterator[Counters]:
    """Wrap real calls without retaining arrays or adding reads; restore even on failure."""
    counts = Counters()
    hash_sequences = sequence_integrity._iter_stored_sequence_hashes
    read_annotation = annotation_storage._read_annotation
    digest = annotations.annotation_digest
    validate_schema = annotations.validate
    align_store = annotation_storage.check_store_alignment
    align_ids = annotations.check_alignment
    project = annotation_storage._read_partition_column
    open_group = zarr.open_group
    group_keys = zarr.Group.group_keys
    arrays = zarr.Group.arrays
    require_present = annotation_storage.require_present
    alignment_depth = 0
    fingerprint = validation._file_fingerprint

    def fingerprinted(root: zarr.Group) -> str | None:
        counts.file_fingerprint_calls += 1
        started = perf_counter()
        try:
            return fingerprint(root)
        finally:
            counts.file_fingerprint_seconds += perf_counter() - started

    def opened(*args: object, **kwargs: object) -> zarr.Group:
        result = open_group(*args, **kwargs)
        if not result.path:
            counts.root_metadata_opens += 1
        return result

    def groups(group: zarr.Group) -> Iterator[str]:
        for name in group_keys(group):
            if not group.path:
                counts.layout_species_visits += 1
            yield name

    def array_entries(group: zarr.Group) -> Iterator[tuple[str, zarr.Array]]:
        for name, array in arrays(group):
            counts.array_metadata_visits += 1
            yield name, array

    def present(root: zarr.Group, entry: dataset_store.AnnotationEntry) -> zarr.Group:
        counts.annotation_presence_checks += 1
        return require_present(root, entry)

    def hashed(group: zarr.Group, *, label: str) -> Iterator[tuple[int, np.ndarray]]:
        counts.stored_sequence_hash_calls += 1
        for start, hashes in hash_sequences(group, label=label):
            counts.stored_sequence_hash_rows += len(hashes)
            counts.stored_sequence_hash_batches += 1
            counts.stored_sequence_hash_peak_batch_rows = max(counts.stored_sequence_hash_peak_batch_rows, len(hashes))
            yield start, hashes

    def loaded(
        store: object, group: str, axis: annotations.AnnotationAxis, *, label: str, schema_verified: bool = False
    ) -> xr.Dataset:
        counts.read_annotation_calls += 1
        result = read_annotation(store, group, axis, label=label, schema_verified=schema_verified)
        counts.read_annotation_loads += 1
        return result

    def digested(ds: xr.Dataset, axis: annotations.AnnotationAxis) -> annotations.AnnotationDigest:
        counts.annotation_digest_calls += 1
        return digest(ds, axis)

    def schema_checked(ds: xr.Dataset, axis: annotations.AnnotationAxis, *, label: str) -> xr.Dataset:
        counts.annotation_schema_calls += 1
        return validate_schema(ds, axis, label=label)

    def aligned(ds: xr.Dataset, axis: annotations.AnnotationAxis, group: zarr.Group, *, label: str) -> None:
        nonlocal alignment_depth
        counts.check_store_alignment_calls += 1
        alignment_depth += 1
        try:
            align_store(ds, axis, group, label=label)
        finally:
            alignment_depth -= 1

    def ids_checked(ds: xr.Dataset, axis: annotations.AnnotationAxis, expected_ids: np.ndarray, *, label: str) -> None:
        # These IDs were already read by check_store_alignment; do not read group['id'] again.
        if alignment_depth and axis.name == "sequences":
            counts.alignment_id_rows += len(expected_ids)
        align_ids(ds, axis, expected_ids, label=label)

    def projected(*args: object, **kwargs: object) -> pd.Series:
        counts.projection_calls += 1
        result = project(*args, **kwargs)
        counts.projection_rows += len(result)
        counts.projection_values += result.size
        return result

    with (
        patch.object(zarr, "open_group", opened),
        patch.object(zarr.Group, "group_keys", groups),
        patch.object(zarr.Group, "arrays", array_entries),
        patch.object(annotation_storage, "require_present", present),
        patch.object(sequence_integrity, "_iter_stored_sequence_hashes", hashed),
        patch.object(annotation_storage, "_read_annotation", loaded),
        patch.object(annotations, "annotation_digest", digested),
        patch.object(annotations, "validate", schema_checked),
        patch.object(annotation_storage, "check_store_alignment", aligned),
        patch.object(annotations, "check_alignment", ids_checked),
        patch.object(annotation_storage, "_read_partition_column", projected),
        patch.object(validation, "_file_fingerprint", fingerprinted),
    ):
        yield counts


def _operations(args: argparse.Namespace) -> dict[str, Callable[[], dict[str, object]]]:
    split_config = {"method": "annotation", "column": args.split_column}

    def baseline() -> dict[str, object]:
        # Keep both datasets alive together, as setup('train') does. No shared session.
        train = SingleSpecieDataset(args.store, "train", args.species, split_config, verify_annotations=True)
        val = SingleSpecieDataset(args.store, "val", args.species, split_config, verify_annotations=True)
        return {"train_rows": len(train), "val_rows": len(val)}

    def shared() -> dict[str, object]:
        dm = ZarrDataModule(
            args.store,
            mode="single-species",
            species=args.species,
            split_config=split_config,
            num_workers=0,
            pin_memory=False,
            verify_annotations=True,
            validation_certificate=args.validation_certificate,
        )
        dm.setup("train")
        return {
            "train_rows": len(dm.train_dataset) if dm.train_dataset is not None else 0,
            "val_rows": len(dm.val_dataset) if dm.val_dataset is not None else 0,
            "validation_report": asdict(dm.validation_report) if dm.validation_report is not None else None,
        }

    def selected() -> Data:
        # Deliberately require k <= available rows, avoiding an extra preflight preview/read.
        return Data(args.store).select(species=args.species).isel(sequences=range(args.preview_rows))

    def preview() -> dict[str, object]:
        return {"preview": selected().preview()}

    def projection() -> dict[str, object]:
        data = selected().split(args.split_column)
        preview = data.preview()
        track_ids = {args.species: tuple(str(track) for track in data.tracks["track_id"])}
        snapshot = training_data(preview, track_ids, data.config)
        return {"selected_rows": args.preview_rows, "partitions": snapshot.partitions}

    return dict(zip(SCENARIOS, (baseline, shared, preview, projection), strict=True))


def _measure(name: str, operation: Callable[[], dict[str, object]], repeat: int, args: argparse.Namespace) -> None:
    # Import time, GC and patch installation are outside the measurement. Wrappers' work is inside.
    gc.collect()
    with _count_work() as counts:
        result: dict[str, object] = {}
        completed = False
        tracemalloc.start()
        started = perf_counter()
        try:
            result = operation()
            completed = True
        except Exception as exc:
            result = {"error_type": type(exc).__name__, "error": str(exc)}
            logger.error("%s failed; check the store, species, split role and preview row bound: %s", name, exc)
            raise
        finally:
            elapsed = perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            logger.info(
                "%s",
                json.dumps(
                    {
                        "benchmark": "data_startup_phase3",
                        "scenario": name,
                        "repeat": repeat,
                        "store": args.store,
                        "species": args.species,
                        "split_column": args.split_column,
                        "preview_rows": args.preview_rows,
                        "completed": completed,
                        "elapsed_seconds": elapsed,
                        "peak_traced_python_bytes": peak,
                        "memory_scope": "tracemalloc allocations during operation; not RSS; excludes some native allocations",
                        "counters": asdict(counts),
                        "result": result,
                    },
                    sort_keys=True,
                ),
            )


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        logger.error("Expected a non-negative integer, got %s.", value)
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _positive(value: str) -> int:
    number = _nonnegative(value)
    if number == 0:
        logger.error("Repeats must be at least one.")
        raise argparse.ArgumentTypeError("must be at least one")
    return number


def main() -> None:
    """Log JSON lines to stdout for requested operations; never create or modify a store."""
    parser = argparse.ArgumentParser(
        description="Read-only startup benchmark on an EXISTING store; no concurrent writers.",
        epilog=(
            "Default: all four scenarios, in listed order. Baseline/shared setup fully verify the species, "
            "regardless of --preview-rows. Preview is not certified. Imports are excluded; repeats share "
            "OS/filesystem caches, not validation sessions. No workers or training are started. "
            "Output: one logger.info JSON line per operation on stdout; library logs go to stderr. "
            "Memory is tracemalloc peak allocated Python bytes, not RSS or overall peak memory."
        ),
    )
    parser.add_argument("--store", required=True, help="Existing local store/dataset directory or supported store URL.")
    parser.add_argument("--species", required=True, help="One species group to benchmark.")
    parser.add_argument("--split-column", required=True, help="Existing sequences column with declared split role.")
    parser.add_argument(
        "--validation-certificate",
        default=None,
        help="External certificate for shared setup; otherwise discover the store's sibling certificate.",
    )
    parser.add_argument(
        "--preview-rows",
        type=_nonnegative,
        default=100,
        help="First k positional rows for preview/projection; 0 <= k <= species rows (default: %(default)s).",
    )
    parser.add_argument(
        "--repeats", type=_positive, default=1, help="Fresh operations per scenario (default: %(default)s)."
    )
    parser.add_argument(
        "--scenario", nargs="+", choices=SCENARIOS, default=list(SCENARIOS), help="Scenarios in run order."
    )
    args = parser.parse_args()
    if tracemalloc.is_tracing():
        logger.error(
            "Disable pre-existing tracemalloc tracing (for example PYTHONTRACEMALLOC) for isolated measurements."
        )
        raise RuntimeError("tracemalloc must be disabled before starting this benchmark")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(lambda record: record.levelno == logging.INFO)
    errors = logging.StreamHandler(sys.stderr)
    errors.setLevel(logging.WARNING)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.addHandler(errors)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    operations = _operations(args)
    for repeat in range(1, args.repeats + 1):
        for name in args.scenario:
            _measure(name, operations[name], repeat, args)


if __name__ == "__main__":
    main()
