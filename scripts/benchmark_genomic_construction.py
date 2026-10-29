#!/usr/bin/env python3
"""Build fresh genomic stores, verify them, and compare chunk-size/repeat runs.

Paths in YAML are relative to the invocation directory, as with build_from_cfg.
Supply a plain preprocess mapping or an explicit ``preprocess`` wrapper (not an
uncomposed Hydra defaults file). No configured production output is opened.
Comparison reads are row-bounded; the builder and explicit annotation verification
retain their normal memory behavior. OS caches are not flushed between runs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import threading
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter
from typing import NoReturn

import numpy as np
import pandas as pd
import psutil
import yaml
import zarr

from regrex.data.preparation import zarr_build
from regrex.data.storage import annotation_storage, dataset_store
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(message: str) -> NoReturn:
    logger.error(message)
    raise ValueError(message)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--output-dir", required=True, type=Path, help="New or empty benchmark workspace only")
    result.add_argument("--rows", type=_positive, help="Read at most the first N BED rows per species")
    result.add_argument("--repeats", type=_positive, default=3)
    result.add_argument("--chunk-sizes", nargs="+", type=_positive, default=[8, 64, 256, 1024])
    result.add_argument("--workers", type=_positive, default=16, help="Construction workers")
    result.add_argument("--batch-size", type=_positive, help="Construction batch size; otherwise use YAML/default 64")
    result.add_argument("--compare-rows", type=_positive, default=64, help="Maximum rows per comparison read")
    result.add_argument("--rss-interval-ms", type=_positive, default=50)
    result.add_argument("--loader", action="store_true", help="Also measure loader-only throughput, not training")
    result.add_argument("--loader-batches", type=_positive, default=10)
    result.add_argument("--loader-batch-size", type=_positive, default=32)
    result.add_argument("--loader-workers", type=_nonnegative, default=0)
    result.add_argument("--seed", type=_nonnegative, default=0)
    return result


def load_config(path: Path) -> dict:
    """Load explicit YAML and normalize local paths using the invocation directory."""
    with path.open() as handle:
        document = yaml.safe_load(handle)
    cfg = document.get("preprocess", document) if isinstance(document, dict) else None
    if not isinstance(cfg, dict) or not {"species", "sequence_length", "out_zarr"} <= cfg.keys():
        _fail("Config needs explicit species, sequence_length and out_zarr; compose Hydra defaults first.")
    if not isinstance(cfg["species"], dict) or not cfg["species"]:
        _fail("Config species must be a nonempty mapping.")
    cfg = copy.deepcopy(cfg)

    def local(value: object) -> str:
        if not isinstance(value, str) or not value.strip() or "://" in value or "${" in value:
            _fail(f"Expected a resolved local input/output path, got {value!r}.")
        return str(Path(value).expanduser().resolve())

    cfg["out_zarr"] = local(cfg["out_zarr"])
    if cfg.get("alignment_dir"):
        cfg["alignment_dir"] = local(cfg["alignment_dir"])
    for species, spec in cfg["species"].items():
        if not isinstance(spec, dict) or not {"fasta", "bed", "bigwigs"} <= spec.keys():
            _fail(f"Species {species!r} needs fasta, bed and bigwigs.")
        for key in ("fasta", "bed", "chrom_mapping"):
            if spec.get(key) is not None:
                spec[key] = local(spec[key])
        if not isinstance(spec["bigwigs"], dict) or not spec["bigwigs"]:
            _fail(f"Species {species!r} needs a nonempty bigwigs mapping.")
        spec["bigwigs"] = {track: local(value) for track, value in spec["bigwigs"].items()}
    return cfg


def prepare_workspace(path: Path, production: Path) -> Path:
    """Reject overlap (including symlink aliases) and never reuse a nonempty workspace."""
    if path.is_symlink():
        _fail(f"Benchmark output must not be a symlink: {path}")
    output, production = path.expanduser().resolve(), production.expanduser().resolve()
    if output == production or output in production.parents or production in output.parents:
        _fail(f"Benchmark workspace overlaps configured production out_zarr: {production}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        _fail(f"Benchmark workspace must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def subset_config(cfg: dict, rows: int | None) -> dict:
    """Use nrows, not a full BED read followed by head(), for each species."""
    result = copy.deepcopy(cfg)
    if rows is not None:
        if rows < 1:
            _fail("rows must be positive.")
        for spec in result["species"].values():
            spec["bed"] = pd.read_csv(
                spec["bed"],
                sep="\t",
                comment="#",
                header=None,
                usecols=[0, 1, 2],
                names=["chromosome", "start", "end"],
                dtype={"chromosome": str},
                nrows=rows,
            )
    return result


class PeakTreeRSS:
    """Sample summed RSS of this process and its descendants (shared pages may count twice)."""

    def __init__(self, interval_seconds: float) -> None:
        self.interval = interval_seconds
        self.peak_bytes = 0
        self.samples = 0
        self._stop = threading.Event()
        self._process = psutil.Process()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)

    def _sample(self) -> None:
        processes = [self._process]
        try:
            processes += self._process.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        rss = 0
        for process in processes:
            try:
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Workers may exit between enumeration and measurement.
                continue
        self.peak_bytes = max(self.peak_bytes, rss)
        self.samples += 1

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> PeakTreeRSS:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


def compare_array(
    reference: zarr.Array,
    candidate: zarr.Array,
    *,
    label: str,
    rows: int,
    targets: bool = False,
) -> float:
    """Scan every row in bounded slices; return the streaming maximum target difference."""
    if rows < 1:
        _fail("Comparison row bound must be positive.")
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        _fail(f"Mismatch in {label}: shape/dtype differ; inspect the failed benchmark store.")
    maximum = 0.0
    for start in range(0, reference.shape[0], rows):
        stop = min(start + rows, reference.shape[0])
        left, right = np.asarray(reference[start:stop]), np.asarray(candidate[start:stop])
        if targets:
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                _fail(f"Mismatch in {label} rows {start}:{stop}: non-finite targets.")
            difference = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)), initial=0))
            maximum = max(maximum, difference)
            equal = np.allclose(left, right, rtol=1e-6, atol=1e-6)
        else:
            equal = np.array_equal(left, right)
        if not equal:
            _fail(f"Mismatch in {label} rows {start}:{stop}; max target abs difference so far={maximum}.")
    return maximum


def compare_stores(reference: Path, candidate: Path, *, rows: int) -> dict:
    """Compare arrays and all annotation columns, without loading annotation frames.

    In particular this covers sequence IDs, coordinates, padding and invalid-bin
    counts (the content/target mask geometry), track IDs and strand order. Generation
    paths and provenance are intentionally not compared: chunk/repeat settings differ.
    """
    left, right = dataset_store.open_store(reference), dataset_store.open_store(candidate)
    species = sorted(left.group_keys())
    if species != sorted(right.group_keys()):
        _fail("Mismatch in species groups.")
    maximum = 0.0
    compared_rows = {}
    for name in species:
        lg, rg = left[name], right[name]
        if set(lg.array_keys()) != set(rg.array_keys()):
            _fail(f"Mismatch in {name} array names.")
        for key in sorted(lg.array_keys()):
            if dict(lg[key].attrs) != dict(rg[key].attrs):
                _fail(f"Mismatch in {name}/{key} metadata.")
            maximum = max(
                maximum,
                compare_array(
                    lg[key],
                    rg[key],
                    label=f"{name}/{key}",
                    rows=rows,
                    targets=key == "target",
                ),
            )
        compared_rows[name] = lg["seq"].shape[0]
        for axis in ("sequences", "tracks"):
            lref = annotation_storage.resolve(reference, name, axis, root=left, verify=False)
            rref = annotation_storage.resolve(candidate, name, axis, root=right, verify=False)
            la = annotation_storage.require_present(left, lref.entry)
            ra = annotation_storage.require_present(right, rref.entry)
            if set(la.array_keys()) != set(ra.array_keys()):
                _fail(f"Mismatch in {name}/{axis} annotation columns.")
            for column in sorted(la.array_keys()):
                compare_array(la[column], ra[column], label=f"{name}/{axis}/{column}", rows=rows)
    return {"status": "passed", "rows_by_species": compared_rows, "max_target_abs_difference": maximum}


def verify_store(path: Path, species: list[str]) -> dict:
    """Explicit full verification, timed independently of publication and comparison."""
    timings = {}
    root = dataset_store.open_store(path)
    inventory = dataset_store.read_inventory(root)
    for name in species:
        for axis in ("sequences", "tracks"):
            started = perf_counter()
            annotation_storage.resolve(path, name, axis, root=root, inventory=inventory, verify=True)
            timings[f"{name}/{axis}"] = perf_counter() - started
    return timings


def loader_throughput(path: Path, species: str, args: argparse.Namespace) -> dict:
    """Bound the sampler, not just iteration; include worker startup in loader-only time."""
    import torch
    from torch.utils.data import DataLoader, Subset

    from regrex.data.loading.zarr_dataset import SingleSpecieDataset

    started = perf_counter()
    dataset = SingleSpecieDataset(
        path,
        "train",
        species,
        {"method": "chromosome", "train_chroms": "auto", "val_chroms": [], "test_chroms": []},
        augmentations=[],
        verify_annotations=False,  # Already explicitly verified by the benchmark.
    )
    count = min(len(dataset), args.loader_batches * args.loader_batch_size)
    indices = random.Random(args.seed).sample(range(len(dataset)), count)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.loader_batch_size,
        num_workers=args.loader_workers,
        shuffle=False,
        pin_memory=False,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(args.seed),
    )
    setup_seconds = perf_counter() - started
    batches = samples = 0
    started = perf_counter()
    for batch in loader:
        samples += int(batch["seq"].shape[0])
        batches += 1
    seconds = perf_counter() - started
    return {
        "measurement": "loader_only_not_training",
        "setup_seconds": setup_seconds,
        "iteration_seconds": seconds,
        "samples": samples,
        "batches": batches,
        "samples_per_second": samples / seconds if seconds else None,
        "seed": args.seed,
        "num_workers": args.loader_workers,
        "batch_size": args.loader_batch_size,
        "sample_indices_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
    }


def environment() -> dict:
    """Capture reproducibility information without dumping secrets from the environment."""
    repository = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "cpu_count": os.cpu_count(),
        "memory_total_bytes": psutil.virtual_memory().total,
        "git_revision": revision,
        "installed_versions": dict(
            sorted((dist.metadata["Name"], dist.version) for dist in distributions() if dist.metadata["Name"])
        ),
        "environment": {
            key: os.environ[key]
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
                "PYTHONHASHSEED",
            )
            if key in os.environ
        },
    }


def run(args: argparse.Namespace) -> Path:
    """Write report.json in an exclusively claimed workspace; propagate every failure."""
    cfg = load_config(args.config)
    workspace = prepare_workspace(args.output_dir, Path(cfg["out_zarr"]))
    report_path = workspace / "report.json"
    # Exclusive creation also prevents two invocations from claiming one empty directory.
    with report_path.open("x") as handle:
        json.dump({"status": "initializing"}, handle)
    report = {
        "status": "running",
        "created_utc": datetime.now(UTC).isoformat(),
        "config_path": str(args.config.resolve()),
        "config": cfg,
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "notes": [
            "Same-reader repeated builds compare consistency, NOT correctness against old code or an independent baseline.",
            "Caches are not flushed; validation/comparison warm the stores before optional loader measurements.",
            "Builder annotation_publication includes its internal validation; explicit verification is timed separately.",
            "Comparison reads are row-bounded; builder, full annotation verification and loader setup may materialize metadata.",
            "RSS is sampled absolute process-tree RSS, not an allocation delta; shared pages may be counted multiple times.",
            "Loader time includes iteration/worker startup and teardown, excludes dataset setup, and is NOT training throughput.",
        ],
        "runs": [],
    }

    def save() -> None:
        with report_path.open("w") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")

    try:
        report["environment"] = environment()
        report["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
        prepared = subset_config(cfg, args.rows)
        report["input_paths"] = {
            name: {
                "fasta": spec["fasta"],
                "bed": spec["bed"],
                "bigwigs": spec["bigwigs"],
                "chrom_mapping": spec.get("chrom_mapping"),
            }
            for name, spec in cfg["species"].items()
        }
        report["subset_rows_read"] = {
            name: len(spec["bed"]) if isinstance(spec["bed"], pd.DataFrame) else None
            for name, spec in prepared["species"].items()
        }
        reference = None
        for chunk_size in args.chunk_sizes:
            for repeat in range(1, args.repeats + 1):
                run_dir = workspace / f"chunk-{chunk_size}-repeat-{repeat}"
                run_dir.mkdir()  # Never reuse even an empty pre-existing run path.
                store = run_dir / "dataset.zarr"
                current = copy.deepcopy(prepared)
                current.update(out_zarr=str(store), chunk_size=chunk_size, n_workers=args.workers)
                current["batch_size"] = args.batch_size if args.batch_size is not None else cfg.get("batch_size", 64)
                record = {
                    "chunk_size": chunk_size,
                    "repeat": repeat,
                    "out_zarr": str(store),
                    "status": "running",
                    "workers": args.workers,
                    "batch_size": current["batch_size"],
                    "stage_seconds": {},
                }
                report["runs"].append(record)
                save()
                logger.info("Building chunk_size=%s repeat=%s at %s", chunk_size, repeat, store)
                with PeakTreeRSS(args.rss_interval_ms / 1000) as rss:
                    started = perf_counter()
                    zarr_build.build_from_cfg(current, timings=record["stage_seconds"])
                    record["build_wall_seconds"] = perf_counter() - started
                record["build_peak_process_tree_rss_bytes"] = rss.peak_bytes
                record["rss_samples"] = rss.samples
                started = perf_counter()
                record["validation_axis_seconds"] = verify_store(store, list(cfg["species"]))
                record["validation_seconds"] = perf_counter() - started
                started = perf_counter()
                # Self-scan the first build too, so non-finite targets fail even with one run.
                record["comparison"] = compare_stores(reference or store, store, rows=args.compare_rows)
                record["comparison_seconds"] = perf_counter() - started
                record["comparison"]["reference"] = str(reference or store)
                record["comparison"]["is_reference_run"] = reference is None
                if reference is None:
                    reference = store
                if args.loader:
                    record["loader"] = {name: loader_throughput(store, name, args) for name in cfg["species"]}
                record["status"] = "passed"
                save()
        report["status"] = "passed"
        save()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if report["runs"] and report["runs"][-1]["status"] == "running":
            report["runs"][-1]["status"] = "failed"
        save()
        logger.error("Benchmark failed; inspect %s: %s", report_path, exc)
        raise
    logger.info("Benchmark complete: %s", report_path)
    return report_path


def main(argv: list[str] | None = None) -> Path:
    return run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
