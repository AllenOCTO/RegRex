#!/usr/bin/env python3
"""Prepare the bounded basal-ganglia public-API demonstration dataset.

The recipe lives in ``conf/preprocess/basal_ganglia_api_demo.yaml``: per species, a seeded
train/validation cohort of original 501-bp peaks, all configured tracks, 2114-bp input windows and
one output bin holding the mean signal over each peak. This script:

1. checks every input's current S3 identity (VersionId, CRC64NVME, size) against the pinned recipe
   and that the mounted files match those sizes;
2. partitions each species' peaks by chromosome (validation and reserved chromosomes from the
   recipe; every other FASTA contig trains), then samples each partition with the recipe seed;
3. writes one cohort BED per species and runs the canonical builder,
   :func:`regrex.data.zarr_build.build_from_cfg`, in BED-region mode;
4. publishes the cohort split (role ``split``), original peak coordinates and track source
   identities through :func:`regrex.data.annotation_access.set_annotation_variables_many`;
5. validates the store through ``regrex.api.Data`` and bounded spot checks against the sources,
   re-checks input identities, and optionally publishes a new run directory whose completion
   manifest is written last.

Subcommands::

    # Selection and the resolved full-cohort builder config in plan.json (no build); repeatable.
    uv run --group s3 python scripts/prepare_basal_ganglia_api_demo.py plan --work-dir WORK

    # Local all-track pilot on an evenly spaced subset of the cohort (not publishable).
    uv run --group s3 python scripts/prepare_basal_ganglia_api_demo.py build --work-dir WORK --pilot-rows 1000

    # Full build, published to a new child of PUBLISH_ROOT.
    uv run --group s3 python scripts/prepare_basal_ganglia_api_demo.py build --work-dir WORK \\
        --publish-root /s3_data/s2f-data/regrex-data/T21-basal-ganglia-demo

    # Re-open a published run read-only and verify its completion manifest and checksums.
    uv run python scripts/prepare_basal_ganglia_api_demo.py verify RUN_DIR

Identity checks before and after the run detect replaced source objects. They do not prove that
the mounted FASTA/BigWig bytes read during the run were the pinned versions; the manifest records
this limitation. The target-kind and strand declarations are written as a sidecar for the later
metadata publisher, not into the store; normalization and uncovered-signal notes sit apart in
that sidecar as provenance only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import resource
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn, cast

import numpy as np
import pandas as pd
import pyBigWig
import zarr
from omegaconf import OmegaConf
from pyfaidx import Fasta

from regrex.api import Data
from regrex.data.annotation_access import set_annotation_variables_many
from regrex.data.annotations import ROLE_SPLIT, AnnotationVariable, AxisName
from regrex.data.zarr_build import build_from_cfg
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX, seq_to_indices

logger = setup_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE = REPO_ROOT / "conf" / "preprocess" / "basal_ganglia_api_demo.yaml"
PRODUCER = "scripts/prepare_basal_ganglia_api_demo.py"

TRAIN, VAL, RESERVED = "train", "val", "reserved"
COHORT_SPLITS = (TRAIN, VAL)
# Builder keys the recipe must not set: their absence selects BED-region mode (one output bin
# scored over each original region).
BED_REGION_FORBIDDEN_KEYS = ("bin_size", "target_length")
# Rows per species and split compared directly against the source FASTA and BigWigs.
SPOT_ROWS_PER_SPLIT = 8
SPOT_RTOL = 1e-5
INCOMPLETE_MARKER = "INCOMPLETE"
COMPLETION_MANIFEST = "COMPLETE.json"
STORE_NAME = "dataset.zarr"

PROVENANCE_LIMITATIONS = (
    "Source identity is checked by S3 HEAD (VersionId, CRC64NVME, size) before and after the run. "
    "This detects replaced objects but does not prove that the mounted FASTA/BigWig bytes read "
    "during the run were the pinned versions; source objects were not copied or hashed.",
    "Region BED bytes are hashed (sha256) exactly as read, in addition to their S3 identity.",
    "The 'merged' peak-calling method and union scope of merged_peaks.bed are undocumented.",
    "Replicate aggregation of the BigWig tracks is undocumented. ATAC tracks are declared unstranded ('.').",
    "Rows may overlap other rows on the same chromosome within a partition; the cohort is not an "
    "independent-locus scientific sample.",
    "Target kind and track strand are recorded in metadata_declarations.json only; they still "
    "need to be applied through the accepted metadata publisher. Its provenance_notes "
    "(normalization, uncovered signal) are not TargetMetadata fields.",
)


class PreparationError(RuntimeError):
    """A recipe, input identity, selection or validation contract was violated."""


def _fail(message: str) -> NoReturn:
    logger.error(message)
    raise PreparationError(message)


# --------------------------------------------------------------------------- recipe


def load_recipe(path: str | Path) -> dict[str, Any]:
    """Load and validate the recipe YAML as a plain dict."""
    cfg = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)
    if not isinstance(cfg, dict):
        _fail(f"Recipe {path} must be a mapping.")
    recipe = cast(dict[str, Any], cfg)
    validate_recipe(recipe)
    return recipe


def validate_recipe(cfg: Mapping[str, Any]) -> None:
    """Check the recipe's internal consistency before any input is read."""
    forbidden = [key for key in BED_REGION_FORBIDDEN_KEYS if key in cfg]
    if forbidden:
        _fail(f"Recipe sets {forbidden}; BED-region mode requires omitting {list(BED_REGION_FORBIDDEN_KEYS)}.")
    recipe = cfg["recipe"]
    if int(cfg["sequence_length"]) < int(recipe["region_width"]):
        _fail("sequence_length must be at least recipe.region_width.")
    for species, spec in recipe["species"].items():
        tracks = spec["tracks"]
        if len(tracks) != int(spec["n_tracks"]):
            _fail(f"[{species}] recipe lists {len(tracks)} tracks but n_tracks is {spec['n_tracks']}.")
        missing = sorted(set(spec["named_tracks"].values()) - set(tracks))
        if missing:
            _fail(f"[{species}] named tracks {missing} are not in the recipe's track list.")
        excluded = sorted(set(spec.get("excluded_tracks") or {}) & set(tracks))
        if excluded:
            _fail(f"[{species}] excluded tracks {excluded} are also listed as tracks.")
        overlap = sorted(set(spec["val_chromosomes"]) & set(spec["reserved_chromosomes"]))
        if overlap:
            _fail(f"[{species}] chromosomes {overlap} are both validation and reserved.")
        if int(spec["n_train"]) <= 0 or int(spec["n_val"]) <= 0:
            _fail(f"[{species}] n_train and n_val must be positive.")


def source_path(cfg: Mapping[str, Any], key: str) -> Path:
    """Mounted path of a source object key."""
    return Path(cfg["recipe"]["source"]["mount"]) / key


def bigwig_key(spec: Mapping[str, Any], track_id: str) -> str:
    """Source key of one track's BigWig."""
    return f"{spec['bigwig_prefix']}/{track_id}.bw"


def pinned_inputs(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Every source key with its pinned identity (``version_id``, ``crc64nvme``, ``size``)."""
    inputs: dict[str, dict[str, Any]] = {}
    for spec in cfg["recipe"]["species"].values():
        for role in ("fasta", "fasta_index", "regions"):
            entry = spec[role]
            inputs[entry["key"]] = {name: entry[name] for name in ("version_id", "crc64nvme", "size")}
        for track_id, entry in spec["tracks"].items():
            inputs[bigwig_key(spec, track_id)] = dict(entry)
    return inputs


# --------------------------------------------------------------------------- input identity

HeadFn = Callable[[str], Mapping[str, Any]]


def s3_head(bucket: str) -> HeadFn:
    """HEAD one object key with its full-object checksum."""
    try:
        import boto3
    except ImportError as exc:
        msg = "Input identity checks need boto3 (optional 's3' group). Run with `uv run --group s3 ...`."
        logger.error(msg)
        raise PreparationError(msg) from exc
    client = boto3.client("s3")

    def head(key: str) -> dict[str, Any]:
        response = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        return {
            "version_id": response.get("VersionId"),
            "crc64nvme": response.get("ChecksumCRC64NVME"),
            "size": int(response["ContentLength"]),
        }

    return head


def check_input_identities(cfg: Mapping[str, Any], head: HeadFn, *, stage: str) -> dict[str, dict[str, Any]]:
    """Require every current source object to equal its pinned identity."""
    observed: dict[str, dict[str, Any]] = {}
    mismatches = []
    for key, pinned in pinned_inputs(cfg).items():
        current = dict(head(key))
        observed[key] = current
        if any(current.get(name) != pinned[name] for name in ("version_id", "crc64nvme", "size")):
            mismatches.append(f"{key}: pinned {pinned}, current {current}")
    if mismatches:
        _fail(f"{len(mismatches)} input identity mismatch(es) {stage} the run; stopping. First: {mismatches[:3]}")
    logger.info(f"All {len(observed)} input identities match the recipe ({stage} the run).")
    return observed


def check_mounted_inputs(cfg: Mapping[str, Any]) -> None:
    """Require mounted files to exist with pinned sizes and FASTA indexes not older than FASTAs.

    pyfaidx rebuilds a stale ``.fai`` next to the FASTA, which would write into the source tree.
    """
    problems = []
    for key, pinned in pinned_inputs(cfg).items():
        path = source_path(cfg, key)
        if not path.is_file():
            problems.append(f"{path}: missing")
        elif path.stat().st_size != int(pinned["size"]):
            problems.append(f"{path}: size {path.stat().st_size} != pinned {pinned['size']}")
    for spec in cfg["recipe"]["species"].values():
        fasta, index = source_path(cfg, spec["fasta"]["key"]), source_path(cfg, spec["fasta_index"]["key"])
        if fasta.is_file() and index.is_file() and index.stat().st_mtime < fasta.stat().st_mtime:
            problems.append(f"{index}: older than {fasta}; pyfaidx would rebuild it in the source tree")
        if index.name != f"{fasta.name}.fai":
            problems.append(f"{index}: is not the pyfaidx index path of {fasta}")
    if problems:
        _fail(f"Mounted inputs are not usable as pinned: {problems[:5]}")


def read_fasta_lengths(index_path: str | Path) -> dict[str, int]:
    """Contig lengths from a FASTA ``.fai`` index."""
    frame = pd.read_csv(index_path, sep="\t", header=None, usecols=[0, 1], names=["contig", "length"], dtype={0: str})
    return dict(zip(frame["contig"], frame["length"].astype(int), strict=True))


# --------------------------------------------------------------------------- selection


def chromosome_group(contig: str, assign_unlocalized: bool) -> str:
    """Chromosome a contig belongs to for partitioning (``chrX_NW_1v1_random`` -> ``chrX``)."""
    if assign_unlocalized and contig.endswith("_random") and "_" in contig:
        return contig.split("_", 1)[0]
    return contig


def split_seed(seed: int, species: str, split: str) -> np.random.SeedSequence:
    """Independent, order-free random stream per species and split derived from the recipe seed."""
    return np.random.SeedSequence([int(seed), zlib.crc32(f"{species}/{split}".encode())])


def select_cohort(
    bed_bytes: bytes,
    species: str,
    spec: Mapping[str, Any],
    fasta_lengths: Mapping[str, int],
    *,
    seed: int,
    region_width: int,
    assign_unlocalized: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Partition peaks by chromosome, then sample the train and validation cohorts.

    Returns the cohort (``chromosome``, ``peak_start``, ``peak_end``, ``source_bed_row``,
    ``cohort_split``) in source-BED order, and a selection report. Target values are never read.
    """
    regions = pd.read_csv(io.BytesIO(bed_bytes), sep="\t", header=None, dtype={0: str})
    if regions.shape[1] != 3:
        _fail(f"[{species}] region BED must have exactly 3 columns; found {regions.shape[1]}.")
    regions.columns = ["chromosome", "peak_start", "peak_end"]
    regions["source_bed_row"] = np.arange(len(regions), dtype=np.int64)

    widths = regions["peak_end"] - regions["peak_start"]
    if (widths != region_width).any():
        bad = Counter(widths[widths != region_width].tolist())
        _fail(f"[{species}] {int((widths != region_width).sum())} region(s) are not {region_width} bp: {dict(bad)}.")
    duplicated = regions.duplicated(["chromosome", "peak_start", "peak_end"])
    if duplicated.any():
        first = regions.loc[duplicated].iloc[0]
        _fail(f"[{species}] {int(duplicated.sum())} duplicated region(s), e.g. {first.chromosome}:{first.peak_start}.")

    present = regions["chromosome"].isin(fasta_lengths)
    excluded_contigs = dict(sorted(Counter(regions.loc[~present, "chromosome"]).items()))
    regions = regions.loc[present].copy()
    lengths = regions["chromosome"].map(fasta_lengths)
    out_of_bounds = (regions["peak_start"] < 0) | (regions["peak_end"] > lengths)
    if out_of_bounds.any():
        first = regions.loc[out_of_bounds].iloc[0]
        _fail(
            f"[{species}] {int(out_of_bounds.sum())} region(s) exceed their FASTA contig, e.g. "
            f"{first.chromosome}:{first.peak_start}-{first.peak_end}; incompatible assembly."
        )

    for role in ("val_chromosomes", "reserved_chromosomes"):
        absent = sorted(set(spec[role]) - set(fasta_lengths))
        if absent:
            _fail(f"[{species}] {role} {absent} are not contigs of the FASTA.")
    groups = regions["chromosome"].map(lambda contig: chromosome_group(contig, assign_unlocalized))
    partition = np.where(
        groups.isin(spec["val_chromosomes"]), VAL, np.where(groups.isin(spec["reserved_chromosomes"]), RESERVED, TRAIN)
    )
    regions["partition"] = partition

    selected = []
    for split, n_rows in ((TRAIN, int(spec["n_train"])), (VAL, int(spec["n_val"]))):
        pool = regions.loc[regions["partition"] == split]
        if len(pool) < n_rows:
            _fail(f"[{species}] {split} partition has {len(pool)} regions; the recipe needs {n_rows}.")
        rng = np.random.default_rng(split_seed(seed, species, split))
        picked = np.sort(rng.choice(len(pool), size=n_rows, replace=False))
        selected.append(pool.iloc[picked].assign(cohort_split=split))
    cohort = pd.concat(selected).sort_values("source_bed_row", kind="stable").reset_index(drop=True)
    cohort = cohort[["chromosome", "peak_start", "peak_end", "source_bed_row", "cohort_split"]]

    by_split = {
        split: dict(sorted(Counter(cohort.loc[cohort["cohort_split"] == split, "chromosome"]).items()))
        for split in COHORT_SPLITS
    }
    report = {
        "source_rows": int(len(present)),
        "excluded_contigs_absent_from_fasta": excluded_contigs,
        "excluded_rows_absent_from_fasta": int(sum(excluded_contigs.values())),
        "partition_rows": {name: int((regions["partition"] == name).sum()) for name in (TRAIN, VAL, RESERVED)},
        "reserved_contigs": sorted(regions.loc[regions["partition"] == RESERVED, "chromosome"].unique().tolist()),
        "cohort_rows": {split: int((cohort["cohort_split"] == split).sum()) for split in COHORT_SPLITS},
        "cohort_rows_by_chromosome": by_split,
        "cohort_digest": frame_digest(cohort),
    }
    return cohort, report


def pilot_subset(cohort: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Bounded timing pilot: rows allocated to each split in proportion (at least one each),
    evenly spaced within the split, returned in cohort order."""
    if n_rows >= len(cohort):
        return cohort.copy()
    sizes = cohort["cohort_split"].value_counts().reindex(COHORT_SPLITS, fill_value=0)
    sizes = sizes[sizes > 0]
    if n_rows < len(sizes):
        _fail(f"--pilot-rows {n_rows} cannot cover the {len(sizes)} cohort splits; use at least {len(sizes)}.")
    allocation = {split: max(1, round(n_rows * int(size) / len(cohort))) for split, size in sizes.items()}
    largest = max(allocation, key=lambda split: allocation[split])
    allocation[largest] += n_rows - sum(allocation.values())
    positions = []
    for split, n_split in allocation.items():
        rows = np.flatnonzero(cohort["cohort_split"].to_numpy() == split)
        positions.append(rows[np.linspace(0, len(rows) - 1, n_split).round().astype(int)])
    return cohort.iloc[np.sort(np.concatenate(positions))].reset_index(drop=True)


def frame_digest(frame: pd.DataFrame) -> str:
    """sha256 of a frame's tab-separated rendering (columns and row order included)."""
    return hashlib.sha256(frame.to_csv(sep="\t", index=False).encode()).hexdigest()


def write_cohort_bed(cohort: pd.DataFrame, path: Path) -> str:
    """Write the builder's 3-column input BED; return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cohort[["chromosome", "peak_start", "peak_end"]].to_csv(path, sep="\t", header=False, index=False)
    return sha256_file(path)


def resolve_builder_config(cfg: Mapping[str, Any], cohort_beds: Mapping[str, Path], out_zarr: Path) -> dict[str, Any]:
    """Exact config passed to :func:`build_from_cfg`: recipe builder keys plus resolved paths."""
    builder = {key: value for key, value in cfg.items() if key != "recipe"}
    builder["out_zarr"] = str(out_zarr)
    builder["species"] = {
        species: {
            "fasta": str(source_path(cfg, spec["fasta"]["key"])),
            "bed": str(cohort_beds[species]),
            "chrom_mapping": None,
            "bigwigs": {track_id: str(source_path(cfg, bigwig_key(spec, track_id))) for track_id in spec["tracks"]},
        }
        for species, spec in cfg["recipe"]["species"].items()
    }
    return builder


def check_bigwig_chromosomes(
    cfg: Mapping[str, Any], species: str, cohort: pd.DataFrame, fasta_lengths: Mapping[str, int]
) -> dict[str, dict[str, int]]:
    """Require BigWig contig sizes to equal the FASTA's; count cohort rows on contigs a track lacks.

    Rows on a contig a track lacks read as measured zero for that track.
    """
    spec = cfg["recipe"]["species"][species]
    rows_per_contig = Counter(cohort["chromosome"])
    absent_rows: dict[str, dict[str, int]] = {}
    for track_id in spec["tracks"]:
        bw = pyBigWig.open(str(source_path(cfg, bigwig_key(spec, track_id))))
        try:
            chroms = bw.chroms()
        finally:
            bw.close()
        mismatched = sorted(c for c in rows_per_contig if c in chroms and chroms[c] != fasta_lengths[c])
        if mismatched:
            _fail(f"[{species}] {track_id}: contig sizes differ from the FASTA for {mismatched[:5]}.")
        absent = {c: n for c, n in sorted(rows_per_contig.items()) if c not in chroms}
        if absent:
            absent_rows[track_id] = absent
    return absent_rows


# --------------------------------------------------------------------------- store annotation and checks


def annotate_store(store: Path, cfg: Mapping[str, Any], cohorts: Mapping[str, pd.DataFrame]) -> None:
    """Publish the cohort split, original peaks and track sources in one annotation publication."""
    recipe = cfg["recipe"]
    updates: dict[tuple[str, AxisName], dict[str, AnnotationVariable]] = {}
    for species, cohort in cohorts.items():
        spec = recipe["species"][species]
        _check_rows_follow_cohort(store, species, cohort, int(cfg["sequence_length"]))
        split_attrs = {
            "seed": int(recipe["seed"]),
            "n_train": int((cohort["cohort_split"] == TRAIN).sum()),
            "n_val": int((cohort["cohort_split"] == VAL).sum()),
            "val_chromosomes": list(spec["val_chromosomes"]),
            "reserved_chromosomes": list(spec["reserved_chromosomes"]),
            "assign_unlocalized_scaffolds": bool(recipe["assign_unlocalized_scaffolds"]),
        }
        updates[(species, "sequences")] = {
            recipe["split_variable"]: AnnotationVariable(
                cohort["cohort_split"].to_numpy(dtype=str),
                "Demo cohort split: chromosome partition, then seeded sampling; reserved chromosomes excluded.",
                role=ROLE_SPLIT,
                attrs=split_attrs,
            ),
            "peak_start": AnnotationVariable(
                cohort["peak_start"].to_numpy(dtype=np.int64), "Start (0-based) of the original scored peak."
            ),
            "peak_end": AnnotationVariable(
                cohort["peak_end"].to_numpy(dtype=np.int64), "End (exclusive) of the original scored peak."
            ),
            "source_bed_row": AnnotationVariable(
                cohort["source_bed_row"].to_numpy(dtype=np.int64), "0-based row of the peak in the source BED."
            ),
        }
        tracks = spec["tracks"]
        updates[(species, "tracks")] = {
            "source_key": AnnotationVariable(
                np.array([bigwig_key(spec, t) for t in tracks], dtype=str), "Source BigWig object key."
            ),
            "source_version_id": AnnotationVariable(
                np.array([tracks[t]["version_id"] for t in tracks], dtype=str), "Pinned S3 VersionId of the BigWig."
            ),
            "source_crc64nvme": AnnotationVariable(
                np.array([tracks[t]["crc64nvme"] for t in tracks], dtype=str), "Pinned full-object CRC64NVME."
            ),
        }
    set_annotation_variables_many(store, updates, produced_by=PRODUCER)


def _check_rows_follow_cohort(store: Path, species: str, cohort: pd.DataFrame, sequence_length: int) -> None:
    """Require the built rows to be the cohort rows, in order, each window containing its peak."""
    sequences = Data(store).select(species=species).sequences
    if len(sequences) != len(cohort):
        _fail(f"[{species}] builder wrote {len(sequences)} rows for {len(cohort)} cohort regions.")
    same_chrom = sequences["chromosome"].to_numpy(dtype=str) == cohort["chromosome"].to_numpy(dtype=str)
    starts, ends = sequences["start"].to_numpy(), sequences["end"].to_numpy()
    contains = (starts <= cohort["peak_start"].to_numpy()) & (cohort["peak_end"].to_numpy() <= ends)
    width = ends - starts + sequences["left_pad"].to_numpy() + sequences["right_pad"].to_numpy()
    if not (same_chrom.all() and contains.all() and (width == sequence_length).all()):
        _fail(f"[{species}] built rows do not follow the cohort order and {sequence_length}-bp window geometry.")


def validate_store(
    store: Path, cfg: Mapping[str, Any], cohorts: Mapping[str, pd.DataFrame], *, spot_checks: bool = True
) -> dict[str, Any]:
    """Validate shapes, identities, splits, finiteness, Data reads and source spot checks."""
    recipe = cfg["recipe"]
    L = int(cfg["sequence_length"])
    data = Data(store)
    if set(data.species) != set(cohorts):
        _fail(f"Store species {data.species} differ from the cohort species {sorted(cohorts)}.")
    root = zarr.open_group(str(store), mode="r")
    report: dict[str, Any] = {}
    for species, cohort in cohorts.items():
        spec = recipe["species"][species]
        view = data.select(species=species)
        n_rows, n_tracks = len(cohort), len(spec["tracks"])
        track_ids = view.tracks["track_id"].tolist()
        if track_ids != list(spec["tracks"]):
            _fail(f"[{species}] stored track order differs from the recipe.")
        seq_arr, tgt_arr = _array(root, f"{species}/seq"), _array(root, f"{species}/target")
        if seq_arr.shape != (n_rows, L) or tgt_arr.shape != (n_rows, 1, n_tracks):
            _fail(
                f"[{species}] seq {seq_arr.shape} / target {tgt_arr.shape} != ({n_rows}, {L}) / ({n_rows}, 1, {n_tracks})."
            )
        if tgt_arr.attrs.get("target_mode") != "bed_region":
            _fail(f"[{species}] target_mode is {tgt_arr.attrs.get('target_mode')!r}, not 'bed_region'.")

        sequences = view.sequences
        ids = sequences["id"].to_numpy(dtype=str) if "id" in sequences else np.asarray(sequences.index, dtype=str)
        if len(set(ids)) != n_rows:
            _fail(f"[{species}] sequence IDs are not unique.")
        split_var = recipe["split_variable"]
        if split_var not in view.split_options:
            _fail(f"[{species}] split_options {view.split_options} lack {split_var!r}.")
        stored_split = sequences[split_var].to_numpy(dtype=str)
        if not np.array_equal(stored_split, cohort["cohort_split"].to_numpy(dtype=str)):
            _fail(f"[{species}] stored {split_var} differs from the selected cohort.")
        for column in ("peak_start", "peak_end", "source_bed_row"):
            if not np.array_equal(sequences[column].to_numpy(), cohort[column].to_numpy()):
                _fail(f"[{species}] stored {column} differs from the selected cohort.")
        groups = {
            split: {
                chromosome_group(c, recipe["assign_unlocalized_scaffolds"])
                for c in sequences.loc[stored_split == split, "chromosome"]
            }
            for split in COHORT_SPLITS
        }
        if groups[TRAIN] & groups[VAL]:
            _fail(f"[{species}] chromosomes {sorted(groups[TRAIN] & groups[VAL])} are in both train and val.")
        leaked = (groups[TRAIN] | groups[VAL]) & set(spec["reserved_chromosomes"])
        if leaked:
            _fail(f"[{species}] reserved chromosomes {sorted(leaked)} appear in the cohort.")
        if groups[VAL] - set(spec["val_chromosomes"]):
            _fail(f"[{species}] validation rows lie outside {spec['val_chromosomes']}.")
        invalid = sequences[["tgt_n_left_invalid", "tgt_n_right_invalid"]].to_numpy()
        if invalid.any():
            _fail(f"[{species}] BED-region targets must have no invalid bins.")

        targets = np.asarray(tgt_arr[:])
        if not np.isfinite(targets).all():
            _fail(f"[{species}] target contains non-finite values.")
        named = spec["named_tracks"]
        selected = view.select(tracks=list(named.values())).target()
        positions = [track_ids.index(t) for t in named.values()]
        if selected.shape != (n_rows, 1, len(named)) or not np.array_equal(selected, targets[:, :, positions]):
            _fail(f"[{species}] Data.select(tracks={list(named.values())}).target() differs from stored columns.")

        species_report: dict[str, Any] = {
            "rows": n_rows,
            "seq_shape": list(seq_arr.shape),
            "target_shape": list(tgt_arr.shape),
            "split_options": list(view.split_options),
            "cohort_split_rows": dict(Counter(stored_split.tolist())),
            "named_track_positions": dict(zip(named, positions, strict=True)),
            "target_zero_fraction": float((targets == 0).mean()),
            "target_max": float(targets.max()),
        }
        if spot_checks:
            species_report["spot_checks"] = spot_check(
                cfg, species, view, sequences, ids, targets, track_ids, seed=int(recipe["seed"])
            )
        report[species] = species_report
    return report


def _array(root: zarr.Group, path: str) -> zarr.Array:
    """A stored array by path; a group at that path is an error."""
    node = root[path]
    if not isinstance(node, zarr.Array):
        _fail(f"{path} is not a Zarr array.")
    return node


def expected_peak_mean(bw: Any, chrom: str, start: int, end: int) -> float:
    """Mean over ``[start, end)`` with uncovered bases and absent contigs as zero, from raw intervals."""
    if chrom not in bw.chroms():
        return 0.0
    total = 0.0
    for i_start, i_end, value in bw.intervals(chrom, start, end) or ():
        total += value * (min(end, i_end) - max(start, i_start))
    return total / (end - start)


def spot_check(
    cfg: Mapping[str, Any],
    species: str,
    view: Data,
    sequences: pd.DataFrame,
    ids: np.ndarray,
    targets: np.ndarray,
    track_ids: list[str],
    *,
    seed: int,
) -> dict[str, Any]:
    """Compare a few rows' stored sequence and targets directly with the source FASTA and BigWigs."""
    spec = cfg["recipe"]["species"][species]
    rng = np.random.default_rng(split_seed(seed, species, "spot_check"))
    split = sequences[cfg["recipe"]["split_variable"]].to_numpy(dtype=str)
    rows = np.sort(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(split == s), size=min(SPOT_ROWS_PER_SPLIT, int((split == s).sum())), replace=False
                )
                for s in COHORT_SPLITS
            ]
        )
    )
    checked_tracks = list(dict.fromkeys([*spec["named_tracks"].values(), track_ids[0], track_ids[-1]]))
    stored_seq = view.seq(ids=[str(ids[r]) for r in rows])
    fasta = Fasta(str(source_path(cfg, spec["fasta"]["key"])))
    try:
        for k, r in enumerate(rows):
            row = sequences.iloc[r]
            chrom, start, end = str(row["chromosome"]), int(row["start"]), int(row["end"])
            left, right = int(row["left_pad"]), int(row["right_pad"])
            # The builder fills a contig shorter than the window with N, otherwise edges with padding.
            fill = N_INDEX if start == 0 and end == len(fasta[chrom]) and (left or right) else PADDING_INDEX
            expected = np.concatenate(
                [np.full(left, fill), seq_to_indices(str(fasta[chrom][start:end].seq)), np.full(right, fill)]
            )
            if not np.array_equal(np.asarray(stored_seq[k]), expected):
                _fail(f"[{species}] stored sequence of {ids[r]} differs from the FASTA.")
    finally:
        fasta.close()
    max_rel = 0.0
    for track_id in checked_tracks:
        bw = pyBigWig.open(str(source_path(cfg, bigwig_key(spec, track_id))))
        try:
            column = track_ids.index(track_id)
            for r in rows:
                row = sequences.iloc[r]
                want = expected_peak_mean(bw, str(row["chromosome"]), int(row["peak_start"]), int(row["peak_end"]))
                got = float(targets[r, 0, column])
                if not np.isclose(got, want, rtol=SPOT_RTOL, atol=0.0):
                    _fail(f"[{species}] {track_id} target of {ids[r]} is {got}, source mean is {want}.")
                if want:
                    max_rel = max(max_rel, abs(got - want) / abs(want))
        finally:
            bw.close()
    return {"rows": [str(ids[r]) for r in rows], "tracks": checked_tracks, "max_relative_error": max_rel}


# --------------------------------------------------------------------------- provenance and publication


def sha256_file(path: Path) -> str:
    """sha256 of one file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_checksums(root: Path, *, exclude: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
    """sha256 and size of every file below ``root``, keyed by POSIX relative path."""
    return {
        path.relative_to(root).as_posix(): {"sha256": sha256_file(path), "size": path.stat().st_size}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in exclude
    }


def source_revision() -> dict[str, Any]:
    """Git revision of this repository and whether its tree has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True, text=True).stdout

    return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}


def resource_usage() -> dict[str, float]:
    """CPU seconds and peak RSS of this process and its reaped workers."""
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "cpu_seconds_self": own.ru_utime + own.ru_stime,
        "cpu_seconds_workers": children.ru_utime + children.ru_stime,
        "max_rss_mib_self": own.ru_maxrss / 1024,
        "max_rss_mib_worker": children.ru_maxrss / 1024,
    }


def metadata_declarations(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Declarations to apply later through the metadata publisher, and provenance kept apart.

    Per species, ``target_metadata`` maps the target array to its TargetMetadata payload and
    ``track_strand`` gives each track's ``strand`` annotation role. ``provenance_notes`` describe
    how the signal was produced; TargetMetadata has no fields for them, so they are not publisher
    input.
    """
    recipe = cfg["recipe"]
    declared = recipe["declarations"]
    return {
        "status": "not published to the store; apply through the accepted metadata publisher",
        "species": {
            species: {
                "target_metadata": {"target": {"kind": declared["target_kind"]}},
                "track_strand": dict.fromkeys(spec["tracks"], declared["strand"]),
            }
            for species, spec in recipe["species"].items()
        },
        "provenance_notes": {
            "status": "provenance only; not TargetMetadata fields and not metadata-publisher input",
            **recipe["provenance_notes"],
        },
    }


def write_json(path: Path, payload: Any) -> None:
    """Write indented, key-sorted JSON."""
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n")


def plan(cfg: Mapping[str, Any], work_dir: Path, recipe_path: Path, head: HeadFn | None) -> dict[str, Any]:
    """Check inputs, select cohorts and write cohort files plus plan.json with the full-cohort builder config."""
    work_dir.mkdir(parents=True, exist_ok=True)
    recipe = cfg["recipe"]
    identities = check_input_identities(cfg, head, stage="before") if head is not None else None
    check_mounted_inputs(cfg)
    cohorts, selection, bed_hashes, fasta_lengths = {}, {}, {}, {}
    for species, spec in recipe["species"].items():
        bed_bytes = source_path(cfg, spec["regions"]["key"]).read_bytes()
        if len(bed_bytes) != int(spec["regions"]["size"]):
            _fail(f"[{species}] read {len(bed_bytes)} region BED bytes; pinned size is {spec['regions']['size']}.")
        fasta_lengths[species] = read_fasta_lengths(source_path(cfg, spec["fasta_index"]["key"]))
        cohort, report = select_cohort(
            bed_bytes,
            species,
            spec,
            fasta_lengths[species],
            seed=int(recipe["seed"]),
            region_width=int(recipe["region_width"]),
            assign_unlocalized=bool(recipe["assign_unlocalized_scaffolds"]),
        )
        report["source_bed_sha256"] = hashlib.sha256(bed_bytes).hexdigest()
        cohorts[species], selection[species] = cohort, report
        bed_hashes[species] = write_cohort_bed(cohort, work_dir / "cohort" / f"{species}.full.bed")
        cohort.to_csv(work_dir / "cohort" / f"{species}.full.tsv", sep="\t", index=False)
        logger.info(f"[{species}] selected {report['cohort_rows']} (digest {report['cohort_digest'][:16]}).")
    shutil.copyfile(recipe_path, work_dir / "recipe.yaml")
    result = {
        "recipe_sha256": sha256_file(recipe_path),
        "input_identities_before": identities,
        "selection": selection,
        "full_cohort_bed_sha256": bed_hashes,
        "full_cohort_builder_config": resolve_builder_config(
            cfg, {species: work_dir / "cohort" / f"{species}.full.bed" for species in cohorts}, work_dir / STORE_NAME
        ),
    }
    write_json(work_dir / "plan.json", result)
    return {**result, "cohorts": cohorts, "fasta_lengths": fasta_lengths}


def build(
    cfg: Mapping[str, Any],
    recipe_path: Path,
    work_dir: Path,
    head: HeadFn | None,
    *,
    pilot_rows: int | None = None,
    publish_root: Path | None = None,
    run_id: str | None = None,
) -> Path:
    """Plan, build, annotate, validate and optionally publish; return the local or published run."""
    if publish_root is not None and (pilot_rows is not None or head is None):
        _fail("Publishing needs the full cohort and input identity checks (no --pilot-rows or --skip-identity).")
    revision = source_revision()
    if publish_root is not None and run_id is not None:
        check_run_id(run_id)
    if publish_root is not None and revision["dirty"]:
        _fail("Refusing to publish from a dirty source tree; commit first so the revision identifies the code.")
    store = work_dir / STORE_NAME
    if store.exists():
        _fail(f"{store} already exists; use a new --work-dir.")
    started, wall = datetime.now(UTC), time.monotonic()
    planned = plan(cfg, work_dir, recipe_path, head)
    cohorts = {
        species: (pilot_subset(cohort, pilot_rows) if pilot_rows is not None else cohort)
        for species, cohort in planned["cohorts"].items()
    }
    beds, bed_hashes, absent_rows = {}, {}, {}
    for species, cohort in cohorts.items():
        beds[species] = work_dir / "cohort" / f"{species}.bed"
        bed_hashes[species] = write_cohort_bed(cohort, beds[species])
        absent_rows[species] = check_bigwig_chromosomes(cfg, species, cohort, planned["fasta_lengths"][species])
    builder_cfg = resolve_builder_config(cfg, beds, store)
    write_json(work_dir / "builder_config.json", builder_cfg)

    timings = {"plan_seconds": time.monotonic() - wall}
    t0 = time.monotonic()
    build_from_cfg(builder_cfg)
    timings["build_seconds"] = time.monotonic() - t0
    t0 = time.monotonic()
    annotate_store(store, cfg, cohorts)
    validation = validate_store(store, cfg, cohorts)
    timings["validate_seconds"] = time.monotonic() - t0
    identities_after = check_input_identities(cfg, head, stage="after") if head is not None else None

    for species in cohorts:
        sequences = Data(store).select(species=species).sequences
        sequences.to_csv(work_dir / "cohort" / f"{species}.tsv", sep="\t", index=False)
    write_json(work_dir / "metadata_declarations.json", metadata_declarations(cfg))
    timings["total_seconds"] = time.monotonic() - wall
    manifest = {
        "status": "complete",
        "producer": PRODUCER,
        "source_revision": revision,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "pilot_rows_per_species": pilot_rows,
        "recipe_sha256": planned["recipe_sha256"],
        "builder_config": builder_cfg,
        "input_identities_pinned": pinned_inputs(cfg),
        "input_identities_before": planned["input_identities_before"],
        "input_identities_after": identities_after,
        "selection": planned["selection"],
        "cohort_bed_sha256": bed_hashes,
        "rows_on_contigs_absent_from_track": absent_rows,
        "track_order": {species: list(spec["tracks"]) for species, spec in cfg["recipe"]["species"].items()},
        "validation": validation,
        "timings": timings,
        "resources": {**resource_usage(), "n_workers": int(cfg["n_workers"]), "gpu": "none"},
        "provenance_limitations": list(PROVENANCE_LIMITATIONS),
    }
    if publish_root is None:
        write_json(work_dir / "local_manifest.json", manifest)
        logger.info(f"Local build complete at {work_dir} ({timings['total_seconds']:.0f} s).")
        return work_dir
    return publish(work_dir, publish_root, run_id or f"{started:%Y%m%dT%H%M%SZ}-{revision['commit'][:8]}", manifest)


PUBLISHED_FILES = ("recipe.yaml", "builder_config.json", "metadata_declarations.json", "plan.json")


def check_run_id(run_id: str) -> None:
    """Require a run ID to be one plain directory name, so a run cannot escape the publish root."""
    if run_id in ("", ".", "..") or Path(run_id).name != run_id or "/" in run_id or "\\" in run_id:
        _fail(f"Run ID {run_id!r} must be a single directory name (no separators, '.' or '..').")


def publish(work_dir: Path, publish_root: Path, run_id: str, manifest: dict[str, Any]) -> Path:
    """Copy a validated local build into a new run directory and verify it.

    The ``INCOMPLETE`` marker stays until every check has passed; only then is the completion
    manifest written and the marker removed, so a failed publication is never shown as complete.
    """
    check_run_id(run_id)
    run_dir = publish_root / run_id
    publish_root.mkdir(parents=True, exist_ok=True)
    try:
        run_dir.mkdir()
    except FileExistsError:
        _fail(f"{run_dir} already exists; published runs are never overwritten.")
    (run_dir / INCOMPLETE_MARKER).write_text("Publication in progress or failed; do not use this run.\n")
    local = {
        path: entry
        for path, entry in tree_checksums(work_dir).items()
        if path in PUBLISHED_FILES or path.startswith((f"{STORE_NAME}/", "cohort/"))
    }
    shutil.copytree(work_dir / STORE_NAME, run_dir / STORE_NAME)
    shutil.copytree(work_dir / "cohort", run_dir / "cohort")
    for name in PUBLISHED_FILES:
        shutil.copyfile(work_dir / name, run_dir / name)
    manifest = {**manifest, "run_id": run_id, "files": local}
    check_run(run_dir, manifest, exclude=INCOMPLETE_MARKER)
    write_json(run_dir / COMPLETION_MANIFEST, manifest)
    (run_dir / INCOMPLETE_MARKER).unlink()
    logger.info(f"Published and verified {run_dir}")
    return run_dir


def check_run(run_dir: Path, manifest: Mapping[str, Any], *, exclude: str) -> None:
    """Require the run's files (except ``exclude``) to match the manifest and its store to open and read."""

    def compare(stage: str) -> int:
        current = tree_checksums(run_dir, exclude=(exclude,))
        differing = sorted(
            k for k in set(current) | set(manifest["files"]) if current.get(k) != manifest["files"].get(k)
        )
        if differing:
            _fail(
                f"{run_dir}: {len(differing)} file(s) differ from the completion manifest {stage}, e.g. {differing[:5]}"
            )
        return len(current)

    n_files = compare("before reading")
    data = Data(run_dir / STORE_NAME)
    for species, expected in manifest["validation"].items():
        view = data.select(species=species)
        target = view.select(tracks=[view.tracks["track_id"].iloc[0]]).target()
        geometry = [len(view.sequences), len(view.tracks), len(target)]
        if geometry != [expected["rows"], expected["target_shape"][2], expected["rows"]]:
            _fail(f"[{species}] published store geometry differs from the completion manifest.")
    compare("after reading")
    logger.info(f"Checked {run_dir}: {n_files} files match the completion manifest.")


def verify(run_dir: Path) -> dict[str, Any]:
    """Re-open a published run read-only: completion state, file checksums and Data reads."""
    if (run_dir / INCOMPLETE_MARKER).exists():
        _fail(f"{run_dir} is marked {INCOMPLETE_MARKER}.")
    manifest_path = run_dir / COMPLETION_MANIFEST
    if not manifest_path.is_file():
        _fail(f"{run_dir} has no {COMPLETION_MANIFEST}; the run is incomplete.")
    manifest = json.loads(manifest_path.read_text())
    check_run(run_dir, manifest, exclude=COMPLETION_MANIFEST)
    return manifest


# --------------------------------------------------------------------------- CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "build"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
        cmd.add_argument("--work-dir", type=Path, required=True, help="Local directory for cohort files and the build.")
        cmd.add_argument("--skip-identity", action="store_true", help="Skip S3 HEAD checks (local/pilot use only).")
    build_cmd = sub.choices["build"]
    build_cmd.add_argument("--pilot-rows", type=int, default=None, help="Build only this many rows per species.")
    build_cmd.add_argument("--publish-root", type=Path, default=None, help="Parent of the new published run directory.")
    build_cmd.add_argument("--run-id", default=None, help="Run directory name (default: UTC time and commit).")
    verify_cmd = sub.add_parser("verify")
    verify_cmd.add_argument("run_dir", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "verify":
        verify(args.run_dir)
        return
    cfg = load_recipe(args.recipe)
    head = None if args.skip_identity else s3_head(cfg["recipe"]["source"]["bucket"])
    if args.command == "plan":
        plan(cfg, args.work_dir, args.recipe, head)
        logger.info(f"Plan written to {args.work_dir / 'plan.json'}")
        return
    build(
        cfg,
        args.recipe,
        args.work_dir,
        head,
        pilot_rows=args.pilot_rows,
        publish_root=args.publish_root,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    try:
        main()
    except PreparationError:
        sys.exit(1)
