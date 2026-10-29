import collections
import hashlib
import multiprocessing as mp
import time
from collections.abc import Mapping
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Literal, NoReturn

import hydra
import numpy as np
import pandas as pd
import pyBigWig
import zarr
from deprecated import deprecated
from omegaconf import DictConfig, OmegaConf
from pyfaidx import Fasta
from zarr.codecs import Blosc

from regrex._config.hydra import _config_path
from regrex.data.preparation.bigwig_backend import prepare_window_queries, read_pybigtools_queries
from regrex.data.preparation.bigwig_signal import bigwig_bins_intervals
from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import ROLE_ATTR, ROLE_STRAND, STRAND_VALUES, TRACKS, VariableInfo
from regrex.data.storage.dataset_store import read_inventory, stamp_schema_version, store_path_of
from regrex.data.storage.target_storage import (
    TargetMetadata,
    publish_target_metadata,
    read_target_metadata,
    validate_target_metadata,
)
from regrex.data.storage.validation import invalidate_validation
from regrex.data.targets.target_geometry import TargetAlignment, target_bounds
from regrex.utils.crop_geometry import clip_window_to_chromosome
from regrex.utils.logger import setup_logger
from regrex.utils.memory import require_memory
from regrex.utils.sequence_encoding import NUM_BASES, seq_to_indices, to_one_hot
from regrex.utils.sequence_utils import adjust_sequence_to_length

logger = setup_logger(__name__, show_stats=False, level="DEBUG")

logger.info("zarr_build starting...")


__all__ = [
    "seq_to_indices",
    "to_one_hot",
    "bigwig_bins_strict",
    "bigwig_bins_intervals",
    "read_bigwig_for_windows",
    "load_chromosome_mapping",
    "translate_chromosome_name",
    "write_species",
    "build_from_cfg",
]

SEQUENCE_VARIABLE_DESCRIPTIONS: dict[str, str] = {
    "left_pad": "Synthetic padding bases on the left of the central model-input window (bp).",
    "right_pad": "Synthetic padding bases on the right of the central model-input window (bp).",
    "wide_left_pad": "Synthetic padding bases on the left of the full stored window, including the shift_pad flank (bp).",
    "wide_right_pad": "Synthetic padding bases on the right of the full stored window, including the shift_pad flank (bp).",
    "tgt_n_left_invalid": (
        "Number of target bins invalid on the left edge because their conceptual span falls "
        "partly or fully outside the real genomic region (due to target-window padding)."
    ),
    "tgt_n_right_invalid": (
        "Number of target bins invalid on the right edge because their conceptual span falls "
        "partly or fully outside the real genomic region (due to target-window padding)."
    ),
}
"""Descriptions of the non-coordinate ``sequences`` columns :func:`write_species` writes."""


def load_chromosome_mapping(mapping_file: str | None) -> dict:
    """
    Load chromosome name mapping from a TSV file. This is a workaround for
    inconsistent chromosome naming conventions across different data sources.

    Args:
        mapping_file: Path to TSV file with columns: old_name, new_name

    Returns:
        dict: Mapping from old chromosome names to new names
    """
    if mapping_file is None:
        return {}

    mapping_path = Path(mapping_file)
    if not mapping_path.exists():
        logger.warning(f"Chromosome mapping file not found: {mapping_file}")
        return {}

    logger.info(f"Loading chromosome mapping from: {mapping_file}")
    mapping_df = pd.read_csv(mapping_path, sep="\t", header=None, names=["old_name", "new_name"])

    # Create bidirectional mapping (old->new and new->old)
    mapping = {}
    for _, row in mapping_df.iterrows():
        old_name = str(row["old_name"]).strip()
        new_name = str(row["new_name"]).strip()
        mapping[old_name] = new_name
        # Also add reverse mapping for flexibility
        mapping[new_name] = new_name  # Identity mapping for already-translated names

    logger.info(f"Loaded {len(mapping_df)} chromosome name mappings")
    return mapping


def translate_chromosome_name(chrom: str, mapping: dict, try_variants: bool = True) -> str:
    """
    Translate chromosome name using provided mapping.
    Also tries chr/nochr variants if direct lookup fails.

    Args:
        chrom: Original chromosome name
        mapping: Dictionary mapping old names to new names
        try_variants: If True, try chr/nochr variants

    Returns:
        str: Translated chromosome name, or original if no mapping found
    """
    if not mapping:
        return chrom

    # Direct lookup
    if chrom in mapping:
        return mapping[chrom]

    # Try chr/nochr variants
    if try_variants:
        if chrom.startswith("chr"):
            alt = chrom[3:]
            if alt in mapping:
                return mapping[alt]
        else:
            alt = f"chr{chrom}"
            if alt in mapping:
                return mapping[alt]

    # No mapping found, return original
    return chrom


def compute_target_window(
    new_start: int,
    new_end: int,
    left_pad: int,
    right_pad: int,
    seq_length: int,
    target_length: int,
    bin_size: int,
    target_alignment: TargetAlignment = "bin_grid",
) -> tuple[int, int, int, int]:
    """Central ``target_length`` sub-window of a padded ``seq_length`` window, on the bin grid by default.

    The stored sequence spans ``seq_length`` bases centered on the original
    window, where ``left_pad``/``right_pad`` are synthetic padding beyond the
    chromosome ends and ``[new_start, new_end)`` are the real genomic bases.
    This returns the central ``target_length`` slice in genomic coordinates,
    clamped to the real bases, plus the number of padded bases on each side
    (the portion of the target slice falling outside the chromosome).

    When ``target_length == seq_length`` the result equals the full window
    ``(new_start, new_end, left_pad, right_pad)``, so the default binning is
    unchanged.

    Args:
        new_start: Real-base start (0-based) of the stored window.
        new_end: Real-base end (exclusive) of the stored window.
        left_pad: Synthetic padding bases on the left.
        right_pad: Synthetic padding bases on the right.
        seq_length: Full stored sequence length (``new_end - new_start + pads``).
        target_length: Width of the central region to score (``<= seq_length``), a multiple
            of ``bin_size``.
        bin_size: Target bin width (bp). With ``bin_grid`` alignment the target window is the central
            ``target_length // bin_size`` bins of the ``seq_length // bin_size`` input bins
            (:func:`~regrex.utils.crop_geometry.center_crop_bins_to_bp`), which is where a
            model that crops its binned output predicts. For a 2048 bp window, 128 bp bins and
            a 896 bp target the window starts 512 bp in, not ``(2048 - 896) / 2 = 576``.
        target_alignment: ``bin_grid`` crops whole model-output bins and also requires
            ``seq_length`` divisible by ``bin_size``. ``bp_centered`` centres the
            measurement in base pairs independently of the model's output grid.

    Returns:
        ``(tgt_start, tgt_end, tgt_left_pad, tgt_right_pad)``.
    """
    full_start = new_start - left_pad  # genomic coord of stored-seq index 0
    full_end = full_start + seq_length
    assert full_end == new_end + right_pad, (
        f"Inconsistent window geometry: full_start({full_start}) + seq_length({seq_length}) "
        f"!= new_end({new_end}) + right_pad({right_pad})"
    )
    offset, _ = target_bounds(seq_length, target_length, bin_size, target_alignment)
    t0 = full_start + offset
    t1 = t0 + target_length
    tgt_start = max(t0, new_start)
    tgt_end = min(t1, new_end)
    tgt_left_pad = max(0, tgt_start - t0)
    tgt_right_pad = max(0, t1 - tgt_end)
    return tgt_start, tgt_end, tgt_left_pad, tgt_right_pad


@deprecated(
    version="1.2.1",
    reason="bigwig_bins_strict() is deprecated. Use bigwig_bins_intervals() instead for reliable sparse bigWig handling.",
)
def bigwig_bins_strict(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    T: int,
    agg_name: Literal["mean", "sum"],
    require_chrom=True,
) -> np.ndarray:
    """
    DEPRECATED: Use bigwig_bins_intervals() instead for reliable sparse bigWig handling.

    This function is kept for backward compatibility but now delegates to
    bigwig_bins_intervals() which uses interval-based binning instead of bw.stats().

    Note: Only mean and sum aggregations are currently supported.
    """
    return bigwig_bins_intervals(bw, chrom, start, end, T, agg_name, require_chrom)


def read_bigwig_for_windows(
    bw_path: Path | str,
    chroms: list[str],
    starts: list[int],
    ends: list[int],
    left_pads: list[int],
    right_pads: list[int],
    T: int,
    L: int,
    agg_name: Literal["mean", "sum"],
) -> tuple[np.ndarray, np.ndarray]:
    """Read exact bigWig signal with bounded pybigtools queries in conceptual coordinates.

    Each window has a conceptual genomic interval of length ``L`` divided into ``T``
    equal bins of ``bin_size = L // T`` bp each.  When padding is present (``left_pads``
    or ``right_pads`` > 0) the real genomic span is shorter than ``L``: bins that fall
    partly or fully outside the real span are marked invalid (``target_mask=False``) and
    their signal is set to zero.  Bins fully inside the real span are queried at their correct
    ``bin_size``-wide genomic coordinates — not compressed into a shorter span.

    A technical bigwig query exception raises ``RuntimeError`` rather than silently
    producing a zero row, so corrupt-data failures are detectable.  Successfully
    queried uncovered regions remain zero as intended.

    Args:
        bw_path: Path to the bigwig file.
        chroms: Chromosome name per window.
        starts: Real genomic start (0-based) per window (after chromosome clamping).
        ends: Real genomic end (exclusive) per window.
        left_pads: Bp of synthetic left padding per window (``starts[k] - conceptual_start``).
        right_pads: Bp of synthetic right padding per window (``conceptual_end - ends[k]``).
        T: Number of target bins.
        L: Conceptual target-window length in bp; must equal ``T * bin_size``.
        agg_name: Aggregation method (``"mean"`` or ``"sum"``).

    Returns:
        Tuple of ``(targets, target_mask)``. ``targets`` is a ``float32`` array of shape
        ``(n_windows, T)`` with invalid bins set to 0. ``target_mask`` is a ``bool`` array
        of the same shape; ``True`` = valid observation, ``False`` = bin is partly or fully
        synthetic padding (query failures raise instead of returning False).

    Raises:
        ValueError: If ``L`` is not divisible by ``T``.
        RuntimeError: On a bigwig query exception for any window.
    """
    queries, target_mask = prepare_window_queries(chroms, starts, ends, left_pads, right_pads, T, L)
    return read_pybigtools_queries(bw_path, queries, len(chroms), T, agg_name), target_mask


def _declaration_error(name: str, message: str) -> NoReturn:
    message = f"[{name}] {message}"
    logger.error(message)
    raise ValueError(message)


def _resolve_declarations(
    name: str,
    bigwigs: Mapping[str, str],
    target_metadata: Mapping[str, TargetMetadata] | None,
    track_strands: Mapping[str, str] | None,
) -> tuple[Mapping[str, TargetMetadata] | None, Mapping[str, str] | None]:
    """Keep absent declarations unknown and validate explicit scientific meaning."""
    if target_metadata is None:
        logger.warning(
            "[%s] target kind remains unknown. Supply species.%s.target_metadata, e.g. "
            "target: {kind: continuous} for continuous measurements (or counts, binary, categorical). "
            "Existing stores can be annotated with regrex.data.storage.target_storage.publish_target_metadata.",
            name,
            name,
        )
    else:
        if not isinstance(target_metadata, Mapping) or set(target_metadata) != {"target"}:
            _declaration_error(name, "target_metadata must declare exactly the 'target' array.")
        validate_target_metadata("target", target_metadata["target"], label=f"build [{name}]")
    if track_strands is None:
        logger.warning(
            "[%s] strandedness remains unknown. Supply species.%s.track_strands mapping every bigwigs "
            "track ID to '+', '-', or '.' (explicitly unstranded) before enabling reverse complement. "
            "Existing stores can be annotated with regrex.data.storage.annotation_access.add_annotation_variable "
            "using role='strand'.",
            name,
            name,
        )
    else:
        if not isinstance(track_strands, Mapping) or set(track_strands) != set(bigwigs):
            _declaration_error(name, "track_strands must map every bigwigs track ID, with no extra IDs.")
        invalid = {key: value for key, value in track_strands.items() if value not in STRAND_VALUES}
        if invalid:
            _declaration_error(name, f"Invalid track_strands {invalid!r}; use '+', '-', or '.'.")
    return target_metadata, track_strands


def _check_existing_declarations(
    root: zarr.Group,
    name: str,
    target_metadata: Mapping[str, TargetMetadata] | None,
    track_strands: Mapping[str, str] | None,
) -> None:
    """Reject stale or conflicting declarations before replacing existing arrays."""
    # Publication uses a separate handle; the caller's root may cache an older inventory.
    root = zarr.open_group(store_path_of(root), mode="r")
    if name not in root:
        return
    existing = read_target_metadata(root[name], label=f"build [{name}]").get("target")
    declared = (
        validate_target_metadata("target", target_metadata["target"], label=f"build [{name}]")
        if target_metadata is not None
        else None
    )
    if existing is not None and existing != declared:
        _declaration_error(name, "target_metadata differs from the existing declaration; choose a new output path.")
    if read_inventory(root).entry_for(name, "tracks") is not None:
        tracks = resolve(store_path_of(root), name, "tracks").dataset()
        for column in tracks.data_vars:
            if tracks[column].attrs.get(ROLE_ATTR) == ROLE_STRAND:
                existing_strands = dict(zip(tracks[TRACKS.dim].values, tracks[column].values, strict=True))
                if existing_strands != track_strands:
                    _declaration_error(
                        name, "track_strands differs from the existing declaration; choose a new output path."
                    )


def _region_frame(regions: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read BED coordinates or copy an explicit chromosome/start/end table."""
    if isinstance(regions, pd.DataFrame):
        if set(regions.columns) != {"chromosome", "start", "end"} or regions.columns.has_duplicates:
            _declaration_error("regions", "DataFrame must have exactly chromosome, start and end columns.")
        windows = regions.rename(columns={"chromosome": "chrom"}).copy()
    else:
        windows = pd.read_csv(
            regions,
            sep="\t",
            comment="#",
            header=None,
            usecols=[0, 1, 2],
            names=["chrom", "start", "end"],
            dtype={"chrom": str},
        )
    if windows.empty:
        _declaration_error("regions", "No regions supplied.")
    for column in ("start", "end"):
        if not pd.api.types.is_integer_dtype(windows[column]) or windows[column].isna().any():
            _declaration_error("regions", f"{column} must contain non-missing integer coordinates.")
    if (
        not windows["chrom"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
        or (windows["start"] < 0).any()
        or (windows["end"] <= windows["start"]).any()
    ):
        _declaration_error("regions", "Require nonempty chromosome names and 0 <= start < end.")
    return windows


def _add_timing(timings: dict[str, float] | None, key: str, started: float) -> None:
    """Accumulate elapsed wall seconds without requiring instrumentation from callers."""
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + time.perf_counter() - started


def _prepare_windows(
    windows: pd.DataFrame, chrom_lengths: Mapping[str, int], L: int, shift_pad: int, *, name: str
) -> pd.DataFrame:
    """Vectorize the scalar adjustment/clip contracts for validated region rows.

    Direct FASTA names win over chr/nochr aliases. Equal-length intervals deliberately
    bypass central clipping, as in ``adjust_sequence_to_length``; wide clipping still
    applies and raises for non-overlapping windows. Filtering never changes row order.
    """
    resolved = {}
    for chrom in windows["chrom"].unique():
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        resolved[chrom] = chrom if chrom in chrom_lengths else alt if alt in chrom_lengths else None
    actual_chroms = windows["chrom"].map(resolved)
    known = actual_chroms.notna().to_numpy()
    for chrom, start, end in windows.loc[~known, ["chrom", "start", "end"]].itertuples(index=False, name=None):
        logger.warning(f"[{name}] Skipping window {chrom}:{start}-{end} - chromosome not in FASTA")

    selected = windows.loc[known]
    chroms = actual_chroms.to_numpy()[known]
    # BED integers can exceed int64. Retain Python-integer arithmetic for that rare
    # case rather than wrapping coordinates during centering or flank expansion.
    limit = np.iinfo(np.int64)
    margin = L + 2 * shift_pad
    extreme = bool(len(selected)) and any(
        int(selected[column].max()) > limit.max - margin or int(selected[column].min()) < limit.min + margin
        for column in ("start", "end")
    )
    dtype = object if extreme or any(length > limit.max - margin for length in chrom_lengths.values()) else np.int64
    starts = selected["start"].to_numpy(dtype=dtype)
    ends = selected["end"].to_numpy(dtype=dtype)
    lengths = np.asarray([chrom_lengths[chrom] for chrom in chroms], dtype=dtype)
    current_lengths = ends - starts
    equal = current_lengths == L
    delta = current_lengths - L
    # Extension rounds toward zero, not floor: odd surplus fill belongs on the right.
    full_starts = starts + np.where(delta >= 0, delta // 2, -((-delta) // 2))
    full_ends = full_starts + L
    left_pads = np.where(equal, 0, np.maximum(-full_starts, 0))
    right_pads = np.where(equal, 0, np.maximum(full_ends - lengths, 0))
    new_starts = full_starts + left_pads
    new_ends = full_ends - right_pads
    valid = equal | ((lengths > 0) & (new_ends > new_starts))
    # Only exceptional rows need the scalar path (and its existing diagnostics).
    for index in np.flatnonzero(~valid):
        adjust_sequence_to_length(str(chroms[index]), int(starts[index]), int(ends[index]), L, int(lengths[index]))

    wide_full_starts = full_starts - shift_pad
    wide_full_ends = full_starts + L + shift_pad
    wide_left_pads = np.maximum(-wide_full_starts, 0)
    wide_right_pads = np.maximum(wide_full_ends - lengths, 0)
    wide_starts = wide_full_starts + wide_left_pads
    wide_ends = wide_full_ends - wide_right_pads
    bad_wide = valid & ((lengths < 1) | (wide_ends <= wide_starts))
    if bad_wide.any():
        index = int(np.flatnonzero(bad_wide)[0])
        clip_window_to_chromosome(int(wide_full_starts[index]), int(wide_full_ends[index]), int(lengths[index]))

    filtered_count = len(windows) - int(valid.sum())
    if filtered_count:
        logger.info(f"[{name}] Filtered out {filtered_count} windows that couldn't be adjusted")
    if not valid.any():
        _declaration_error(name, "no valid windows after adjustment")
    prepared = pd.DataFrame(
        {
            "chrom": chroms[valid],
            "start": new_starts[valid],
            "end": new_ends[valid],
            "left_pad": left_pads[valid],
            "right_pad": right_pads[valid],
            "wide_start": wide_starts[valid],
            "wide_end": wide_ends[valid],
            "wide_left_pad": wide_left_pads[valid],
            "wide_right_pad": wide_right_pads[valid],
            "orig_start": starts[valid],
            "orig_end": ends[valid],
        }
    )
    if dtype is object:
        # Filtered outliers must not leave ordinary coordinates as object annotations.
        # Narrow only representable survivors, preserving exact oversized integers.
        for column in prepared.columns.drop("chrom"):
            values = prepared[column]
            if limit.min <= values.min() and values.max() <= limit.max:
                prepared[column] = values.astype(np.int64)
    return prepared


def _compute_target_windows(
    starts: np.ndarray,
    ends: np.ndarray,
    left_pads: np.ndarray,
    right_pads: np.ndarray,
    seq_length: int,
    target_length: int,
    offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Array form of ``compute_target_window`` with one prevalidated target-bounds offset."""
    full_starts = starts - left_pads
    assert np.all(full_starts + seq_length == ends + right_pads), "Inconsistent window geometry"
    t0 = full_starts + offset
    t1 = t0 + target_length
    tgt_starts = np.maximum(t0, starts)
    tgt_ends = np.minimum(t1, ends)
    return tgt_starts, tgt_ends, np.maximum(0, tgt_starts - t0), np.maximum(0, t1 - tgt_ends)


def write_species(
    root: zarr.Group,
    name: str,
    fasta_path: str,
    bed_path: str | Path | pd.DataFrame,
    bigwigs: dict,
    L: int,  # length of the stored sequence window
    bin_size: int | None,  # size of each target bin; None (with target_length None) -> one bin per BED region
    B: int,  # batch size
    target_length: int | None = None,  # central region to score; None -> full window L (or BED region, see below)
    chunk_size: int | None = None,
    agg_name: Literal["mean", "sum"] = "mean",
    store_seq_onehot: bool = False,
    n_workers: int = 1,
    chrom_mapping: dict | None = None,
    alignment_dir: Path | None = None,
    other_species: list[str] | None = None,
    shift_pad: int = 0,  # flank bases stored on each side of L, for Dataset-side stochastic shift
    target_alignment: TargetAlignment = "bin_grid",
    target_metadata: Mapping[str, TargetMetadata] | None = None,
    track_strands: Mapping[str, str] | None = None,
    *,
    timings: dict[str, float] | None = None,
) -> None:
    """Build one species, preserving absent declarations as unknown with a warning.

    ``target_metadata`` declares the ``target`` array using the shared metadata schema.
    ``track_strands`` maps every bigWig track ID to ``+``, ``-``, or ``.`` (unstranded).
    Neither target kind nor strandedness is inferred from values or storage dtype.
    Run with exclusive store access. Resolved declarations must agree with an existing build.
    ``bed_path`` also accepts a coordinate-only DataFrame with chromosome/start/end columns.
    Signal extraction always uses exact, bounded pybigtools reads.
    ``timings`` accumulates wall-clock seconds across calls. ``bigwig_read`` includes
    worker orchestration and result assembly; ``annotation_publication`` includes
    the validation performed internally by publication. ``total`` includes all work
    on successful builds; components are not required to sum to it.
    """
    total_started = time.perf_counter()
    stage_started = total_started
    for field, value in {
        "sequence_length": L,
        "batch_size": B,
        "n_workers": n_workers,
        "chunk_size": 8 if chunk_size is None else chunk_size,
    }.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            _declaration_error(name, f"{field} must be a positive integer.")
    if isinstance(shift_pad, bool) or not isinstance(shift_pad, int):
        _declaration_error(name, "shift_pad must be a non-negative integer.")
    for field, value in {"bin_size": bin_size, "target_length": target_length}.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            _declaration_error(name, f"{field} must be a positive integer when supplied.")
    if agg_name not in ("mean", "sum"):
        _declaration_error(name, "aggregation_method must be 'mean' or 'sum'.")
    if not isinstance(bigwigs, Mapping) or not bigwigs:
        _declaration_error(name, "bigwigs must be a nonempty mapping of track names to paths.")
    if not isinstance(name, str) or not name or "/" in name or name in (".", ".."):
        _declaration_error(str(name), "species must be a nonempty group name, not a path.")
    if any(not isinstance(track, str) or not track.strip() for track in bigwigs):
        _declaration_error(name, "bigwig track names must be nonempty strings.")
    target_metadata, track_strands = _resolve_declarations(name, bigwigs, target_metadata, track_strands)
    _check_existing_declarations(root, name, target_metadata, track_strands)
    windows = _region_frame(bed_path)
    region_source = "DataFrame" if isinstance(bed_path, pd.DataFrame) else str(bed_path)

    # Open FASTA to get chromosome lengths
    logger.debug(f"[{name}] opening FASTA: {fasta_path}")
    with Fasta(fasta_path) as fa:
        chrom_lengths = {chrom_name: len(fa[chrom_name]) for chrom_name in fa.keys()}

    # Target region resolution. Three cases:
    #   1. Neither bin_size nor target_length given -> BED-region mode: score
    #      accessibility over each original BED region as a single bin (T=1).
    #      The stored sequence is still the full L window.
    #   2. bin_size given, target_length omitted -> central full-window binning
    #      (target_length defaults to L), unchanged from before.
    #   3. both given -> central target_length sub-window binned at bin_size.
    bed_region_mode = bin_size is None and target_length is None
    if target_alignment not in ("bin_grid", "bp_centered"):
        msg = f"Invalid target_alignment={target_alignment!r}; choose 'bin_grid' or 'bp_centered'."
        logger.error(msg)
        raise ValueError(msg)
    if bed_region_mode:
        T = 1
        logger.info(f"[{name}] No bin_size/target_length given - scoring accessibility per BED region (T=1)")
    else:
        if bin_size is None:
            msg = f"[{name}] bin_size is required when target_length={target_length} is set"
            logger.error(msg)
            raise ValueError(msg)
        if target_length is None:
            target_length = L
        if not (0 < target_length <= L):
            msg = f"[{name}] target_length={target_length} must satisfy 0 < target_length <= L={L}"
            logger.error(msg)
            raise ValueError(msg)
        target_offset, _ = target_bounds(L, target_length, bin_size, target_alignment)
        T = target_length // bin_size

    chunk_size = 8 if chunk_size is None else chunk_size

    if shift_pad < 0:
        msg = f"[{name}] shift_pad={shift_pad} must be >= 0"
        logger.error(msg)
        raise ValueError(msg)
    L_wide = L + 2 * shift_pad

    windows_df = _prepare_windows(windows, chrom_lengths, L, shift_pad, name=name)
    chroms = windows_df["chrom"].tolist()
    starts = windows_df["start"].values
    ends = windows_df["end"].values
    left_pads = windows_df["left_pad"].values
    right_pads = windows_df["right_pad"].values
    # Wide (L_wide) window actually written to "seq"; unused when shift_pad == 0.
    wide_starts = windows_df["wide_start"].values
    wide_ends = windows_df["wide_end"].values
    wide_left_pads = windows_df["wide_left_pad"].values
    wide_right_pads = windows_df["wide_right_pad"].values

    # Target coordinates: the genomic region whose bigWig signal is binned.
    # The sequence is always stored over the full L window; only the target
    # region differs by mode.
    if bed_region_mode:
        # Score the original BED region exactly (one bin, no synthetic padding).
        tgt_starts = windows_df["orig_start"].values
        tgt_ends = windows_df["orig_end"].values
        tgt_left_pads = np.zeros(len(windows_df), dtype=int)
        tgt_right_pads = np.zeros(len(windows_df), dtype=int)
    else:
        # Central `target_length` slice of each stored window. When
        # target_length == L these equal the full-window coords, leaving the
        # default binning unchanged.
        tgt_starts, tgt_ends, tgt_left_pads, tgt_right_pads = _compute_target_windows(
            starts, ends, left_pads, right_pads, L, target_length, target_offset
        )

    N, F = len(windows_df), len(bigwigs)
    row_bytes = L_wide * (NUM_BASES * np.dtype("float32").itemsize if store_seq_onehot else np.dtype("int8").itemsize)
    target_row_bytes = T * F * np.dtype("float32").itemsize
    # Track-worker results coexist with the assembled target batch.
    buffer_bytes = min(B, N) * (row_bytes + 2 * target_row_bytes + T)
    memory_store = store_path_of(root).startswith("memory://")
    if memory_store:
        # Allow for compressed-store writes and annotation/hash construction, not just input buffers.
        buffer_bytes += 2 * N * (row_bytes + target_row_bytes + np.dtype("<U64").itemsize)
        buffer_bytes += int(windows_df.memory_usage(deep=True).sum())
    require_memory(
        buffer_bytes,
        what=f"[{name}] {'in-memory store and' if memory_store else ''} genomic build buffers",
        remedy="use Data.from_bigwigs(output=...) or reduce batch_size/region count",
    )
    logger.debug(
        f"[{name}] N={N} windows, L={L}, L_wide={L_wide}, T={T}, F={F}, batch={B}, chunk_size={chunk_size}, "
        f"workers={n_workers}, agg={agg_name}"
    )

    celltype_names = list(bigwigs.keys())  # Preserves dict order (Python 3.7+)
    logger.debug(f"[{name}] Cell types (n={F}): {', '.join(celltype_names)}")

    # Apply chromosome name mapping for stored IDs (e.g., NCBI accessions → UCSC names)
    id_chroms = [translate_chromosome_name(c, chrom_mapping or {}) for c in chroms]
    id_list = [f"{c}_{s}_{e}" for c, s, e in zip(id_chroms, starts, ends, strict=False)]
    duplicates = sorted({i for i, count in collections.Counter(id_list).items() if count > 1})
    if duplicates:
        msg = (
            f"[{name}] {len(duplicates)} window ID(s) occur more than once, e.g. {duplicates[:3]}; windows "
            "(after length adjustment) must be unique. Deduplicate the input regions before building."
        )
        logger.error(msg)
        raise ValueError(msg)

    _add_timing(timings, "window_preparation", stage_started)
    stage_started = time.perf_counter()
    # zarr v3 arrays
    stamp_schema_version(root)
    invalidate_validation(root)
    g = root.require_group(name)
    comp = Blosc(cname="zstd", clevel=5, shuffle=2)

    seq_shape: tuple[int, ...] = (N, L_wide, 4) if store_seq_onehot else (N, L_wide)
    seq_chunks: tuple[int, ...] = (chunk_size, L_wide, 4) if store_seq_onehot else (chunk_size, L_wide)
    seq_dtype = "float32" if store_seq_onehot else "int8"  # signed 8-bit for indices to allow -1 padding

    # Remove existing datasets if present
    if "seq" in g:
        del g["seq"]
    if "target" in g:
        del g["target"]
    if "similarity" in g:
        del g["similarity"]
    if "id" in g:
        del g["id"]

    max_len_id = 100
    # check if max_len_id is sufficient
    actual_max_len_id = max(len(id_str) for id_str in id_list)
    if actual_max_len_id > max_len_id:
        max_len_id = actual_max_len_id
        logger.warning(f"[{name}] Increasing max_len_id to {max_len_id} to accommodate longest ID")

    seq_arr = g.create_array("seq", shape=seq_shape, chunks=seq_chunks, dtype=seq_dtype, compressor=comp)
    seq_arr.attrs["shift_pad"] = shift_pad
    tgt_arr = g.create_array(
        "target", shape=(N, T, F), chunks=(chunk_size, T, min(512, F)), dtype="float32", compressor=comp
    )

    tgt_arr.attrs["target_mode"] = "bed_region" if bed_region_mode else "central_window"
    tgt_arr.attrs["target_length"] = target_length  # None in BED-region mode (per-region widths)
    tgt_arr.attrs["bin_size"] = bin_size  # None in BED-region mode (one bin per region)
    tgt_arr.attrs["target_alignment"] = None if bed_region_mode else target_alignment
    tgt_arr.attrs["sequence_length"] = L  # nominal input, excluding shift_pad flanks

    # Counts (N,) that accumulate as batches are processed. Stored in coords to
    # let the dataset reconstruct target_mask without reading back the full target array.
    all_tgt_n_left_invalid = np.zeros(N, dtype=np.int32)
    all_tgt_n_right_invalid = np.zeros(N, dtype=np.int32)
    _add_timing(timings, "storage_setup", stage_started)

    logger.debug(f"[{name}] Starting processing with {n_workers} workers")

    with ExitStack() as resources:
        stage_started = time.perf_counter()
        fa = resources.enter_context(closing(Fasta(fasta_path)))
        _add_timing(timings, "sequence_extraction", stage_started)
        stage_started = time.perf_counter()
        pool = resources.enter_context(mp.Pool(processes=n_workers)) if n_workers > 1 else None
        _add_timing(timings, "bigwig_read", stage_started)
        for i in range(0, N, B):
            batch_start = time.perf_counter()
            j = min(i + B, N)
            b = j - i

            # Sequences (single-threaded, fast enough)
            seq_time_start = time.perf_counter()
            if store_seq_onehot:
                seq_batch = np.zeros((b, L_wide, 4), dtype=np.float32)
            else:
                seq_batch = np.zeros((b, L_wide), dtype=np.uint8)

            for k in range(b):
                c = chroms[i + k]
                # Sequence is extracted over the wide (L_wide) window, not the
                # central L window used for coords/targets.
                s = int(wide_starts[i + k])
                e = int(wide_ends[i + k])
                lpad = int(wide_left_pads[i + k])
                rpad = int(wide_right_pads[i + k])

                try:
                    sseq = str(fa[c][s:e].seq)
                except KeyError as err:
                    msg = f"[{name}] FASTA missing contig '{c}'"
                    logger.error(msg)
                    raise ValueError(msg) from err

                chrom_len = chrom_lengths[c]
                # when chromosome is shorter than L_wide, use N padding
                # otherwise use . padding (i.e., when window is at chrom ends)
                use_n_padding = s == 0 and e == chrom_len and (lpad > 0 or rpad > 0)
                pad_char = "N" if use_n_padding else "."

                if lpad > 0 or rpad > 0:
                    sseq = (pad_char * lpad) + sseq + (pad_char * rpad)

                if len(sseq) != L_wide:
                    msg = f"[{name}] Length mismatch for {c}:{s}-{e}: got {len(sseq)}, expected {L_wide}"
                    logger.error(msg)
                    raise ValueError(msg)

                if store_seq_onehot:
                    seq_indices = seq_to_indices(sseq)
                    seq_batch[k] = to_one_hot(seq_indices)
                else:
                    seq_batch[k] = seq_to_indices(sseq)

            seq_time = time.perf_counter() - seq_time_start
            _add_timing(timings, "sequence_extraction", seq_time_start)

            # BigWigs (parallelized)
            bw_time_start = time.perf_counter()

            # BigWig signal is binned over the central target region, not the
            # full stored window (which may include flanking context / padding).
            batch_chroms = chroms[i:j]
            batch_starts = tgt_starts[i:j]
            batch_ends = tgt_ends[i:j]
            batch_lpads = tgt_left_pads[i:j]
            batch_rpads = tgt_right_pads[i:j]

            # Prepare args for parallel workers. The worker's `L` argument is only
            # used to zero padded bins; in BED-region mode there is no synthetic
            # padding (pads are 0), so the stored L is a harmless placeholder.
            worker_target_len = L if bed_region_mode else target_length
            bw_paths = list(bigwigs.values())
            worker_args = [
                (
                    bw_path,
                    batch_chroms,
                    batch_starts,
                    batch_ends,
                    batch_lpads,
                    batch_rpads,
                    T,
                    worker_target_len,
                    agg_name,
                )
                for bw_path in bw_paths
            ]

            # Read all bigwigs in parallel
            if pool is not None:
                results = pool.starmap(read_bigwig_for_windows, worker_args)
            else:
                # Single-threaded fallback
                results = [read_bigwig_for_windows(*args) for args in worker_args]

            # Assemble results.  All tracks share the same geometric target_mask
            # (derived purely from window padding — query failures raise, so they
            # never produce False in the mask).  Intersect across tracks so the
            # final mask is consistent when per-track masks differ at boundary bins.
            tgt_batch = np.zeros((b, T, F), dtype=np.float32)
            batch_mask = np.ones((b, T), dtype=bool)

            for f_idx, (track_targets, track_mask) in enumerate(results):
                tgt_batch[:, :, f_idx] = track_targets
                batch_mask &= track_mask

            # Compute per-window invalid bin counts from batch_mask.
            # The sequence annotation represents contiguous invalid edge runs, so fail
            # loudly if a returned mask ever violates that geometry.
            for k, window_mask in enumerate(batch_mask):
                valid_bins = np.flatnonzero(window_mask)
                if valid_bins.size == 0:
                    all_tgt_n_left_invalid[i + k] = T
                    all_tgt_n_right_invalid[i + k] = 0
                    continue

                first_valid = int(valid_bins[0])
                last_valid_excl = int(valid_bins[-1]) + 1
                if not window_mask[first_valid:last_valid_excl].all():
                    msg = f"[{name}] target mask for row {i + k} has non-contiguous valid bins"
                    logger.error(msg)
                    raise ValueError(msg)
                all_tgt_n_left_invalid[i + k] = first_valid
                all_tgt_n_right_invalid[i + k] = T - last_valid_excl

            bw_time = time.perf_counter() - bw_time_start
            _add_timing(timings, "bigwig_read", bw_time_start)
            # Write
            write_time_start = time.perf_counter()
            seq_arr[i:j] = seq_batch
            tgt_arr[i:j] = tgt_batch
            write_time = time.perf_counter() - write_time_start
            _add_timing(timings, "array_writes", write_time_start)

            batch_time = time.perf_counter() - batch_start

            if ((i // B) % 1) == 0:  # Log every batch
                logger.debug(
                    f"[{name}] wrote {j}/{N} "
                    f"(total:{batch_time:.1f}s = seq:{seq_time:.1f}s + bw:{bw_time:.1f}s + write:{write_time:.1f}s)"
                )
        stage_started = time.perf_counter()
    _add_timing(timings, "bigwig_read", stage_started)

    stage_started = time.perf_counter()
    # Sequence coords — includes target-invalidity counts so the dataset can
    # reconstruct target_mask without re-reading the target array.
    coords = pd.DataFrame(
        {
            "chromosome": id_chroms,
            "start": starts,
            "end": ends,
            "id": id_list,
            "left_pad": left_pads,
            "right_pad": right_pads,
            "wide_left_pad": wide_left_pads,
            "wide_right_pad": wide_right_pads,
            # Number of edge-bins invalid due to target-window padding.
            # A bin is invalid if its conceptual span falls partly or fully outside
            # the real genomic region.  All-valid datasets have these as zero.
            "tgt_n_left_invalid": all_tgt_n_left_invalid,
            "tgt_n_right_invalid": all_tgt_n_right_invalid,
        }
    )

    # Add ID array to zarr to match coords for data verification whenever subsetting & potentially plotting.
    # Written before the sequence annotation: it is validated against this array in full.
    id_arr = g.create_array(
        "id",
        shape=(N,),
        chunks=(chunk_size,),
        dtype=f"U{max_len_id}",
        compressor=comp,
    )
    id_arr[:] = np.array(id_list, dtype=f"U{max_len_id}")
    id_arr.attrs["description"] = "Window identifiers aligned row-for-row with the sequence annotation"
    logger.info(f"[{name}] Added id array: shape={id_arr.shape}")
    _add_timing(timings, "id_writing", stage_started)

    stage_started = time.perf_counter()
    store_path = store_path_of(root)
    sequences_entry = publish_frame(
        store_path,
        name,
        "sequences",
        coords,
        description=f"Windows from {region_source} ({L} bp).",
        variables=SEQUENCE_VARIABLE_DESCRIPTIONS,
        produced_by="regrex.data.preparation.zarr_build.write_species",
        provenance={
            "fasta": str(fasta_path),
            "bed": region_source,
            "regions_sha256": hashlib.sha256(pd.util.hash_pandas_object(windows, index=False).values).hexdigest(),
            "bigwigs": {track: str(path) for track, path in bigwigs.items()},
            "sequence_length": L,
            "bin_size": bin_size,
            "target_length": target_length,
            "target_alignment": None if bed_region_mode else target_alignment,
            "shift_pad": shift_pad,
            "aggregation_method": agg_name,
            "bigwig_backend": "pybigtools",
            "batch_size": B,
            "n_workers": n_workers,
            "chunk_size": chunk_size,
            "chrom_mapping": dict(chrom_mapping or {}),
            "store_seq_onehot": store_seq_onehot,
        },
    )
    logger.info(f"[{name}] published sequence annotation: {sequences_entry.path}")

    tracks = pd.DataFrame({"track_id": celltype_names})
    track_variables = {}
    if track_strands is not None:
        tracks["strand"] = [track_strands[track_id] for track_id in celltype_names]
        track_variables["strand"] = VariableInfo("Track strand declared in build configuration.", role=ROLE_STRAND)
    tracks_entry = publish_frame(
        store_path,
        name,
        "tracks",
        tracks,
        description=f"Tracks from {F} bigWig files.",
        variables=track_variables,
        produced_by="regrex.data.preparation.zarr_build.write_species",
        provenance={
            "track_sources": [
                {"track_id": str(track_id), "bigwig": str(bigwig_path)} for track_id, bigwig_path in bigwigs.items()
            ]
        },
    )
    logger.info(f"[{name}] published tracks annotation: {tracks_entry.path}")
    if target_metadata is not None:
        publish_target_metadata(store_path, name, target_metadata)
    _add_timing(timings, "annotation_publication", stage_started)

    if alignment_dir and other_species:
        logger.info(f"[{name}] Adding cross-species similarity...")

        # Initialize similarity matrix
        n_other = len(other_species)
        similarity_matrix = np.zeros((N, n_other), dtype=np.float32)

        # Build mapping from window_id to zarr index
        window_to_idx = {row["id"]: idx for idx, row in coords.iterrows()}

        # Load alignment CSVs for each target species
        for target_idx, target_sp in enumerate(other_species):
            csv_file = alignment_dir / f"{name}_to_{target_sp}_paired_aligned_bp_best_only.csv"

            if not csv_file.exists():
                logger.warning(f"[{name}] Missing alignment CSV: {csv_file}")
                continue

            logger.debug(f"[{name}]   Loading {csv_file.name}...")
            align_df = pd.read_csv(csv_file)

            matched = 0
            for _, row in align_df.iterrows():
                source_window = row["source_window"]

                # If this species has chromosome mapping, the source_window
                # will have HAL names but coords has FASTA names
                # So we need to remap source_window to match coords
                if chrom_mapping:
                    parts = source_window.rsplit("_", 2)
                    if len(parts) == 3:
                        chrom, start, end = parts[0], parts[1], parts[2]
                        mapped_chrom = translate_chromosome_name(chrom, chrom_mapping)
                        source_window = f"{mapped_chrom}_{start}_{end}"

                # Look up zarr index
                if source_window in window_to_idx:
                    zarr_idx = window_to_idx[source_window]
                    similarity_matrix[zarr_idx, target_idx] = row["aligned_percent"]
                    matched += 1

            # Log statistics
            n_aligned = (similarity_matrix[:, target_idx] > 0).sum()
            mean_sim = (
                similarity_matrix[similarity_matrix[:, target_idx] > 0, target_idx].mean() if n_aligned > 0 else 0
            )
            logger.info(f"[{name}]   → {target_sp}: {n_aligned:,}/{N:,} aligned (mean: {mean_sim:.2f}%)")

        # Create similarity array in zarr
        sim_arr = g.create_array(
            "similarity",
            shape=(N, n_other),
            chunks=(chunk_size, n_other),
            dtype="float32",
            compressor=comp,
        )
        sim_arr[:] = similarity_matrix
        sim_arr.attrs["target_species"] = other_species
        sim_arr.attrs["description"] = "Cross-species similarity percentages (aligned_percent from alignments)"
        logger.info(f"[{name}] Added similarity array: shape={sim_arr.shape}")
    _add_timing(timings, "total", total_started)


def build_from_cfg(cfg: dict, *, timings: dict[str, float] | None = None) -> None:
    """Build configured species, aggregating stage timings and including preflight in total.

    The same timing dictionary is forwarded to each species; nested species totals
    are counted once. See :func:`write_species` for stage and validation boundaries.
    """
    total_started = time.perf_counter()
    previous_total = timings.get("total", 0.0) if timings is not None else 0.0
    # Preflight every species before creating the output or replacing any arrays.
    declarations = {
        sp: _resolve_declarations(sp, spec["bigwigs"], spec.get("target_metadata"), spec.get("track_strands"))
        for sp, spec in cfg["species"].items()
    }
    out_root = Path(cfg["out_zarr"])
    alignment_dir = cfg.get("alignment_dir", None)
    if alignment_dir:
        alignment_dir = Path(alignment_dir)

    root = zarr.open_group(str(out_root), mode="a")
    for sp, (metadata, strands) in declarations.items():
        _check_existing_declarations(root, sp, metadata, strands)
    L = int(cfg["sequence_length"])  # TODO: add validation
    # bin_size and target_length are both optional. When neither is given, the
    # bigWig signal is scored as a single bin over each original BED region
    # (sequence length is still controlled by sequence_length). When only
    # bin_size is given, target_length defaults to the full window L.
    bin_size = cfg.get("bin_size", None)
    bin_size = int(bin_size) if bin_size is not None else None
    target_length = cfg.get("target_length", None)
    target_length = int(target_length) if target_length is not None else None
    B = int(cfg.get("batch_size", 64))
    chunk_size = int(cfg.get("chunk_size", 8))
    agg_name = str(cfg.get("aggregation_method", "mean"))  # type: ignore
    if agg_name not in ["mean", "sum"]:
        msg = f"Invalid aggregation_method: {agg_name}. Only 'mean' and 'sum' are currently supported."
        logger.error(msg)
        raise ValueError(msg)
    store_seq_onehot = bool(cfg.get("store_seq_onehot", False))
    n_workers = int(cfg.get("n_workers", 1))
    shift_pad = int(cfg.get("shift_pad", 0))

    for sp, spec in cfg["species"].items():
        # Load species-specific chromosome mapping if provided
        chrom_mapping_file = spec.get("chrom_mapping")
        chrom_mapping = load_chromosome_mapping(chrom_mapping_file)

        other_species = [s for s in cfg["species"] if s != sp] if alignment_dir else None

        write_species(
            root=root,
            name=sp,
            alignment_dir=alignment_dir,
            other_species=other_species,
            fasta_path=spec["fasta"],
            bed_path=spec["bed"],
            bigwigs=spec["bigwigs"],
            L=L,
            bin_size=bin_size,
            target_length=target_length,
            B=B,
            chunk_size=chunk_size,
            agg_name=agg_name,  # type: ignore
            store_seq_onehot=store_seq_onehot,
            n_workers=n_workers,
            chrom_mapping=chrom_mapping,
            shift_pad=shift_pad,
            target_alignment=cfg.get("target_alignment", "bin_grid"),
            target_metadata=declarations[sp][0],
            track_strands=declarations[sp][1],
            timings=timings,
        )
    if timings is not None:
        timings["total"] = previous_total + time.perf_counter() - total_started


@hydra.main(version_base=None, config_path=_config_path(), config_name="data_preprocess")
def main(cfg: DictConfig):
    # Access the preprocess config
    preprocess_cfg = cfg.preprocess

    # Convert to dict if needed (OmegaConf -> dict)
    build_from_cfg(OmegaConf.to_container(preprocess_cfg, resolve=True))
    logger.info("Done.")


if __name__ == "__main__":
    main()
