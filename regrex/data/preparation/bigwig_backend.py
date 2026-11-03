"""Bounded, exact bigWig extraction and shared conceptual-window geometry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    import pybigtools

logger = setup_logger(__name__)

# pybigtools.values returns float64 per-base data: one million bases cap each
# raw buffer at 8,000,000 bytes (~8 MB) per track worker. This is a conservative
# allocation guard, not a tuned optimum: batch_size bounds region count, not
# the length of one region. Targets and reduction indices use additional memory.
# Chunk boundaries never change bin boundaries or full-width mean denominators.
MAX_RAW_QUERY_BASES = 1_000_000


class WindowQuery(NamedTuple):
    """A contiguous run of fully biological bins in an input row."""

    row: int
    chrom: str
    start: int
    end: int
    first: int
    stop: int


def prepare_window_queries(
    chroms: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
    left_pads: Sequence[int],
    right_pads: Sequence[int],
    T: int,
    L: int,
) -> tuple[list[WindowQuery], np.ndarray]:
    """Preserve BED widths without padding; otherwise query only whole conceptual bins."""
    if L % T != 0:
        message = f"L={L} must be divisible by T={T}"
        logger.error(message)
        raise ValueError(message)
    bin_size = L // T
    mask = np.ones((len(chroms), T), dtype=bool)
    queries = []
    for row, chrom in enumerate(chroms):
        start, end = int(starts[row]), int(ends[row])
        left, right = int(left_pads[row]), int(right_pads[row])
        if left == 0 and right == 0:
            queries.append(WindowQuery(row, chrom, start, end, 0, T))
            continue
        first = math.ceil(left / bin_size)
        stop = (L - right) // bin_size
        mask[row, :first] = False
        mask[row, stop:] = False
        if first < stop:
            origin = start - left
            queries.append(WindowQuery(row, chrom, origin + first * bin_size, origin + stop * bin_size, first, stop))
    return queries, mask


def _resolve_query(query: WindowQuery, chroms: dict[str, int]) -> WindowQuery | None:
    """Resolve chromosome aliases, returning zeros for missing contigs and rejecting invalid spans."""
    chrom = query.chrom
    if chrom not in chroms:
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alt not in chroms:
            logger.warning("bigWig missing contig '%s' (and alt '%s') - returning zeros", chrom, alt)
            return None
        chrom = alt
    if not (0 <= query.start < query.end <= chroms[chrom]):
        message = (
            f"Invalid interval for {chrom}: start={query.start}, end={query.end}, chromLen={chroms[chrom]} "
            "(must satisfy 0 <= start < end <= chromLen)"
        )
        logger.error(message)
        raise ValueError(message)
    if (query.end - query.start) % (query.stop - query.first):
        message = f"Window length {query.end - query.start} not divisible by T={query.stop - query.first}"
        logger.error(message)
        raise ValueError(message)
    return query._replace(chrom=chrom)


def _validate_signal_records(bw: pybigtools.BBIRead, queries: list[WindowQuery]) -> None:
    """Reject nonfinite stored measurements in the queried biological spans.

    ``values(missing=0)`` in pybigtools 0.2.5 erases stored NaNs, so check the
    original records before either aggregation path. Merge overlapping queries
    within this construction batch to avoid repeatedly scanning their records.
    Stream records rather than allocating chromosome-sized arrays; gaps are valid.
    Queries must be sorted by chromosome and start.
    """
    spans: list[tuple[str, int, int]] = []
    for query in queries:
        if spans and spans[-1][0] == query.chrom and query.start <= spans[-1][2]:
            chrom, start, end = spans[-1]
            spans[-1] = (chrom, start, max(end, query.end))
        else:
            spans.append((query.chrom, query.start, query.end))
    for chrom, start, end in spans:
        for record_start, record_end, value in bw.records(chrom, start, end):
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite stored signal {value} at {chrom}:{record_start}-{record_end}.")


def read_pybigtools_queries(
    bw_path: str | Path,
    queries: list[WindowQuery],
    n_windows: int,
    T: int,
    agg_name: Literal["mean", "sum"],
    *,
    max_raw_query_bases: int = MAX_RAW_QUERY_BASES,
) -> np.ndarray:
    """Read exact float32 targets with construction-batched BED rows and bounded raw buffers.

    Scalar targets use ``average_over_bed(mean0/sum)`` on the caller's batch,
    scattering results back to input order. Profiles use unbinned raw values,
    summed in float64 across bounded chunks even when one bin exceeds the cap.
    Missing bases contribute zero and means divide by the full bin width.
    Only BigWigs are accepted; nonfinite stored records in queried spans raise.
    """
    import pybigtools

    if agg_name not in ("mean", "sum"):
        message = f"Unsupported agg_name '{agg_name}'. Only 'mean' and 'sum' are currently supported."
        logger.error(message)
        raise ValueError(message)
    if isinstance(max_raw_query_bases, bool) or not isinstance(max_raw_query_bases, int) or max_raw_query_bases < 1:
        message = "max_raw_query_bases must be a positive integer."
        logger.error(message)
        raise ValueError(message)
    targets = np.zeros((n_windows, T), dtype=np.float32)
    current: WindowQuery | None = None
    try:
        with closing(pybigtools.open(str(bw_path))) as bw:
            if not bw.is_bigwig:
                raise ValueError("Expected a BigWig signal track, not a BigBed interval file.")
            chroms = bw.chroms()
            resolved = []
            for current in queries:
                query = _resolve_query(current, chroms)
                if query is not None:
                    resolved.append(query)
            # Header-only bigWigs have no data index for Rust queries to traverse.
            # Check coverage, not signal sum: stored zero/cancelling values are not empty.
            # Resolve first so empty tracks still enforce coordinate validity.
            if bw.info()["summary"]["basesCovered"] == 0:
                return targets
            resolved.sort(key=lambda query: (query.chrom, query.start, query.end))
            # Validation reports its own precise span, not the last resolved window.
            current = None
            _validate_signal_records(bw, resolved)
            if T == 1:
                if not resolved:
                    return targets
                # Construction already limits rows via batch_size; no second BED-row ceiling.
                with NamedTemporaryFile(mode="w+", suffix=".bed") as bed:
                    for query in resolved:
                        bed.write(f"{query.chrom}\t{query.start}\t{query.end}\n")
                    bed.flush()
                    values = bw.average_over_bed(bed.name, names=None, stats="mean0" if agg_name == "mean" else "sum")
                    # The Rust iterator has no close method; drop it before deleting its BED on errors.
                    try:
                        for current in resolved:
                            targets[current.row, 0] = next(values)
                        sentinel = object()
                        if next(values, sentinel) is not sentinel:
                            raise ValueError("average_over_bed returned more results than BED rows")
                    finally:
                        del values
            else:
                for current in resolved:
                    n_bins = current.stop - current.first
                    bin_size = (current.end - current.start) // n_bins
                    totals = np.zeros(n_bins, dtype=np.float64)
                    for start in range(current.start, current.end, max_raw_query_bases):
                        end = min(start + max_raw_query_bases, current.end)
                        values = bw.values(current.chrom, start, end, missing=0.0)
                        # Include the partial bin at either chunk edge, without shortening its denominator.
                        relative_start = start - current.start
                        first_boundary = bin_size - relative_start % bin_size
                        offsets = np.concatenate(([0], np.arange(first_boundary, end - start, bin_size)))
                        bins = (relative_start + offsets) // bin_size
                        totals[bins] += np.add.reduceat(values, offsets, dtype=np.float64)
                    if agg_name == "mean":
                        totals /= bin_size
                    targets[current.row, current.first : current.stop] = totals
    except Exception as exc:
        location = "" if current is None else f" window {current.chrom}:{current.start}-{current.end}"
        message = f"BigWig query failed for '{bw_path}'{location}: {exc}"
        logger.error(message)
        raise RuntimeError(message) from exc
    return targets
