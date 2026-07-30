"""Read measured signal from per-cell-type bigWig tracks by genomic coordinate.

:class:`BigWigSignalReader` is a plain data reader — not a model. Given a mapping
of cell-type/track name to a bigWig file, it summarizes the measured signal
(e.g. ATAC-seq) over a genomic interval, one value per track. It backs the
bigWig-signal *oracle* baseline in the validated-enhancer evaluation, where the
measured accessibility is scored head-to-head against trained models (see
:class:`regrex.evaluation.score_source.BigWigScoreSource`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pyBigWig
import yaml

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

BIGWIG_SUMMARY_METHODS = ("mean", "max")
type BigWigSummary = Literal["mean", "max"]


def bigwig_bins_intervals(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    T: int,
    agg_name: Literal["mean", "sum"],
    require_chrom: bool = True,
    chroms: dict[str, int] | None = None,
) -> np.ndarray:
    """Bin sparse bigWig signal into equal-width bins over ``[start, end)``.

    Missing bases are treated as zero. Signal intervals are integrated by
    base-pair overlap, so ``mean`` divides by the full bin width rather than
    only the number of covered bases. This is the shared aggregation used by
    training-data preparation and validated-enhancer bigWig scoring.

    Args:
        bw: Open pyBigWig handle.
        chrom: Contig name, with automatic ``chr`` prefix fallback.
        start: Zero-based start of the genomic window.
        end: Zero-based exclusive end of the genomic window.
        T: Number of bins; must evenly divide the window length.
        agg_name: Aggregation to apply, either ``"mean"`` or ``"sum"``.
        require_chrom: Whether a missing contig raises ``ValueError``. When
            ``False``, a missing contig returns zeros.
        chroms: Optional cached mapping of contig names to lengths.

    Returns:
        Aggregated signal with shape ``(T,)`` and dtype ``float32``.
    """
    if agg_name not in ("mean", "sum"):
        msg = f"Unsupported agg_name '{agg_name}'. Only 'mean' and 'sum' are currently supported."
        logger.error(msg)
        raise ValueError(msg)

    if chroms is None:
        chroms = bw.chroms()
    if chrom not in chroms:
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alt in chroms:
            chrom = alt
        elif require_chrom:
            msg = f"bigWig missing contig '{chrom}' (and alt '{alt}')"
            logger.error(msg)
            raise ValueError(msg)
        else:
            logger.warning(
                "bigWig missing contig '%s' (and alt '%s') - returning zeros for %d bins. "
                "This may indicate a chromosome name mismatch or missing data.",
                chrom,
                alt,
                T,
            )
            return np.zeros(T, dtype=np.float32)

    chrom_len = chroms[chrom]
    if not (0 <= start < end <= chrom_len):
        msg = (
            f"Invalid interval for {chrom}: start={start}, end={end}, chromLen={chrom_len} "
            "(must satisfy 0 <= start < end <= chromLen)"
        )
        logger.error(msg)
        raise ValueError(msg)

    window_length = end - start
    if window_length % T != 0:
        msg = f"Window length {window_length} not divisible by T={T}"
        logger.error(msg)
        raise ValueError(msg)
    bin_size = window_length // T

    intervals = bw.intervals(chrom, start, end)
    if intervals is None:
        return np.zeros(T, dtype=np.float32)

    out = np.zeros(T, dtype=np.float32)
    for interval_start, interval_end, value in intervals:
        interval_start = max(int(interval_start), start)
        interval_end = min(int(interval_end), end)
        if interval_end <= interval_start:
            continue
        value = float(value)

        first_bin = (interval_start - start) // bin_size
        last_bin = (interval_end - start - 1) // bin_size
        if first_bin == last_bin:
            out[first_bin] += value * (interval_end - interval_start)
            continue

        first_bin_end = start + (first_bin + 1) * bin_size
        out[first_bin] += value * (first_bin_end - interval_start)
        if last_bin > first_bin + 1:
            out[first_bin + 1 : last_bin] += value * bin_size
        last_bin_start = start + last_bin * bin_size
        out[last_bin] += value * (interval_end - last_bin_start)

    if agg_name == "mean":
        out /= bin_size
    return out


class BigWigSignalReader:
    """Summarize genomic intervals from a set of per-cell-type bigWig tracks.

    Parameters
    ----------
    tracks
        Mapping from cell-type/track name to a bigWig file path. The track
        names become :attr:`track_names` and are what ``target_to_track`` maps
        onto in an evaluation manifest.
    """

    def __init__(self, tracks: dict[str, str]):
        if not tracks:
            msg = "BigWigSignalReader requires at least one 'cell-type -> bigWig path' mapping."
            logger.error(msg)
            raise ValueError(msg)
        self._track_names = list(tracks.keys())
        self._paths: dict[str, str] = {}
        for name, path in tracks.items():
            resolved = Path(path).expanduser()
            if not resolved.is_file():
                msg = f"bigWig track '{name}' path does not exist: {resolved}"
                logger.error(msg)
                raise FileNotFoundError(msg)
            self._paths[name] = str(resolved)
        self._handles: dict[str, object] = {}
        self._chroms: dict[str, dict[str, int]] = {}

    # -- signal lookup -----------------------------------------------------
    def _handle(self, name: str) -> object:
        """Return an open bigWig handle for ``name``, opening it on first use."""
        handle = self._handles.get(name)
        if handle is None:
            handle = pyBigWig.open(self._paths[name])
            self._handles[name] = handle
        return handle

    def _chrom_sizes(self, name: str) -> dict[str, int]:
        """Return ``name``'s chromosome sizes, caching the static per-file map."""
        chroms = self._chroms.get(name)
        if chroms is None:
            chroms = self._handle(name).chroms()  # type: ignore[attr-defined]
            self._chroms[name] = chroms
        return chroms

    def summarize(self, name: str, chrom: str, start: int, end: int, summary: BigWigSummary) -> float | None:
        """Summarize one track's signal over ``chrom:start-end``.

        ``mean`` uses :func:`bigwig_bins_intervals` with one bin, matching
        training-target preparation: uncovered bases contribute zero and the
        integrated signal is divided by the full genomic span. ``max`` uses the
        bigWig maximum over covered bases because a full-span denominator is not
        meaningful for an extremum. Chromosome names are matched with and
        without a ``chr`` prefix. Returns ``None`` for an absent chromosome or
        invalid/out-of-bounds interval; no covered bases yields ``0.0``.
        """
        if summary not in BIGWIG_SUMMARY_METHODS:
            msg = f"Unsupported bigWig summary '{summary}'. Expected one of {BIGWIG_SUMMARY_METHODS}."
            logger.error(msg)
            raise ValueError(msg)
        bw = self._handle(name)
        chroms = self._chrom_sizes(name)
        query_chrom = chrom
        if chrom not in chroms:
            alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
            if alt in chroms:
                query_chrom = alt
            else:
                return None
        start = int(start)
        end = int(end)
        if not (0 <= start < end <= chroms[query_chrom]):
            return None
        try:
            if summary == "mean":
                return float(
                    bigwig_bins_intervals(
                        bw,
                        query_chrom,
                        start,
                        end,
                        T=1,
                        agg_name="mean",
                        chroms=chroms,
                    )[0]
                )
            value = bw.stats(query_chrom, start, end, type="max")[0]  # type: ignore[attr-defined]
        except (RuntimeError, ValueError):
            return None
        return 0.0 if value is None else float(value)

    def close(self) -> None:
        """Close all open bigWig handles."""
        for handle in self._handles.values():
            handle.close()  # type: ignore[attr-defined]
        self._handles.clear()

    @property
    def track_names(self) -> list[str]:
        """Cell-type track names, one per bigWig file."""
        return self._track_names

    @property
    def num_tracks(self) -> int:
        """Number of bigWig tracks."""
        return len(self._track_names)


def read_bigwig_tracks(path: str | Path) -> dict[str, str]:
    """Read a ``{name: bigWig path}`` mapping from a YAML track manifest.

    The manifest is a YAML file with a ``tracks`` mapping of cell-type name to
    bigWig file path::

        tracks:
          Astrocyte: /data/atac/human/Astrocyte.bw
          Pvalb: /data/atac/human/Pvalb.bw

    Raises
    ------
    FileNotFoundError
        If the manifest file does not exist.
    ValueError
        If the manifest has no non-empty ``tracks`` mapping.
    """
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        msg = f"bigWig track manifest not found: {manifest_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)
    with open(manifest_path) as f:
        raw = yaml.safe_load(f)
    tracks = raw.get("tracks") if isinstance(raw, dict) else None
    if not isinstance(tracks, dict) or not tracks:
        msg = f"bigWig track manifest {manifest_path} must contain a non-empty 'tracks' mapping."
        logger.error(msg)
        raise ValueError(msg)
    resolved_tracks: dict[str, str] = {}
    for name, track_path in tracks.items():
        resolved = Path(str(track_path)).expanduser()
        if not resolved.is_absolute():
            resolved = manifest_path.parent / resolved
        resolved_tracks[str(name)] = str(resolved.resolve())
    return resolved_tracks


def load_bigwig_reader(path: str | Path) -> BigWigSignalReader:
    """Build a :class:`BigWigSignalReader` from a YAML bigWig-track manifest."""
    return BigWigSignalReader(read_bigwig_tracks(path))
