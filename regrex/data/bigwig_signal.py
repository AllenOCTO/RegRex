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

import pyBigWig
import yaml

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_SUMMARY_METHODS = ("mean", "max")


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

    def summarize(self, name: str, chrom: str, start: int, end: int, summary: str) -> float | None:
        """Summarize one track's signal over ``chrom:start-end``.

        Returns the interval ``summary`` (``"mean"`` or ``"max"``) for track
        ``name``. Chromosome names are matched with and without a ``chr`` prefix.
        Returns ``None`` when the chromosome is absent from the track or the
        interval is empty/out of bounds (the row cannot be scored); an interval
        with no covered bases yields ``0.0`` (no signal).
        """
        if summary not in _SUMMARY_METHODS:
            msg = f"Unsupported bigWig summary '{summary}'. Expected one of {_SUMMARY_METHODS}."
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
        length = chroms[query_chrom]
        clipped_start = max(0, int(start))
        clipped_end = min(int(end), int(length))
        if clipped_end <= clipped_start:
            return None
        try:
            value = bw.stats(query_chrom, clipped_start, clipped_end, type=summary)[0]  # type: ignore[attr-defined]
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
    manifest_path = Path(path).expanduser()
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
    return {str(name): str(track_path) for name, track_path in tracks.items()}


def load_bigwig_reader(path: str | Path) -> BigWigSignalReader:
    """Build a :class:`BigWigSignalReader` from a YAML bigWig-track manifest."""
    return BigWigSignalReader(read_bigwig_tracks(path))
