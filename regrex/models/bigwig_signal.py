"""Oracle "model" that reads measured signal from per-cell-type bigWig tracks.

:class:`BigWigSignalModel` is not a neural network. Its predictions are the
measured bigWig signal at a genomic interval, one value per cell-type track.
It exists so measured accessibility (e.g. ATAC-seq) can be dropped into the
validated-enhancer evaluation as a ceiling baseline: its cell-type track names
map onto ``target_to_track`` exactly like a checkpoint model's, and the ranking
metrics compare a trained model against this measured oracle.

Because the signal is indexed by genomic coordinate rather than derived from
sequence, the sequence-based forward paths are unsupported; the evaluator scores
this model by coordinate lookup (see
:func:`regrex.evaluation.validated_enhancers.score_validated_enhancer_entry`).
"""

from __future__ import annotations

from pathlib import Path

import pyBigWig
import torch

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_SUMMARY_METHODS = ("mean", "max")


class BigWigSignalModel(BaseModel):
    """Score genomic intervals from a set of per-cell-type bigWig tracks.

    Parameters
    ----------
    tracks
        Mapping from cell-type/track name to a bigWig file path. The track
        names become :attr:`target_names` and are what ``target_to_track`` maps
        onto in an evaluation manifest.
    """

    def __init__(self, tracks: dict[str, str]):
        super().__init__()
        if not tracks:
            msg = "BigWigSignalModel requires at least one 'cell-type -> bigWig path' mapping."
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

    # -- BaseModel interface ----------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        """Unsupported: bigWig models are scored by coordinate lookup, not sequence."""
        raise NotImplementedError(
            "BigWigSignalModel has no sequence forward path; it is scored by genomic-coordinate lookup."
        )

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # noqa: ARG002
        """Unsupported: bigWig models are scored by coordinate lookup, not sequence."""
        raise NotImplementedError(
            "BigWigSignalModel has no sequence forward path; it is scored by genomic-coordinate lookup."
        )

    @property
    def target_names(self) -> list[str]:
        """Cell-type track names, one per bigWig file."""
        return self._track_names

    @property
    def input_length(self) -> int:
        """Not applicable — scoring queries genomic intervals directly."""
        return 1

    @property
    def bin_size(self) -> int:
        """Base pairs per output bin (scalar per-interval summary)."""
        return 1

    @property
    def output_bins(self) -> int:
        """Number of output bins (one scalar summary per track)."""
        return 1
