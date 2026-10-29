"""
High-level GenomicData class for model inference from genomic coordinates.

Provides a convenient wrapper that takes genomic regions (chr:start-end)
and genome FASTA files, fetches the sequences with appropriate genomic
context, and produces the same encoded tensors as
:class:`~regrex.data.inputs.sequence_data.SequenceData`.

Example
-------
>>> from regrex.data.inputs.genomic_data import GenomicData
>>> gd = GenomicData(
...     regions=["chr1:1000-2000", "chr2:5000-5500"],
...     genome_path="/path/to/hg38.fa",
...     model=my_model,
... )
>>> gd.integer_encoded.shape   # (2, my_model.input_length)
>>> gd.one_hot.shape           # (2, my_model.input_length, 4)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta

from regrex.data.inputs.base import BaseSequenceData
from regrex.utils.crop_geometry import centered_window_start
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_utils import fetch_sequence, parse_region

if TYPE_CHECKING:
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.models.base import BaseModel

logger = setup_logger(__name__)


def _centre_and_fetch(
    genome: Fasta,
    chrom: str,
    start: int,
    end: int,
    target_length: int,
) -> tuple[np.ndarray, int]:
    """Centre a region within *target_length* and fetch from genome.

    The region is centred within a window of *target_length* bp. Regions
    shorter than the window are extended equally on both sides with flanking
    genomic sequence; regions longer than the window are centre-cropped to
    *target_length*. Chromosome boundaries are respected: if the window extends
    past an edge the window is shifted to stay within [0, chrom_len).

    Parameters
    ----------
    genome
        Open ``pyfaidx.Fasta`` handle.
    chrom
        Chromosome name.
    start
        0-based start coordinate.
    end
        0-based, half-open end coordinate.
    target_length
        Desired total window length in bp.

    Returns
    -------
    tuple[numpy.ndarray, int]
        Integer-encoded sequence of shape ``(target_length,)`` and the 0-based genomic
        coordinate of its first position.
    """
    window_start = centered_window_start(start, end - start, target_length)
    # Chromosome-boundary policy for inference windows: shift the window inside the
    # chromosome so it holds real flanking sequence (no synthetic fill). The returned
    # ``window_start`` records where the fetched window actually begins.
    chrom_len = len(genome[chrom])
    if chrom_len < target_length:
        msg = f"Chromosome {chrom} ({chrom_len} bp) is shorter than input_length {target_length} bp."
        logger.error(msg)
        raise ValueError(msg)
    window_start = min(max(window_start, 0), chrom_len - target_length)
    return fetch_sequence(genome, chrom, window_start, window_start + target_length), window_start


class GenomicData(BaseSequenceData):
    """Batch of DNA sequences fetched from genomic coordinates.

    Accepts genomic regions as strings (``chr:start-end``) or via a
    :class:`pandas.DataFrame` with a coordinates column and optional
    assembly column (for multi-genome support).  Sequences are fetched
    from genome FASTA files, centred on the region, and extended with
    flanking genomic context up to *input_length*.

    The class exposes the same encoded-tensor interface as
    :class:`~regrex.data.inputs.sequence_data.SequenceData`:
    :attr:`integer_encoded`, :attr:`one_hot`, :attr:`padding_mask`, and
    :meth:`metadata`.

    Parameters
    ----------
    regions
        Genomic regions.  Can be:

        * A single string (``"chr1:1000-2000"``).
        * A list of region strings.
        * A :class:`pandas.DataFrame` with a column named by
          *coord_column* containing region strings.  If
          *assembly_column* is provided, each row specifies which
          genome assembly to use.
    genome_path
        Path to a genome FASTA file, **or** a dict mapping assembly
        names to FASTA paths (e.g.,
        ``{"hg38": "/genomes/hg38.fa", "mm10": "/genomes/mm10.fa"}``).
        When *regions* is a DataFrame with an assembly column, a dict
        is expected; when *regions* is a string or list, a single path
        suffices.
    input_length
        Target sequence length in base pairs (fetch window length).
    bin_size
        Bin size used for padding alignment. Defaults to 1.
    device
        Device that one-hot batches are moved to.
    coord_column
        Column name in the DataFrame that contains the region strings.
        Ignored when *regions* is a string or list.
    assembly_column
        Column name in the DataFrame that specifies the genome assembly
        per row.  Ignored when *regions* is a string or list, or when a
        single *genome_path* is given.

    Raises
    ------
    ValueError
        If inputs are inconsistent (e.g., assembly not found in
        *genome_path* dict, missing columns in DataFrame, or no valid
        sequences could be fetched).

    Examples
    --------
    Single genome:

    >>> gd = GenomicData("chr1:1000-2000", "/genomes/hg38.fa", input_length=196608)
    >>> gd.integer_encoded.shape
    torch.Size([1, 196608])

    Multi-genome with DataFrame:

    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "Coordinates": ["chr1:1000-2000", "chr2:500-800"],
    ...     "Species": ["hg38", "mm10"],
    ... })
    >>> gd = GenomicData(
    ...     df,
    ...     {"hg38": "/genomes/hg38.fa", "mm10": "/genomes/mm10.fa"},
    ...     input_length=196608,
    ...     assembly_column="Species",
    ... )
    """

    def __init__(
        self,
        regions: str | list[str] | pd.DataFrame,
        genome_path: str | Path | dict[str, str | Path],
        input_length: int,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        coord_column: str = "Coordinates",
        assembly_column: str | None = None,
    ) -> None:
        self._validate_geometry(input_length, bin_size)
        self._input_length = int(input_length)
        self._bin_size = int(bin_size)
        self._model_device = device

        # Normalise regions into a DataFrame
        if isinstance(regions, str):
            regions = [regions]
        if isinstance(regions, list):
            if not regions:
                msg = "At least one region must be provided."
                logger.error(msg)
                raise ValueError(msg)
            df = pd.DataFrame({coord_column: regions})
        elif isinstance(regions, pd.DataFrame):
            if coord_column not in regions.columns:
                msg = f"DataFrame must contain column '{coord_column}', found columns: {list(regions.columns)}"
                logger.error(msg)
                raise ValueError(msg)
            df = regions.copy()
        else:
            msg = f"regions must be a string, list of strings, or DataFrame, got {type(regions).__name__}."
            logger.error(msg)
            raise TypeError(msg)

        # Normalise genome_path into a dict
        if isinstance(genome_path, (str, Path)):
            genome_paths: dict[str, str | Path] = {"_default": genome_path}
        elif isinstance(genome_path, dict):
            genome_paths = genome_path
        else:
            msg = f"genome_path must be a path string or dict of paths, got {type(genome_path).__name__}."
            logger.error(msg)
            raise TypeError(msg)

        # Open genomes
        genomes: dict[str, Fasta] = {}
        try:
            for key, path in genome_paths.items():
                genomes[key] = Fasta(str(path))
                logger.info(f"Opened genome {key}: {path}")

            # Fetch sequences
            self._metadata_df, self._integer_encoded = self._fetch_all(df, genomes, coord_column, assembly_column)
        finally:
            for genome in genomes.values():
                genome.close()

    @classmethod
    def from_model(
        cls,
        regions: str | list[str] | pd.DataFrame,
        genome_path: str | Path | dict[str, str | Path],
        model: BaseModel,
        coord_column: str = "Coordinates",
        assembly_column: str | None = None,
    ) -> GenomicData:
        """Convenience constructor extracting input_length, bin_size, device from a model.

        Parameters
        ----------
        regions
            Genomic regions (string, list, or DataFrame).
        genome_path
            Path to genome FASTA or dict mapping assembly names to paths.
        model
            Model whose ``input_length``, ``bin_size`` and parameter
            device define the container geometry.
        coord_column
            Column name for region strings in a DataFrame.
        assembly_column
            Column name for assembly per row in a DataFrame.

        Returns
        -------
        :class:`GenomicData` bound to the model's geometry and device.
        """
        device = next(model.parameters()).device
        return cls(
            regions,
            genome_path,
            input_length=model.input_length,
            bin_size=model.bin_size,
            device=device,
            coord_column=coord_column,
            assembly_column=assembly_column,
        )

    # ------------------------------------------------------------------ #
    # Public properties
    # ------------------------------------------------------------------ #

    @property
    def original_lengths(self) -> list[int]:
        """Original region lengths (in bp) before extending to target_length."""
        return self._metadata_df["_original_length"].tolist()

    def __len__(self) -> int:
        """Number of successfully fetched sequences."""
        return len(self._integer_encoded)

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> GenomicData:
        """Return a new ``GenomicData`` with the selected rows.

        Slicing reuses the already-fetched integer tensor and metadata
        rather than re-opening the FASTA.
        """
        indices = self._normalize_index(key)
        instance = object.__new__(GenomicData)
        instance._input_length = self._input_length
        instance._bin_size = self._bin_size
        instance._model_device = self._model_device
        instance._integer_encoded = self._integer_encoded[indices].clone()
        instance._metadata_df = self._metadata_df.iloc[indices].copy()
        return instance

    # ------------------------------------------------------------------ #
    # Encoded views
    # ------------------------------------------------------------------ #

    @property
    def integer_encoded(self) -> torch.Tensor:
        """Integer-encoded sequences, shape ``(N, L)``.

        Returns
        -------
        ``torch.Tensor`` with dtype ``torch.int64``.
        """
        return self._integer_encoded

    def metadata(self) -> list[dict]:
        """Per-sequence metadata dictionaries.

        Each dict contains ``original_length``, ``target_length``,
        ``left_pad``, ``right_pad``, ``window_start``, ``window_end``, ``chrom``,
        ``start``, ``end``, and any extra columns from the input DataFrame.  Columns
        whose names overlap with the reserved keys are skipped (with a warning).

        ``window_start``/``window_end`` are the genomic coordinates of the fetched
        input window. ``left_pad``/``right_pad`` count the flanking genomic bases
        before and after the original region inside that window (``0`` for a region
        longer than the window); they are real sequence, not synthetic fill, and
        reflect any shift applied at a chromosome end.
        """
        reserved = {
            "original_length",
            "target_length",
            "left_pad",
            "right_pad",
            "window_start",
            "window_end",
            "chrom",
            "start",
            "end",
            "_original_length",
            "_chrom",
            "_start",
            "_end",
            "_window_start",
        }
        result = []
        tl = self._input_length
        for i in range(len(self)):
            row = self._metadata_df.iloc[i]
            orig = int(row["_original_length"])
            start = int(row["_start"])
            end = int(row["_end"])
            window_start = int(row["_window_start"])
            entry: dict = {
                "original_length": orig,
                "target_length": tl,
                "left_pad": max(start - window_start, 0),
                "right_pad": max(window_start + tl - end, 0),
                "window_start": window_start,
                "window_end": window_start + tl,
                "chrom": row["_chrom"],
                "start": start,
                "end": end,
            }
            self._merge_extra_metadata(entry, i, reserved)
            result.append(entry)
        return result

    def to_sequence_data(self) -> SequenceData:
        """Convert to a :class:`SequenceData` instance.

        This can be useful when downstream code specifically expects a
        ``SequenceData`` object.  The genomic metadata is preserved in
        the returned object's ``metadata_df``.
        """
        from regrex.data.inputs.sequence_data import SequenceData

        return SequenceData.from_integer_encoded(
            integer_encoded=self._integer_encoded.clone(),
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
            metadata_df=self._metadata_df,
        )

    def crop_to_regions(
        self,
        crop_size: int,
        indices: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Return (start, end) input slices that centre a crop on each original region.

        The crop is centred on the original region's position inside the fetched window
        (shared convention, see :mod:`regrex.utils.crop_geometry`) and then clamped to the
        window. For ``chr1:0-20`` fetched into a 100 bp window at a chromosome start the
        region occupies input positions ``[0, 20)``, so ``crop_to_regions(20)`` is ``(0, 20)``.

        Parameters
        ----------
        crop_size
            Fixed window size (in bp) to crop around each region centre.
        indices
            Optional subset of sequence indices to crop.  If ``None``,
            all sequences are included.

        Returns
        -------
        list of (crop_start, crop_end) tuples, one per requested sequence.

        Raises
        ------
        ValueError
            If *crop_size* is not positive or exceeds :attr:`input_length`.
        """
        if crop_size <= 0:
            msg = f"crop_size must be positive, got {crop_size}"
            logger.error(msg)
            raise ValueError(msg)
        if crop_size > self._input_length:
            msg = f"crop_size ({crop_size}) exceeds input_length ({self._input_length})"
            logger.error(msg)
            raise ValueError(msg)

        if indices is None:
            indices = list(range(len(self)))

        tl = self._input_length
        crops: list[tuple[int, int]] = []
        for i in indices:
            row = self._metadata_df.iloc[i]
            original_length = int(row["_original_length"])
            # Where the original region sits inside the fetched window (negative when the
            # region is longer than the window and was cropped). This uses the recorded
            # window origin, so chromosome-end shifts are honoured.
            region_start = int(row["_start"]) - int(row["_window_start"])
            crop_start = centered_window_start(region_start, original_length, crop_size)
            crop_start = min(max(crop_start, 0), tl - crop_size)
            crops.append((crop_start, crop_start + crop_size))
        return crops

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _fetch_all(
        self,
        df: pd.DataFrame,
        genomes: dict[str, Fasta],
        coord_column: str,
        assembly_column: str | None,
    ) -> tuple[pd.DataFrame, torch.Tensor]:
        """Fetch and encode all sequences from the DataFrame.

        Returns the filtered metadata DataFrame and stacked integer
        tensor.
        """
        encoded_sequences: list[torch.Tensor] = []
        valid_indices: list[int] = []
        chroms: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        original_lengths: list[int] = []
        window_starts: list[int] = []
        target_length = self._input_length
        warned_padded = False
        warned_cropped = False

        for i in range(len(df)):
            row = df.iloc[i]
            coord_str = row[coord_column]

            # Determine which genome to use
            if assembly_column is not None and assembly_column in df.columns:
                assembly = row[assembly_column]
                if assembly not in genomes:
                    logger.warning(
                        f"Skipping row {i}: assembly '{assembly}' not in provided genomes {list(genomes.keys())}"
                    )
                    continue
                genome = genomes[assembly]
            else:
                if "_default" in genomes:
                    genome = genomes["_default"]
                elif len(genomes) == 1:
                    genome = next(iter(genomes.values()))
                else:
                    msg = (
                        "Multiple genomes provided but no assembly_column specified. "
                        "Set assembly_column to map rows to genomes."
                    )
                    logger.error(msg)
                    raise ValueError(msg)

            try:
                chrom, start, end = parse_region(coord_str)
            except ValueError:
                logger.warning(f"Skipping row {i}: could not parse region '{coord_str}'")
                continue

            region_length = end - start
            if region_length < target_length and not warned_padded:
                logger.warning(
                    f"One or more regions are shorter than input_length ({target_length} bp) and will be "
                    f"extended with flanking genomic sequence (this warning is shown once per run)."
                )
                warned_padded = True
            elif region_length > target_length and not warned_cropped:
                logger.warning(
                    f"One or more regions are longer than input_length ({target_length} bp) and will be "
                    f"centre-cropped (this warning is shown once per run)."
                )
                warned_cropped = True

            try:
                seq, window_start = _centre_and_fetch(genome, chrom, start, end, target_length)
            except (KeyError, ValueError) as exc:
                logger.warning(f"Skipping row {i}: {exc}")
                continue

            if len(seq) != target_length:
                logger.warning(f"Skipping row {i}: fetched length {len(seq)} != target_length {target_length}")
                continue

            encoded_sequences.append(torch.from_numpy(seq.astype(np.int64)))
            valid_indices.append(i)
            chroms.append(chrom)
            starts.append(start)
            ends.append(end)
            original_lengths.append(region_length)
            window_starts.append(window_start)

        if not encoded_sequences:
            msg = "No valid sequences could be fetched from the provided regions."
            logger.error(msg)
            raise ValueError(msg)

        # Build filtered metadata — preserve the original index so that
        # BaseSequenceData.names returns the caller's identifiers.
        meta = df.iloc[valid_indices].copy()
        meta["_original_length"] = original_lengths
        meta["_chrom"] = chroms
        meta["_start"] = starts
        meta["_end"] = ends
        meta["_window_start"] = window_starts

        sequences = torch.stack(encoded_sequences)
        logger.info(f"Fetched {len(sequences)} sequences, shape {sequences.shape}")
        return meta, sequences
