"""
Sequence input providers for sequence generation.

This module provides different ways to source starter sequences for generation,
including random sequences, sequences from files, and pre-defined sequences.

Note: This module was moved from regrex.generating.inputs to improve
organization and use consistent encoding utilities.
"""

from abc import ABC, abstractmethod
from operator import index as integer_index
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from Bio import SeqIO

from regrex.models.enformer import ENFORMER_DEFAULT_INPUT_LENGTH
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import (
    create_random_one_hot_torch,
    one_hot_to_seq_torch,
    seq_to_one_hot_torch,
    validate_dna_sequence,
)

logger = setup_logger(__name__)

if TYPE_CHECKING:
    from regrex.data.inputs.base import BaseSequenceData


def resolve_sequence_index(count: int, index: int | None, *, label: str = "index") -> int:
    """Validate once and normalize Python's negative row indices before slicing."""
    if count == 0:
        raise ValueError("Generation requires a container with at least one sequence.")
    if index is None:
        if count != 1:
            raise ValueError(
                f"Container holds {count} sequences but generation designs from one; pass {label} to choose one."
            )
        return 0
    try:
        normalized = integer_index(index)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer, got {index!r}.") from exc
    if isinstance(index, bool) or not -count <= normalized < count:
        raise ValueError(f"{label} {index!r} is out of range for a container of {count} sequences.")
    return normalized % count


class SequenceProvider(ABC):
    """Base class for sequence input providers."""

    @abstractmethod
    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """
        Return sequences as one-hot encoded tensor.

        Args:
            batch_size: Number of sequences to return

        Returns:
            torch.Tensor: Shape (batch_size, 4, length) one-hot encoded sequences
        """
        pass

    @abstractmethod
    def get_metadata(self) -> dict:
        """Return metadata about the sequences."""
        pass

    def get_content_mask(self) -> torch.Tensor | None:
        """Authoritative (1, L) content mask, or None for sequence-only providers.

        The engine derives canonical padding from the fetched encoding when absent;
        providers must not draw another sequence to answer this query.
        """
        return None

    def _seq_to_onehot(self, seq: str) -> torch.Tensor:
        """Convert DNA sequence string to one-hot encoding using unified utilities."""
        return seq_to_one_hot_torch(seq, channels_first=True)

    def _onehot_to_seq(self, one_hot: torch.Tensor) -> str:
        """Convert one-hot encoding back to DNA sequence string using unified utilities."""
        return one_hot_to_seq_torch(one_hot, channels_first=True)


class RandomSequenceProvider(SequenceProvider):
    """Generate random DNA sequences."""

    def __init__(self, length: int = 2000, random_state: int | None = None):
        """
        Initialize random sequence provider.

        Args:
            length: Length of sequences to generate
            random_state: Random seed for reproducibility
        """
        self.length = length
        self.random_state = random_state

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Generate random one-hot encoded sequences."""
        return create_random_one_hot_torch((batch_size, 4, self.length), random_state=self.random_state)

    def get_metadata(self) -> dict:
        """Return metadata about random sequences."""
        return {"source": "random", "length": self.length, "random_state": self.random_state}

    def get_padded_sequence(
        self, sequence, batch_size: int = 1, target_len: int = ENFORMER_DEFAULT_INPUT_LENGTH
    ) -> torch.Tensor:
        """Generate padded random one-hot encoded sequences."""

        seq_len = sequence.shape[-1]

        # Centre the sequence (shared convention: extra fill position on the right)
        pad_left, pad_right = center_pad_offsets(seq_len, target_len)

        # Pad with N's, using the canonical ONEHOT_N from sequence_encoding.py
        from regrex.utils.sequence_encoding import NUM_BASES, ONEHOT_N

        n_vec = torch.tensor(ONEHOT_N, dtype=torch.float32, device=sequence.device)  # (4,)
        # Build (batch_size, 4, pad) from the canonical vector
        left_pad = n_vec.unsqueeze(0).unsqueeze(-1).expand(batch_size, NUM_BASES, pad_left).clone()
        right_pad = n_vec.unsqueeze(0).unsqueeze(-1).expand(batch_size, NUM_BASES, pad_right).clone()

        return torch.cat([left_pad, sequence, right_pad], dim=2)


class FileSequenceProvider(SequenceProvider):
    """Load sequences from FASTA or text files."""

    def __init__(self, file_path: str | Path, file_format: str = "fasta", max_sequences: int | None = None):
        """
        Initialize file sequence provider.

        Args:
            file_path: Path to sequence file
            file_format: Format of file ('fasta' or 'txt')
            max_sequences: Maximum number of sequences to load
        """
        self.file_path = Path(file_path)
        self.file_format = file_format.lower()
        self.max_sequences = max_sequences

        if not self.file_path.exists():
            msg = f"Sequence file not found: {self.file_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        self.sequences = self._load_sequences()
        logger.info(f"Loaded {len(self.sequences)} sequences from {self.file_path}")

    def _load_sequences(self) -> list[str]:
        """Load sequences from file."""
        sequences = []

        if self.file_format == "fasta":
            with open(self.file_path) as f:
                for record in SeqIO.parse(f, "fasta"):
                    sequences.append(str(record.seq).upper())
                    if self.max_sequences and len(sequences) >= self.max_sequences:
                        break

        elif self.file_format == "txt":
            with open(self.file_path) as f:
                for line in f:
                    seq = line.strip().upper()
                    if seq and validate_dna_sequence(seq, allow_n=True):
                        sequences.append(seq)
                        if self.max_sequences and len(sequences) >= self.max_sequences:
                            break

        else:
            msg = f"Unsupported file format: {self.file_format}"
            logger.error(msg)
            raise ValueError(msg)

        if not sequences:
            msg = f"No valid sequences found in {self.file_path}"
            logger.error(msg)
            raise ValueError(msg)

        # Validate sequences have same length
        lengths = [len(seq) for seq in sequences]
        if len(set(lengths)) > 1:
            logger.warning(f"Sequences have different lengths: {set(lengths)}")

        return sequences

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Get sequences from loaded file."""
        if batch_size > len(self.sequences):
            logger.warning(
                f"Requested batch_size ({batch_size}) > available sequences "
                f"({len(self.sequences)}). Will cycle through sequences."
            )

        # Select sequences (cycle if needed)
        selected_seqs = []
        for i in range(batch_size):
            seq_idx = i % len(self.sequences)
            selected_seqs.append(self.sequences[seq_idx])

        # Convert to one-hot tensor
        one_hot_seqs = [self._seq_to_onehot(seq) for seq in selected_seqs]
        return torch.stack(one_hot_seqs)

    def get_metadata(self) -> dict:
        """Return metadata about file sequences."""
        lengths = [len(seq) for seq in self.sequences]
        return {
            "source": "file",
            "file_path": str(self.file_path),
            "file_format": self.file_format,
            "num_sequences": len(self.sequences),
            "sequence_lengths": {"min": min(lengths), "max": max(lengths), "mean": np.mean(lengths)},
        }


class YamlSequenceProvider(SequenceProvider):
    """Use sequences defined in configuration."""

    def __init__(self, sequences: list[str]):
        """
        Initialize with pre-defined sequences.

        Args:
            sequences: List of DNA sequence strings
        """
        self.sequences = [seq.upper() for seq in sequences]
        self._validate_sequences()
        logger.info(f"Initialized with {len(self.sequences)} predefined sequences")

    def _validate_sequences(self):
        """Validate that sequences are valid DNA."""
        if not self.sequences:
            msg = "No sequences provided"
            logger.error(msg)
            raise ValueError(msg)

        for i, seq in enumerate(self.sequences):
            if not validate_dna_sequence(seq, allow_n=True):
                msg = f"Invalid DNA sequence at index {i}: {seq}"
                logger.error(msg)
                raise ValueError(msg)

        # Check if all sequences have same length
        lengths = [len(seq) for seq in self.sequences]
        if len(set(lengths)) > 1:
            logger.warning(f"Sequences have different lengths: {set(lengths)}")

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Get predefined sequences."""
        if batch_size > len(self.sequences):
            logger.warning(
                f"Requested batch_size ({batch_size}) > available sequences "
                f"({len(self.sequences)}). Will cycle through sequences."
            )

        # Select sequences (cycle if needed)
        selected_seqs = []
        for i in range(batch_size):
            seq_idx = i % len(self.sequences)
            selected_seqs.append(self.sequences[seq_idx])

        # Convert to one-hot tensor
        one_hot_seqs = [self._seq_to_onehot(seq) for seq in selected_seqs]
        return torch.stack(one_hot_seqs)

    def get_metadata(self) -> dict:
        """Return metadata about predefined sequences."""
        lengths = [len(seq) for seq in self.sequences]
        return {
            "source": "yaml",
            "num_sequences": len(self.sequences),
            "sequence_lengths": {"min": min(lengths), "max": max(lengths), "mean": np.mean(lengths)},
        }


class GenomicRegionProvider(SequenceProvider):
    """
    Extract sequences from genomic coordinates with automatic padding.

    This provider loads sequences from a genome FASTA file and supports
    automatic padding to match model input requirements.
    """

    def __init__(
        self,
        genome_path: str,
        regions: list[dict] | None = None,
        default_padding: str = "genomic",
        sequence_length: int | None = None,
        bin_size: int | None = None,
    ):
        """
        Initialize genomic region provider.

        Args:
            genome_path: Path to genome FASTA file
            regions: List of genomic regions with 'chrom', 'start', 'end' keys
            default_padding: Default padding mode ('genomic', 'random', or 'N')
            sequence_length: Target sequence length (for automatic padding)
            bin_size: Bin size for divisibility validation
        """
        from pyfaidx import Fasta

        self.genome_path = genome_path
        self.genome = Fasta(genome_path)
        self.regions = regions or []
        self.default_padding = default_padding
        self.sequence_length = sequence_length
        self.bin_size = bin_size
        self.current_index = 0

        # Build chromosome length dict
        self.chrom_lengths = {chrom_name: len(self.genome[chrom_name]) for chrom_name in self.genome.keys()}

        logger.info(f"Initialized GenomicRegionProvider with {len(self.regions)} regions from {genome_path}")

    def _parse_region(self, region: str | dict) -> dict:
        """
        Parse region from string format or dict.

        Args:
            region: Either "chr:start-end" string or dict with 'chrom', 'start', 'end'

        Returns:
            Dict with 'chrom', 'start', 'end' keys
        """
        if isinstance(region, dict):
            return region

        # Parse string format: "chr9:72898724-72898941" or "chr9:72,898,724-72,898,941"
        region_str = region.replace(",", "")  # Remove commas

        if ":" not in region_str or "-" not in region_str:
            msg = f"Invalid region format: '{region}'. Expected 'chr:start-end' format."
            logger.error(msg)
            raise ValueError(msg)

        chrom, coords = region_str.split(":", 1)
        start_str, end_str = coords.split("-", 1)

        return {"chrom": chrom, "start": int(start_str), "end": int(end_str)}

    def _translate_chrom_name(self, chrom: str) -> str:
        """
        Translate chromosome name, handling chr/nochr variants.

        Args:
            chrom: Chromosome name

        Returns:
            Translated chromosome name that exists in the genome
        """
        # Direct match
        if chrom in self.chrom_lengths:
            return chrom

        # Try chr/nochr variants
        if chrom.startswith("chr"):
            alt = chrom[3:]
            if alt in self.chrom_lengths:
                return alt
        else:
            alt = f"chr{chrom}"
            if alt in self.chrom_lengths:
                return alt

        # No match found
        msg = f"Chromosome '{chrom}' not found in genome. Available: {list(self.chrom_lengths.keys())[:10]}..."
        logger.error(msg)
        raise ValueError(msg)

    def get_sequence(
        self,
        region: str | dict,
        sequence_length: int | None = None,
        padding_type: str | None = None,
        bin_size: int | None = None,
        align_to_bins: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """
        Get sequence for a specific region with optional padding.

        Args:
            region: Either "chr:start-end" string or dict with 'chrom', 'start', 'end' keys
            sequence_length: Target length (uses self.sequence_length if None). If None,
                           returns sequence without padding.
            padding_type: Padding mode ('genomic', 'random', 'N'). Uses self.default_padding if None.
            bin_size: Bin size for alignment (uses self.bin_size if None)
            align_to_bins: If True and bin_size > 1, aligns padding to bin boundaries
                          so design region starts at a bin edge

        Returns:
            Tuple of (one_hot_tensor, metadata_dict)
                - one_hot_tensor: (1, length, 4) one-hot encoded sequence (channels-last)
                - metadata_dict: Contains 'original_length', 'left_pad', 'right_pad', etc.
                  Use with extract_design_signal() to extract model predictions for design region
        """
        from regrex.utils.sequence_encoding import seq_to_indices, to_one_hot
        from regrex.utils.sequence_utils import calculate_padding, pad_sequence

        # Parse region
        region_dict = self._parse_region(region)
        chrom = region_dict["chrom"]
        start = region_dict["start"]
        end = region_dict["end"]
        original_length = end - start

        # Translate chromosome name
        actual_chrom = self._translate_chrom_name(chrom)
        chrom_length = self.chrom_lengths[actual_chrom]

        # Use defaults
        target_length = sequence_length or self.sequence_length
        padding_mode = padding_type or self.default_padding
        bin_sz = bin_size or self.bin_size

        metadata = {
            "original_chrom": chrom,
            "actual_chrom": actual_chrom,
            "original_start": start,
            "original_end": end,
            "original_length": original_length,
        }

        # Extract original sequence
        seq_str = str(self.genome[actual_chrom][start:end].seq)
        seq_indices = seq_to_indices(seq_str)
        seq_onehot = to_one_hot(seq_indices)  # numpy (L, 4)
        seq_tensor = torch.from_numpy(seq_onehot).unsqueeze(0).float()  # (1, L, 4)

        # If no target length, return as-is
        if target_length is None or original_length == target_length:
            metadata.update(
                {
                    "left_pad": 0,
                    "right_pad": 0,
                    "final_length": original_length,
                    "padding_mode": "none",
                }
            )
            return seq_tensor, metadata

        # Calculate padding
        if bin_sz is not None and bin_sz > 1 and align_to_bins:
            adjusted_length, left_pad, right_pad = calculate_padding(
                original_length, target_length, bin_sz, align_to_bins=True
            )
        else:
            # No bin alignment - just center the sequence
            adjusted_length = original_length
            left_pad, right_pad = center_pad_offsets(original_length, target_length)

        expanded_start = start
        expanded_end = end

        # If adjusted_length > original_length, pad the analyzed region to whole bins first.
        if adjusted_length > original_length:
            seq_left_pad, seq_right_pad = center_pad_offsets(original_length, adjusted_length)

            seq_tensor = pad_sequence(
                seq_tensor,
                seq_left_pad,
                seq_right_pad,
                mode=padding_mode,
                genome=self.genome if padding_mode == "genomic" else None,
                chrom=actual_chrom if padding_mode == "genomic" else None,
                start=start,
                end=end,
                chrom_length=chrom_length if padding_mode == "genomic" else None,
            )

            if padding_mode == "genomic":
                expanded_start = max(0, start - seq_left_pad)
                expanded_end = min(chrom_length, end + seq_right_pad)

            # Update metadata to reflect that original_length now includes this padding
            metadata["original_length"] = adjusted_length

        # Apply final padding to reach target_length
        if left_pad > 0 or right_pad > 0:
            seq_tensor = pad_sequence(
                seq_tensor,
                left_pad,
                right_pad,
                mode=padding_mode,
                genome=self.genome if padding_mode == "genomic" else None,
                chrom=actual_chrom if padding_mode == "genomic" else None,
                start=expanded_start,
                end=expanded_end,
                chrom_length=chrom_length if padding_mode == "genomic" else None,
            )

        metadata.update(
            {
                "left_pad": left_pad,
                "right_pad": right_pad,
                "final_length": seq_tensor.shape[1],
                "padding_mode": padding_mode,
            }
        )

        return seq_tensor, metadata

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Get a batch of sequences from stored regions.

        Args:
            batch_size: Number of sequences to return.

        Returns:
            Channels-first one-hot sequences of shape (B, 4, L).
        """
        if not self.regions:
            msg = "No regions provided. Use get_sequence() with explicit region string or dict."
            logger.error(msg)
            raise ValueError(msg)

        sequences = []
        for i in range(batch_size):
            region_idx = (self.current_index + i) % len(self.regions)
            region = self.regions[region_idx]
            seq_tensor, _ = self.get_sequence(region)
            sequences.append(seq_tensor.squeeze(0))

        self.current_index = (self.current_index + batch_size) % len(self.regions)
        return torch.stack(sequences).permute(0, 2, 1).contiguous()

    def get_metadata(self) -> dict:
        """Return metadata about genomic regions."""
        return {
            "source": "genomic",
            "genome_path": self.genome_path,
            "num_regions": len(self.regions),
            "default_padding": self.default_padding,
            "sequence_length": self.sequence_length,
            "bin_size": self.bin_size,
        }


class SequenceDataProvider(SequenceProvider):
    """Serve one sequence from a :class:`~regrex.data.inputs.base.BaseSequenceData` container.

    Converts the selected row from container layout ``(N, L, 4)`` to generation
    layout ``(1, 4, L)``. Encoding, padding and cropping are handled by the container.
    An explicit *index* is required when the container contains multiple sequences.

    Preserves the container's authoritative content mask. GrAdaBeam keeps fill
    positions fixed. Ledidi can edit fill: restrict ``design_window`` in the
    Python API or freeze fill via ``generator.method_params.input_mask`` in CLI
    jobs. Padding uses ``0.25`` per base, distinct from ``N`` (all zeros).

    Parameters
    ----------
    seq_data
        Container holding the starting sequence.
    index
        Which sequence to serve. Required when the container holds more than one.

    Raises
    ------
    ValueError
        If the container is empty, if *index* is omitted for a multi-sequence
        container, or if *index* is out of range.
    """

    def __init__(
        self, seq_data: "BaseSequenceData", index: int | None = None, source_selection: dict | None = None
    ) -> None:
        self.seq_data = seq_data
        self.index = resolve_sequence_index(len(seq_data), index)
        # Export contains one row (local index 0); retain its original-container
        # selection separately for Python replay against the original container.
        self.source_selection = source_selection

        # Slice first: padding_mask builds the mask for every row in the container,
        # and a design starts from one of them.
        n_padded = int(seq_data[self.index].padding_mask.sum().item())
        if n_padded:
            logger.warning(
                f"Starting sequence {self.index} is padded at {n_padded} of "
                f"{seq_data.input_length} positions. Padding uses 0.25 per base, distinct "
                "from N (all zeros). GrAdaBeam keeps fill positions fixed. Ledidi can edit fill: "
                "restrict design_window (Python API) or freeze fill via generator.method_params.input_mask (CLI)."
            )

    def get_content_mask(self) -> torch.Tensor:
        """Keep the selected container's mask independently of its base encoding."""
        return self.seq_data.content_mask[self.index : self.index + 1]

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Return the selected sequence repeated *batch_size* times, shape ``(batch_size, 4, L)``."""
        one_hot = self.seq_data[self.index].one_hot  # (1, L, 4)
        channels_first = one_hot.permute(0, 2, 1).contiguous()
        if batch_size == 1:
            return channels_first
        return channels_first.expand(batch_size, -1, -1).contiguous()

    def get_metadata(self) -> dict:
        """Return the container's identity and the selected row's metadata."""
        metadata: dict = {
            "source": "sequence_data",
            "container": type(self.seq_data).__name__,
            "index": self.index,
            "n_sequences": len(self.seq_data),
            "sequence_length": self.seq_data.input_length,
            "bin_size": self.seq_data.bin_size,
        }
        # The selected row only: metadata() describes every sequence in the container.
        selected = self.seq_data[self.index]
        names = selected.names
        if names is not None:
            metadata["name"] = names[0]
        row = selected.metadata()[0]
        if row:
            metadata["row"] = row
        return metadata
