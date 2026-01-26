"""
Sequence input providers for sequence generation.

This module provides different ways to source starter sequences for generation,
including random sequences, sequences from files, and pre-defined sequences.

Note: This module was moved from enhancerdesigner.generating.inputs to improve
organization and use consistent encoding utilities.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import (
    create_random_one_hot_torch,
    one_hot_to_seq_torch,
    seq_to_one_hot_torch,
    validate_dna_sequence,
)

logger = setup_logger(__name__)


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
        return create_random_one_hot_torch(
            (batch_size, 4, self.length),
            random_state=self.random_state
        )

    def get_metadata(self) -> dict:
        """Return metadata about random sequences."""
        return {"source": "random", "length": self.length, "random_state": self.random_state}

    def get_padded_sequence(self, sequence, batch_size: int = 1) -> torch.Tensor:
        """Generate padded random one-hot encoded sequences."""
        target_len = 196_608
        seq_len = sequence.shape[-1]

        # Figure out how much padding to add on either side
        pad_total = target_len - seq_len
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left

        # Pad with N's, which encode to [0, 0, 0, 0] in the standard defined in sequence_encoding.py
        left_pad = torch.zeros(batch_size, 4, pad_left)
        right_pad = torch.zeros(batch_size, 4, pad_right)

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
            raise FileNotFoundError(f"Sequence file not found: {self.file_path}")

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
            raise ValueError(f"Unsupported file format: {self.file_format}")

        if not sequences:
            raise ValueError(f"No valid sequences found in {self.file_path}")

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
            raise ValueError("No sequences provided")

        for i, seq in enumerate(self.sequences):
            if not validate_dna_sequence(seq, allow_n=True):
                raise ValueError(f"Invalid DNA sequence at index {i}: {seq}")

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
    """Extract sequences from genomic coordinates (future implementation)."""

    def __init__(self, genome_version: str = "hg38", regions: list[dict] | None = None):
        """
        Initialize genomic region provider.

        Args:
            genome_version: Genome assembly version
            regions: List of genomic regions with chr, start, end
        """
        self.genome_version = genome_version
        self.regions = regions or []

        # For now, this is a placeholder
        raise NotImplementedError(
            "GenomicRegionProvider not yet implemented. Use RandomSequenceProvider or FileSequenceProvider instead."
        )

    def get_sequences(self, batch_size: int = 1) -> torch.Tensor:
        """Extract sequences from genomic coordinates."""
        raise NotImplementedError

    def get_metadata(self) -> dict:
        """Return metadata about genomic regions."""
        return {"source": "genomic", "genome_version": self.genome_version, "num_regions": len(self.regions)}
