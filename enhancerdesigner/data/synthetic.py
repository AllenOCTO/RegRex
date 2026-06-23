"""
Synthetic sequence generation with embedded motifs.

Provides functionality to generate random DNA sequences with specific motifs
embedded at defined positions, useful for controlled interpretation experiments.
"""

import random
from typing import Literal

import torch

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import NUC_TO_IDX, seq_to_one_hot_torch

logger = setup_logger(__name__)


def generate_synthetic_sequence(
    length: int,
    motifs: dict[str, list[int]] | None = None,
    background: Literal["random", "uniform"] = "random",
    random_seed: int | None = None,
) -> str:
    """
    Generate a synthetic DNA sequence with embedded motifs.

    Parameters
    ----------
    length
        Total length of the sequence to generate.
    motifs
        Dictionary mapping motif sequences (e.g., "GATAA") to lists of positions
        where they should be embedded. Positions are 0-based.
    background
        Background sequence type:
        - "random": Random nucleotides with equal probability
        - "uniform": All bases represented equally (ACGT pattern)
    random_seed
        Random seed for reproducibility.

    Returns
    -------
    DNA sequence string of specified length with embedded motifs.

    Examples
    --------
    >>> # Random sequence with GATA motifs at specific positions
    >>> seq = generate_synthetic_sequence(
    ...     length=1000,
    ...     motifs={"GATAA": [100, 500], "CACGTG": [300]},
    ...     random_seed=42
    ... )
    >>> len(seq)
    1000
    >>> seq[100:105]
    'GATAA'
    """
    rng = random.Random(random_seed) if random_seed is not None else random

    # Standard bases only (excludes N); order is A, C, G, T per NUC_TO_IDX
    nucleotides = [nuc for nuc in NUC_TO_IDX if nuc != "N"]

    # Generate background sequence
    if background == "random":
        sequence_list = [rng.choice(nucleotides) for _ in range(length)]
    elif background == "uniform":
        # Repeat ACGT pattern
        pattern = "ACGT"
        sequence_list = list((pattern * (length // 4 + 1))[:length])
    else:
        raise ValueError(f"Unknown background type: {background}")

    # Embed motifs
    if motifs:
        for motif_seq, positions in motifs.items():
            motif_seq = motif_seq.upper()
            for pos in positions:
                # Check if motif fits at this position
                if pos + len(motif_seq) > length:
                    logger.warning(
                        f"Motif {motif_seq} at position {pos} extends beyond sequence length {length}, skipping"
                    )
                    continue

                # Insert motif
                for i, base in enumerate(motif_seq):
                    if base not in nucleotides:
                        raise ValueError(f"Invalid nucleotide '{base}' in motif {motif_seq}")
                    sequence_list[pos + i] = base

                logger.debug(f"Embedded motif {motif_seq} at position {pos}")

    sequence = "".join(sequence_list)
    logger.info(f"Generated synthetic sequence of length {len(sequence)}")
    if motifs:
        total_motifs = sum(len(positions) for positions in motifs.values())
        logger.info(f"Embedded {total_motifs} motif instances across {len(motifs)} motif types")

    return sequence


def generate_synthetic_sequences_batch(
    batch_size: int,
    length: int,
    motifs: dict[str, list[int]] | None = None,
    background: Literal["random", "uniform"] = "random",
    random_seed: int | None = None,
    channels_first: bool = True,
) -> torch.Tensor:
    """
    Generate a batch of synthetic sequences as one-hot encoded tensors.

    Parameters
    ----------
    batch_size
        Number of sequences to generate.
    length
        Length of each sequence.
    motifs
        Dictionary mapping motif sequences to positions (same for all sequences
        in the batch).
    background
        Background sequence type ("random" or "uniform").
    random_seed
        Random seed for reproducibility.
    channels_first
        If True, return shape (batch, 4, length), else (batch, length, 4).

    Returns
    -------
    One-hot encoded tensor of shape (batch, 4, length) or (batch, length, 4).

    Examples
    --------
    >>> # Generate batch of 8 sequences
    >>> batch = generate_synthetic_sequences_batch(
    ...     batch_size=8,
    ...     length=1000,
    ...     motifs={"GATAA": [100, 500]},
    ...     random_seed=42
    ... )
    >>> batch.shape
    torch.Size([8, 4, 1000])
    """
    sequences = []
    for i in range(batch_size):
        # Use different seed for each sequence if random_seed is provided
        seed = (random_seed + i) if random_seed is not None else None
        seq = generate_synthetic_sequence(length=length, motifs=motifs, background=background, random_seed=seed)
        sequences.append(seq)

    # Convert to one-hot tensors
    one_hot_seqs = [seq_to_one_hot_torch(seq, channels_first=channels_first) for seq in sequences]
    return torch.stack(one_hot_seqs)


def load_synthetic_sequences(
    n_sequences: int,
    length: int,
    motif_config: dict | None = None,
    background: Literal["random", "uniform"] = "random",
    random_seed: int | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """
    Load synthetic sequences for inference tasks.

    This is a convenience function that generates sequences and returns both
    the one-hot encoded tensors and the string representations.

    Parameters
    ----------
    n_sequences
        Number of sequences to generate.
    length
        Length of each sequence.
    motif_config
        Configuration for motif embedding. Should contain a 'motifs' key with
        dictionary mapping motif sequences to position lists.
    background
        Background sequence type.
    random_seed
        Random seed for reproducibility.

    Returns
    -------
    Tuple of:
    - One-hot encoded sequences (batch, 4, length)
    - List of sequence strings

    Examples
    --------
    >>> motif_cfg = {
    ...     "motifs": {
    ...         "GATAA": [100, 500],
    ...         "CACGTG": [300]
    ...     }
    ... }
    >>> sequences, seq_strs = load_synthetic_sequences(
    ...     n_sequences=5,
    ...     length=1000,
    ...     motif_config=motif_cfg,
    ...     random_seed=42
    ... )
    """
    motifs = None
    if motif_config:
        motifs = motif_config.get("motifs")

    sequences_str = []
    for i in range(n_sequences):
        seed = (random_seed + i) if random_seed is not None else None
        seq = generate_synthetic_sequence(length=length, motifs=motifs, background=background, random_seed=seed)
        sequences_str.append(seq)

    # Convert to one-hot
    sequences = torch.stack([seq_to_one_hot_torch(seq, channels_first=True) for seq in sequences_str])

    return sequences, sequences_str
