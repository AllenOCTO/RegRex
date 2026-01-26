"""
Unified sequence encoding utilities for DNA sequences.

This module provides consistent encoding/decoding functions for DNA sequences
across the entire codebase. All DNA sequence encoding should use these utilities
to ensure consistency.

Encoding standard:
- A=0, C=1, G=2, T=3
- N=4 (ambiguous base, encodes to [0,0,0,0] in one-hot)
- '.'=-1 (special padding, encodes to [0.25,0.25,0.25,0.25] in one-hot)
"""

import numpy as np
import torch

# Standard DNA base to index mapping: A=0, C=1, G=2, T=3, N=4
NUC_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
IDX_TO_NUC = ["A", "C", "G", "T", "N"]

# String translation table for efficient encoding (numpy-based)
# Maps ACGTNacgtn. to 0123401234/ which becomes 0-4 and -1 after ord('0') subtraction
NUC2IDX = str.maketrans("ACGTNacgtn.", "0123401234/")


def seq_to_indices(seq: str) -> np.ndarray:
    """
    Convert DNA sequence string to indices (numpy-based, efficient).
    
    Args:
        seq: DNA sequence string (can contain ACGTNacgtn.)
    
    Returns:
        np.ndarray: Integer array where A=0, C=1, G=2, T=3, N=4, '.'=-1
    
    Examples:
        >>> seq_to_indices("ACGT")
        array([0, 1, 2, 3], dtype=int8)
        >>> seq_to_indices("ACN.")
        array([0, 1, 4, -1], dtype=int8)
    """
    return np.frombuffer(seq.translate(NUC2IDX).encode(), dtype=np.uint8).astype(np.int8) - ord("0")


def indices_to_seq(indices: np.ndarray) -> str:
    """
    Convert indices back to DNA sequence string.
    
    Args:
        indices: Integer array where A=0, C=1, G=2, T=3, N=4
    
    Returns:
        str: DNA sequence string
    
    Examples:
        >>> indices_to_seq(np.array([0, 1, 2, 3]))
        'ACGT'
    """
    # Handle negative indices (padding) as 'N'
    indices = np.clip(indices, 0, 4)
    return "".join(IDX_TO_NUC[i] for i in indices)


def to_one_hot(idx: np.ndarray) -> np.ndarray:
    """
    Convert indices to one-hot encoding (numpy-based).
    
    Encoding rules:
    - A,C,G,T (0-3): standard one-hot [1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]
    - N (4): [0,0,0,0] (ambiguous base)
    - '.' or negative (-1): [0.25,0.25,0.25,0.25] (special padding)
    
    Args:
        idx: Integer array of indices
    
    Returns:
        np.ndarray: One-hot encoded array of shape (len(idx), 4)
    
    Examples:
        >>> to_one_hot(np.array([0, 1, 2, 3]))
        array([[1., 0., 0., 0.],
               [0., 1., 0., 0.],
               [0., 0., 1., 0.],
               [0., 0., 0., 1.]], dtype=float32)
    """
    oh = np.zeros((len(idx), 4), dtype=np.float32)
    
    # Standard bases (0-3)
    mask_acgt = (idx >= 0) & (idx < 4)
    oh[mask_acgt] = np.eye(4, dtype=np.float32)[idx[mask_acgt]]
    
    # N's (idx=4) remain [0,0,0,0]
    
    # Padding dots (periods) (negative or > 4) become uniform
    mask_pad = (idx > 4) | (idx < 0)
    oh[mask_pad] = 0.25
    
    return oh


def one_hot_to_indices(one_hot: np.ndarray | torch.Tensor) -> np.ndarray:
    """
    Convert one-hot encoding back to indices.
    
    Args:
        one_hot: One-hot encoded array of shape (..., 4)
    
    Returns:
        np.ndarray: Integer array of indices
    
    Examples:
        >>> oh = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        >>> one_hot_to_indices(oh)
        array([0, 1])
    """
    if isinstance(one_hot, torch.Tensor):
        return one_hot.argmax(dim=-1).cpu().numpy()
    return one_hot.argmax(axis=-1)


def seq_to_one_hot_numpy(seq: str) -> np.ndarray:
    """
    Convert DNA sequence directly to one-hot encoding (numpy).
    
    Args:
        seq: DNA sequence string
    
    Returns:
        np.ndarray: One-hot encoded array of shape (len(seq), 4)
    
    Examples:
        >>> seq_to_one_hot_numpy("ACG")
        array([[1., 0., 0., 0.],
               [0., 1., 0., 0.],
               [0., 0., 1., 0.]], dtype=float32)
    """
    indices = seq_to_indices(seq)
    return to_one_hot(indices)


def seq_to_one_hot_torch(seq: str, channels_first: bool = True) -> torch.Tensor:
    """
    Convert DNA sequence to one-hot encoding (PyTorch tensor).
    
    Args:
        seq: DNA sequence string (can contain ACGTNacgtn.)
        channels_first: If True, return shape (4, L); if False, return (L, 4)
    
    Returns:
        torch.Tensor: One-hot encoded tensor
    
    Examples:
        >>> seq_to_one_hot_torch("ACG", channels_first=True)
        tensor([[1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., 0., 0.]])
    """
    # Convert to uppercase and map to indices
    seq_upper = seq.upper()
    indices = [NUC_TO_IDX.get(base, 4) for base in seq_upper]
    
    # Create one-hot encoding
    one_hot = torch.zeros(len(seq), 4, dtype=torch.float32)
    for i, idx in enumerate(indices):
        if 0 <= idx < 4:
            one_hot[i, idx] = 1.0
        # N (idx=4) remains [0,0,0,0]
    
    if channels_first:
        return one_hot.transpose(0, 1)  # (4, L)
    return one_hot  # (L, 4)


def one_hot_to_seq_torch(one_hot: torch.Tensor, channels_first: bool = True) -> str:
    """
    Convert one-hot encoding back to DNA sequence string (PyTorch).
    
    Args:
        one_hot: One-hot encoded tensor (4, L) if channels_first else (L, 4)
        channels_first: If True, input shape is (4, L); if False, input is (L, 4)
    
    Returns:
        str: DNA sequence string
    
    Examples:
        >>> oh = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
        >>> one_hot_to_seq_torch(oh)
        'ACG'
    """
    if channels_first:
        indices = one_hot.argmax(dim=0)
    else:
        indices = one_hot.argmax(dim=1)
    
    bases = ["A", "C", "G", "T"]
    return "".join(bases[i] if i < 4 else "N" for i in indices)


def create_random_one_hot_torch(
    shape: tuple[int, ...],
    device: str | torch.device = "cpu",
    random_state: int | None = None
) -> torch.Tensor:
    """
    Create random one-hot encoded DNA sequences (PyTorch).
    
    Args:
        shape: Shape of output tensor (batch_size, 4, length) or (4, length)
        device: Device to create tensor on
        random_state: Random seed for reproducibility
    
    Returns:
        torch.Tensor: Random one-hot encoded sequences
    
    Examples:
        >>> seqs = create_random_one_hot_torch((2, 4, 10), random_state=42)
        >>> seqs.shape
        torch.Size([2, 4, 10])
    """
    if random_state is not None:
        torch.manual_seed(random_state)
    
    # Determine dimensions
    if len(shape) == 3:
        batch_size, channels, length = shape
        indices = torch.randint(0, 4, (batch_size, length), device=device)
        one_hot = torch.nn.functional.one_hot(indices, num_classes=4).float()
        return one_hot.permute(0, 2, 1)  # (B, L, 4) -> (B, 4, L)
    elif len(shape) == 2:
        channels, length = shape
        indices = torch.randint(0, 4, (length,), device=device)
        one_hot = torch.nn.functional.one_hot(indices, num_classes=4).float()
        return one_hot.transpose(0, 1)  # (L, 4) -> (4, L)
    else:
        raise ValueError(f"Unsupported shape: {shape}")


def validate_dna_sequence(seq: str, allow_n: bool = True, allow_padding: bool = False) -> bool:
    """
    Validate that a string is a valid DNA sequence.
    
    Args:
        seq: Sequence string to validate
        allow_n: Whether to allow 'N' (ambiguous base)
        allow_padding: Whether to allow '.' (padding character)
    
    Returns:
        bool: True if valid, False otherwise
    
    Examples:
        >>> validate_dna_sequence("ACGT")
        True
        >>> validate_dna_sequence("ACGTN")
        True
        >>> validate_dna_sequence("ACGTX")
        False
    """
    if not seq:
        return False
    
    valid_chars = set("ACGTacgt")
    if allow_n:
        valid_chars.update("Nn")
    if allow_padding:
        valid_chars.add(".")
    
    return all(c in valid_chars for c in seq)
