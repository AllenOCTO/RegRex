"""
Unified sequence encoding utilities for DNA sequences.

This module provides consistent encoding/decoding functions for DNA sequences
across the entire codebase. All DNA sequence encoding should use these utilities
to ensure consistency.

Encoding standard (integer indices):

- A=0, C=1, G=2, T=3
- N=4 (ambiguous base)
- '.'=-1 (special padding)

One-hot encoding (single source of truth — all paths must use these constants):

- A,C,G,T → standard one-hot, shape ``(4,)``
- N → :data:`ONEHOT_N` = ``[0, 0, 0, 0]``
- padding → :data:`ONEHOT_PAD` = ``[0.25, 0.25, 0.25, 0.25]``

All model code and utilities should import ``ONEHOT_N`` / ``ONEHOT_PAD`` from
here rather than hardcoding values.  To convert an integer-encoded tensor to
one-hot in PyTorch, use :func:`indices_to_onehot`.

Content mask polarity
---------------------

A ``content_mask`` (shape ``(B, L)``, dtype ``bool``) records *which positions are
real biological content*, independent of *what value fills the non-content
positions*.  The polarity is fixed across the codebase:

- ``True`` (:data:`CONTENT_MASK_CONTENT`) marks a real biological base.
- ``False`` (:data:`CONTENT_MASK_FILL`) marks a fill/padding position.

This decouples validity from the pad value: unlike ``seq != PADDING_INDEX``, a
content mask is correct even when padding is filled with ``N`` (:data:`N_INDEX`),
where a real ``N`` base and an ``N`` pad share the same index.  Build one from the
same centre pad/crop geometry via
:func:`regrex.utils.sequence_utils.content_mask_for_length`.
"""

import numpy as np
import torch
import torch.nn.functional as F

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)
# Standard DNA base to index mapping: A=0, C=1, G=2, T=3, N=4
NUC_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
IDX_TO_NUC = ["A", "C", "G", "T", "N"]

# ---------------------------------------------------------------------------
# Canonical one-hot vectors for special positions.
# Every encoding path in the codebase must use these constants so that a
# single change here propagates everywhere.
# ---------------------------------------------------------------------------
ONEHOT_N: list[float] = [0.0, 0.0, 0.0, 0.0]
"""One-hot encoding for ambiguous base N: no information."""

ONEHOT_PAD: list[float] = [0.25, 0.25, 0.25, 0.25]
"""One-hot encoding for padding ('.'): uniform probability."""

PADDING_INDEX: int = -1
"""Integer index representing padding in integer-encoded sequences."""

N_INDEX: int = 4
"""Integer index representing ambiguous base N."""

NUM_BASES: int = 4
"""Number of standard DNA bases (A, C, G, T)."""

CONTENT_MASK_CONTENT: bool = True
"""``content_mask`` value marking a real biological base.

Polarity contract: ``True`` (1) = real content, ``False`` (0) = fill/padding.
See :data:`CONTENT_MASK_FILL` and the module docstring.
"""

CONTENT_MASK_FILL: bool = False
"""``content_mask`` value marking a fill/padding position (see :data:`CONTENT_MASK_CONTENT`)."""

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
        indices: Integer array where A=0, C=1, G=2, T=3, N=4, padding=-1

    Returns:
        str: DNA sequence string. ``N`` positions become ``'N'`` and
        padding positions (:data:`PADDING_INDEX`) become ``'.'`` so that
        the original encoding can be round-tripped without information
        loss. Any other out-of-range values become ``'N'``.

    Examples:
        >>> indices_to_seq(np.array([0, 1, 2, 3]))
        'ACGT'
        >>> indices_to_seq(np.array([0, 4, -1]))
        'AN.'
    """
    chars: list[str] = []
    for i in indices:
        i_int = int(i)
        if i_int == PADDING_INDEX:
            chars.append(".")
        elif 0 <= i_int < len(IDX_TO_NUC):
            chars.append(IDX_TO_NUC[i_int])
        else:
            # Unknown / out-of-range values fall back to 'N' (no info)
            # rather than silently mapping to 'A'.
            chars.append("N")
    return "".join(chars)


def to_one_hot(idx: np.ndarray) -> np.ndarray:
    """
    Convert indices to one-hot encoding (numpy-based).

    Uses :data:`ONEHOT_N` and :data:`ONEHOT_PAD` constants so that all
    encoding paths share a single source of truth.

    Encoding rules:
    - A,C,G,T (0-3): standard one-hot
    - N (4): :data:`ONEHOT_N`
    - '.' or negative (-1): :data:`ONEHOT_PAD`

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
    oh = np.zeros((len(idx), NUM_BASES), dtype=np.float32)

    # Standard bases (0-3)
    mask_acgt = (idx >= 0) & (idx < NUM_BASES)
    oh[mask_acgt] = np.eye(NUM_BASES, dtype=np.float32)[idx[mask_acgt]]

    # N's (idx == N_INDEX) get ONEHOT_N
    mask_n = idx == N_INDEX
    oh[mask_n] = ONEHOT_N

    # Padding (negative or > N_INDEX) gets ONEHOT_PAD
    mask_pad = (idx > N_INDEX) | (idx < 0)
    oh[mask_pad] = ONEHOT_PAD

    return oh


def indices_to_onehot(t: torch.Tensor, padding: int = PADDING_INDEX) -> torch.Tensor:
    """
    Convert integer-encoded DNA sequence to one-hot (PyTorch, differentiable-safe).

    This is the **canonical torch encoding function** for model forward passes.
    It replaces direct calls to ``enformer_pytorch.seq_indices_to_one_hot``
    so that N and padding encoding are controlled by the project's constants
    (:data:`ONEHOT_N`, :data:`ONEHOT_PAD`).

    Parameters
    ----------
    t
        Integer-encoded sequence tensor, values in ``{0..4}`` for A/C/G/T/N,
        and ``padding`` (default -1) for padding positions.
    padding
        Integer value that marks padding positions.  Default :data:`PADDING_INDEX`.

    Returns
    -------
    One-hot tensor of shape ``(*t.shape, 4)``, channels-last.

    Examples
    --------
    >>> indices_to_onehot(torch.tensor([0, 1, 4, -1]))
    tensor([[1.0000, 0.0000, 0.0000, 0.0000],
            [0.0000, 1.0000, 0.0000, 0.0000],
            [0.0000, 0.0000, 0.0000, 0.0000],
            [0.2500, 0.2500, 0.2500, 0.2500]])
    """
    is_padding = t == padding
    # Clamp to valid range for one_hot (N_INDEX=4 needs num_classes=5)
    t_clamped = t.clamp(min=0).long()
    one_hot = F.one_hot(t_clamped, num_classes=N_INDEX + 1)
    # Slice off the N column: standard bases get one-hot, N gets zeros
    out = one_hot[..., :NUM_BASES].float()

    # Apply N encoding (already zeros from slicing, but apply constant for explicitness)
    is_n = t == N_INDEX
    if is_n.any():
        out = out.masked_fill(is_n[..., None], 0.0)
        # If ONEHOT_N is not all-zeros, set it explicitly
        n_vec = torch.tensor(ONEHOT_N, dtype=out.dtype, device=out.device)
        if n_vec.any():
            out[is_n] = n_vec

    # Apply padding encoding
    pad_vec = torch.tensor(ONEHOT_PAD, dtype=out.dtype, device=out.device)
    out = out.masked_fill(is_padding[..., None], 0.0)
    out[is_padding] = pad_vec

    return out


def one_hot_to_indices(one_hot: np.ndarray | torch.Tensor) -> np.ndarray:
    """
    Convert one-hot encoding back to indices.

    Canonical :data:`ONEHOT_N` rows become :data:`N_INDEX` and canonical :data:`ONEHOT_PAD`
    rows become :data:`PADDING_INDEX`; every other row maps to its argmax base.

    Args:
        one_hot: One-hot encoded array of shape (..., 4)

    Returns:
        np.ndarray: Integer array of indices with shape (...)

    Examples:
        >>> oh = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.], [.25, .25, .25, .25]])
        >>> one_hot_to_indices(oh)
        array([ 0,  1,  4, -1])
    """
    # Constants keep their float dtype so comparisons promote instead of truncating 0.25.
    if isinstance(one_hot, torch.Tensor):
        values = one_hot.detach()
        is_n = (values == torch.tensor(ONEHOT_N, device=values.device)).all(dim=-1).cpu().numpy()
        is_pad = (values == torch.tensor(ONEHOT_PAD, device=values.device)).all(dim=-1).cpu().numpy()
        indices = values.argmax(dim=-1).cpu().numpy()
    else:
        is_n = (one_hot == np.asarray(ONEHOT_N)).all(axis=-1)
        is_pad = (one_hot == np.asarray(ONEHOT_PAD)).all(axis=-1)
        indices = one_hot.argmax(axis=-1)
    return np.where(is_pad, PADDING_INDEX, np.where(is_n, N_INDEX, indices))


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

    Uses :data:`ONEHOT_N` and :data:`ONEHOT_PAD` constants for consistency
    with the numpy path and all other encoding utilities.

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
    # Use numpy path (which respects ONEHOT_N / ONEHOT_PAD) then convert
    indices = seq_to_indices(seq)
    oh_np = to_one_hot(indices)
    one_hot = torch.from_numpy(oh_np)  # (L, 4)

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
    shape: tuple[int, ...], device: str | torch.device = "cpu", random_state: int | None = None
) -> torch.Tensor:
    """
    Create random one-hot encoded DNA sequences (PyTorch).

    Args:
        shape: Shape of output tensor (B, 4, L) or (4, L)
        device: Device to create tensor on
        random_state: Random seed for reproducibility

    Returns:
        torch.Tensor: Random one-hot encoded sequences

    Examples:
        >>> seqs = create_random_one_hot_torch((2, 4, 10), random_state=42)
        >>> seqs.shape
        torch.Size([2, 4, 10])
    """
    generator = None
    if random_state is not None:
        generator = torch.Generator(device=device).manual_seed(random_state)

    # Determine dimensions
    if len(shape) == 3:
        batch_size, channels, length = shape
        indices = torch.randint(0, NUM_BASES, (batch_size, length), device=device, generator=generator)
        one_hot = F.one_hot(indices, num_classes=NUM_BASES).float()
        return one_hot.permute(0, 2, 1)  # (B, L, 4) -> (B, 4, L)
    elif len(shape) == 2:
        channels, length = shape
        indices = torch.randint(0, NUM_BASES, (length,), device=device, generator=generator)
        one_hot = F.one_hot(indices, num_classes=NUM_BASES).float()
        return one_hot.transpose(0, 1)  # (L, 4) -> (4, L)
    else:
        msg = f"Unsupported shape: {shape}"
        logger.error(msg)
        raise ValueError(msg)


def reverse_complement(seq: torch.Tensor) -> torch.Tensor:
    """Reverse complement a DNA sequence tensor.

    Supports both integer-encoded and one-hot-encoded sequences.

    For integer-encoded tensors ``(L,)`` or ``(B, L)``:
        Reverses the sequence and complements standard bases via ``3 - idx``
        (A↔T, C↔G). Special indices (N=4, padding=-1) are preserved.

    For one-hot tensors ``(L, 4)`` or ``(B, L, 4)`` (float dtype):
        Reverses positions and flips the channel axis (ACGT→TGCA).

    A 2-D tensor is treated as one-hot only when it has a floating-point
    dtype **and** last dim == 4. Integer 2-D tensors are always treated
    as batched index-encoded sequences, even when ``L == 4``.

    Args:
        seq: Integer-encoded ``(L,)``/``(B, L)`` or one-hot ``(L, 4)``/``(B, L, 4)`` tensor.

    Returns:
        Reverse-complemented tensor with same shape and dtype.

    Examples:
        >>> rc = reverse_complement(torch.tensor([0, 0, 1, 2]))
        >>> rc.tolist()
        [1, 2, 3, 3]
    """
    if seq.dim() == 1:
        # Index-encoded (L,)
        rc = seq.flip(0)
        is_standard = (rc >= 0) & (rc <= 3)
        return torch.where(is_standard, 3 - rc, rc)

    if seq.dim() == 2:
        if seq.dtype.is_floating_point and seq.shape[-1] == NUM_BASES:
            msg = "2-D float tensor with last dim 4 is treated as one-hot"
            logger.warning(msg)
            # One-hot (L, 4)
            return seq.flip(0).flip(1)
        # Index-encoded batch (B, L)
        rc = seq.flip(1)
        is_standard = (rc >= 0) & (rc <= 3)
        return torch.where(is_standard, 3 - rc, rc)

    if seq.dim() == 3 and seq.shape[-1] == NUM_BASES:
        # One-hot batch (B, L, 4)
        return seq.flip(1).flip(2)

    msg = f"Unsupported shape for reverse_complement: {seq.shape}"
    logger.error(msg)
    raise ValueError(msg)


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
