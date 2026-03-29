"""
High-level Sequence data class for model inference.

Provides a convenient wrapper around raw DNA strings that handles
encoding, padding, and cropping so that downstream code
(``contribution_scores``, ``extract_layer_embeddings``, …) can accept
variable-length inputs without manual preprocessing.

Example
-------
>>> from enhancerdesigner.data.sequence import Sequence
>>> seq = Sequence(["ACGTACGT", "NNACGT"], model=my_model)
>>> seq.integer_encoded.shape   # (2, model.input_length)
>>> seq.one_hot.shape           # (2, model.input_length, 4)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import (
    PADDING_INDEX,
    indices_to_onehot,
    seq_to_indices,
    validate_dna_sequence,
)

if TYPE_CHECKING:
    from enhancerdesigner.models.base import BaseModel

logger = setup_logger(__name__)


def _center_pad_or_crop(indices: np.ndarray, target_length: int) -> np.ndarray:
    """Centre-pad (with :data:`PADDING_INDEX`) or centre-crop *indices* to *target_length*.

    Parameters
    ----------
    indices
        1-D integer-encoded sequence.
    target_length
        Desired output length.

    Returns
    -------
    1-D ``int64`` array of length *target_length*.
    """
    seq_len = len(indices)
    # Upcast once to int64 for torch compatibility
    indices = indices.astype(np.int64)
    if seq_len == target_length:
        return indices
    if seq_len > target_length:
        start = (seq_len - target_length) // 2
        return indices[start : start + target_length]
    pad_total = target_length - seq_len
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.concatenate(
        [
            np.full(pad_left, PADDING_INDEX, dtype=np.int64),
            indices,
            np.full(pad_right, PADDING_INDEX, dtype=np.int64),
        ]
    )


class Sequence:
    """Batch of DNA sequences ready for model consumption.

    The class lazily encodes, pads/crops, and converts sequences so that
    downstream functions can work with a single object instead of
    requiring the user to manually call ``seq_to_indices``,
    ``encode_and_pad``, ``indices_to_onehot``, etc.

    Parameters
    ----------
    sequences
        One or more DNA strings (``ACGTN``).  A single string is
        automatically wrapped in a list.
    model
        A model implementing :class:`~enhancerdesigner.models.base.BaseModel`.
        When provided the sequences are padded/cropped to
        ``model.input_length``.  Can be omitted if *target_length* is
        given instead.
    target_length
        Explicit target length.  Ignored when *model* is provided
        (``model.input_length`` takes precedence).
    names
        Optional list of human-readable identifiers for each sequence
        (e.g. enhancer IDs).  Must match the number of sequences.

    Raises
    ------
    ValueError
        If any input string is not a valid DNA sequence, or if *names*
        length does not match the number of sequences.

    Examples
    --------
    >>> seq = Sequence("ACGTACGT", target_length=16)
    >>> seq.integer_encoded.shape
    torch.Size([1, 16])
    >>> seq.one_hot.shape
    torch.Size([1, 16, 4])
    """

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        sequences: str | list[str],
        *,
        model: BaseModel | None = None,
        target_length: int | None = None,
        names: list[str] | None = None,
    ) -> None:
        if isinstance(sequences, str):
            sequences = [sequences]
        if not sequences:
            raise ValueError("At least one sequence must be provided.")
        for i, seq in enumerate(sequences):
            if not seq:
                raise ValueError(f"Invalid DNA sequence at index {i}: sequence is empty.")
            if not validate_dna_sequence(seq, allow_n=True, allow_padding=False):
                preview = seq[:40] + ("…" if len(seq) > 40 else "")
                invalid_chars = sorted({c for c in seq if c.upper() not in "ACGTN"})
                raise ValueError(
                    f"Invalid DNA sequence at index {i}: contains "
                    f"invalid character(s) {invalid_chars}. "
                    f"Only A, C, G, T, N are allowed. "
<<<<<<< HEAD
                    f"Preview: {preview}"
=======
                    f"Sequence: {preview}"
>>>>>>> parent of b7e43a2 (update SequenceData class, move class into attributionand embedding functions)
                )

        self._raw_sequences: list[str] = sequences
        self._model = model
        self._names = names

        if names is not None and len(names) != len(sequences):
            raise ValueError(f"Length of names ({len(names)}) does not match number of sequences ({len(sequences)}).")

        # Resolve target length: model wins, then explicit, then None
        if model is not None:
            self._target_length: int | None = model.input_length
        else:
            self._target_length = target_length

        # Lazy caches
        self._integer_encoded: torch.Tensor | None = None
        self._one_hot: torch.Tensor | None = None

    # ------------------------------------------------------------------ #
    # Public properties
    # ------------------------------------------------------------------ #

    @property
    def raw_sequences(self) -> list[str]:
        """Original DNA strings as provided by the caller."""
        return self._raw_sequences

    @property
    def names(self) -> list[str] | None:
        """Optional human-readable identifiers for each sequence."""
        return self._names

    @property
    def original_lengths(self) -> list[int]:
        """Length (in bp) of each raw sequence before padding/cropping."""
        return [len(s) for s in self._raw_sequences]

    @property
    def target_length(self) -> int | None:
        """Resolved target length (from model or explicit parameter)."""
        return self._target_length

    @property
    def model(self) -> BaseModel | None:
        """The model associated with this :class:`Sequence`, if any."""
        return self._model

    def __len__(self) -> int:
        """Number of sequences in the batch."""
        return len(self._raw_sequences)

    def __repr__(self) -> str:
        tl = self._target_length
        return f"Sequence(n={len(self)}, original_lengths={self.original_lengths}, target_length={tl})"

    # ------------------------------------------------------------------ #
    # Encoded views (lazily computed)
    # ------------------------------------------------------------------ #

    @property
    def integer_encoded(self) -> torch.Tensor:
        """Integer-encoded sequences, shape ``(N, L)``.

        If a target length was resolved the sequences are centre-padded
        (with :data:`~enhancerdesigner.utils.sequence_encoding.PADDING_INDEX`)
        or centre-cropped to that length.  Otherwise ``L`` equals the
        length of the longest sequence in the batch (shorter sequences
        are centre-padded).

        Returns
        -------
        ``torch.Tensor`` with dtype ``torch.int64``.
        """
        if self._integer_encoded is None:
            self._integer_encoded = self._build_integer_encoded()
        return self._integer_encoded

    @property
    def one_hot(self) -> torch.Tensor:
        """One-hot encoded sequences, channels-last ``(N, L, 4)``.

        Encoding follows the project convention defined in
        :mod:`~enhancerdesigner.utils.sequence_encoding`.

        Returns
        -------
        ``torch.Tensor`` with dtype ``torch.float32``.
        """
        if self._one_hot is None:
            self._one_hot = indices_to_onehot(self.integer_encoded).float()
        return self._one_hot

    # ------------------------------------------------------------------ #
    # Metadata helpers
    # ------------------------------------------------------------------ #

    @property
    def padding_mask(self) -> torch.Tensor:
        """Boolean mask indicating padding positions, shape ``(N, L)``.

        ``True`` where the position is padding (``PADDING_INDEX``).
        """
        return self.integer_encoded == PADDING_INDEX

    def metadata(self) -> list[dict]:
        """Per-sequence metadata dictionaries.

        Each dict contains ``original_length``, ``target_length``,
        ``left_pad``, ``right_pad``, and (optionally) ``name``.
        """
        tl = self.integer_encoded.shape[1]
        result = []
        for i, seq in enumerate(self._raw_sequences):
            orig = len(seq)
            if orig >= tl:
                left_pad = 0
                right_pad = 0
            else:
                pad_total = tl - orig
                left_pad = pad_total // 2
                right_pad = pad_total - left_pad
            entry: dict = {
                "original_length": orig,
                "target_length": tl,
                "left_pad": left_pad,
                "right_pad": right_pad,
            }
            if self._names is not None:
                entry["name"] = self._names[i]
            result.append(entry)
        return result

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _build_integer_encoded(self) -> torch.Tensor:
        """Encode raw strings and pad/crop to the resolved target length."""
        raw_indices = [seq_to_indices(s) for s in self._raw_sequences]

        if self._target_length is not None:
            tl = self._target_length
        else:
            # No explicit target: use the longest sequence in the batch
            tl = max(len(idx) for idx in raw_indices)

        encoded = [torch.from_numpy(_center_pad_or_crop(idx, tl)) for idx in raw_indices]
        return torch.stack(encoded)
