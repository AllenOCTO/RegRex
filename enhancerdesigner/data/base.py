"""Abstract base class for sequence data containers.

:class:`BaseSequenceData` defines the interface shared by
:class:`~enhancerdesigner.data.sequence_data.SequenceData` (raw DNA
strings) and :class:`~enhancerdesigner.data.genomic_data.GenomicData`
(genomic coordinates).  Downstream code (interpretation, generation, …)
should type-hint against ``BaseSequenceData`` so that either concrete
class can be passed interchangeably.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import pandas as pd
import torch

from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, indices_to_onehot

if TYPE_CHECKING:
    from enhancerdesigner.models.base import BaseModel


class BaseSequenceData(ABC):
    """Read-only batch of encoded DNA sequences.

    Subclasses must populate ``_integer_encoded`` (and optionally
    ``_one_hot``) during construction.  All other properties are derived
    from those tensors and from the optional ``_metadata_df``.

    The interface guarantees that any ``BaseSequenceData`` instance
    exposes:

    * :attr:`integer_encoded` — ``(N, L)`` ``int64`` tensor
    * :attr:`one_hot` — ``(N, L, 4)`` ``float32`` tensor
    * :attr:`padding_mask` — ``(N, L)`` boolean tensor
    * :attr:`metadata_df` — per-sequence metadata DataFrame (or ``None``)
    * :attr:`names` — list of identifiers (or ``None``)
    * :attr:`original_lengths` — per-sequence lengths before padding
    * :attr:`target_length` — resolved sequence length
    * :meth:`metadata` — list of per-sequence dicts
    """

    # Subclasses set these during __init__
    _integer_encoded: torch.Tensor | None
    _one_hot: torch.Tensor | None
    _metadata_df: pd.DataFrame | None

    # ------------------------------------------------------------------ #
    # Encoded views
    # ------------------------------------------------------------------ #

    @property
    @abstractmethod
    def integer_encoded(self) -> torch.Tensor:
        """Integer-encoded sequences, shape ``(N, L)``, dtype ``int64``."""

    @property
    def one_hot(self) -> torch.Tensor:
        """One-hot encoded sequences, channels-last ``(N, L, 4)``.

        Default implementation lazily converts from :attr:`integer_encoded`
        via :func:`~enhancerdesigner.utils.sequence_encoding.indices_to_onehot`.
        Subclasses may override for efficiency.
        """
        if self._one_hot is None:
            self._one_hot = indices_to_onehot(self.integer_encoded).float()
        return self._one_hot

    @property
    def padding_mask(self) -> torch.Tensor:
        """Boolean mask, shape ``(N, L)``. ``True`` at padding positions."""
        return self.integer_encoded == PADDING_INDEX

    def prepare_onehot(self, model: BaseModel) -> torch.Tensor:
        """One-hot encode and pad sequences to the model's input length.

        Converts :attr:`integer_encoded` to a channels-last one-hot
        tensor, pads (N-mode) to ``model.input_length`` when necessary,
        moves to the model's device, and enables gradients.

        Parameters
        ----------
        model
            Model whose ``input_length`` and ``bin_size`` determine
            padding and whose device the tensor is placed on.

        Returns
        -------
        ``torch.Tensor``
            One-hot tensor of shape ``(N, model.input_length, 4)``
            with ``requires_grad=True``.

        Raises
        ------
        ValueError
            If the sequence length exceeds ``model.input_length``.
        """
        device = next(model.parameters()).device
        seq_len = self.integer_encoded.shape[1]
        onehot = self.one_hot  # (N, L, 4)

        if seq_len == model.input_length:
            return onehot.float().to(device).requires_grad_(True)

        if seq_len > model.input_length:
            raise ValueError(f"Sequence length {seq_len} exceeds model input length {model.input_length}")

        from enhancerdesigner.utils.sequence_utils import calculate_padding, pad_sequence

        _, left_pad, right_pad = calculate_padding(
            seq_len,
            model.input_length,
            model.bin_size,
            align_to_bins=True,
        )
        padded = pad_sequence(onehot, left_pad, right_pad, mode="N")
        return padded.float().to(device).requires_grad_(True)

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #

    @property
    @abstractmethod
    def metadata_df(self) -> pd.DataFrame | None:
        """Per-sequence metadata DataFrame (one row per sequence)."""

    @property
    def names(self) -> list[str] | None:
        """Human-readable identifiers (from ``metadata_df.index``)."""
        if self._metadata_df is None:
            return None
        return [str(n) for n in self._metadata_df.index]

    @property
    @abstractmethod
    def original_lengths(self) -> list[int]:
        """Length (in bp) of each sequence before padding/cropping."""

    @property
    @abstractmethod
    def target_length(self) -> int | None:
        """Resolved target length (``L`` dimension of encoded tensors)."""

    @abstractmethod
    def metadata(self) -> list[dict]:
        """Per-sequence metadata as a list of dicts."""

    # ------------------------------------------------------------------ #
    # Dunder helpers
    # ------------------------------------------------------------------ #

    @abstractmethod
    def __len__(self) -> int:
        """Number of sequences in the batch."""

    @abstractmethod
    def __repr__(self) -> str: ...
