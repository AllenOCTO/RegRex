"""
High-level SequenceData class for model inference.

Provides a convenient wrapper around raw DNA strings that handles
encoding, padding, and cropping so that downstream code
(``contribution_scores``, ``extract_layer_embeddings``, …) can accept
variable-length inputs without manual preprocessing.

Example
-------
>>> from enhancerdesigner.data.sequence_data import SequenceData
>>> seq = SequenceData(["ACGTACGT", "NNACGT"], model=my_model)
>>> seq.integer_encoded.shape   # (2, my_model.input_length)
>>> seq.one_hot.shape           # (2, my_model.input_length, 4)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import torch

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.utils.sequence_encoding import (
    seq_to_indices,
    validate_dna_sequence,
)
from enhancerdesigner.utils.sequence_utils import center_pad_or_crop

if TYPE_CHECKING:
    from enhancerdesigner.models.base import BaseModel


class SequenceData(BaseSequenceData):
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
        :class:`~enhancerdesigner.models.base.BaseModel` this batch
        will be fed to.  Bound at construction so downstream calls
        (:meth:`prepare_onehot`, :meth:`iter_onehot_batches`) do not
        need to re-pass it.  ``model.input_length`` defines the
        target length that every sequence is padded or centre-cropped to.
    metadata_df
        Optional :class:`pandas.DataFrame` with one row per sequence.
        The DataFrame index is used as sequence names.  Any extra
        columns are preserved and returned by :meth:`metadata`.

    Raises
    ------
    ValueError
        If any input string is not a valid DNA sequence, or if
        *metadata_df* row count does not match the number of sequences.

    Examples
    --------
    >>> seq = SequenceData("ACGTACGT", model=my_model)
    >>> seq.integer_encoded.shape
    torch.Size([1, 16])
    >>> seq.one_hot.shape
    torch.Size([1, 16, 4])
    """

    def __init__(
        self,
        sequences: str | list[str],
        model: BaseModel,
        metadata_df: pd.DataFrame | None = None,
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
                    f"SequenceData: {preview}"
                )

        self._raw_sequences: list[str] = sequences
        self._model = model
        self._target_length: int = int(model.input_length)

        if metadata_df is not None and len(metadata_df) != len(sequences):
            raise ValueError(f"metadata_df has {len(metadata_df)} rows but {len(sequences)} sequences were provided.")
        self._metadata_df = metadata_df

        # Eagerly build the integer-encoded tensor: cheap, and avoids
        # a per-access None check / type-annotation mismatch with
        # ``BaseSequenceData._integer_encoded: torch.Tensor``.  Sequences
        # longer than ``model.input_length`` are centre-cropped here
        # (matching the documented contract); shorter sequences are
        # centre-padded with ``PADDING_INDEX``.
        self._integer_encoded: torch.Tensor = self._build_integer_encoded()

    # ------------------------------------------------------------------ #
    # Public properties
    # ------------------------------------------------------------------ #

    @property
    def raw_sequences(self) -> list[str]:
        """Original DNA strings as provided by the caller."""
        return self._raw_sequences

    @property
    def model(self) -> BaseModel:
        """Model bound to this batch (set at construction)."""
        return self._model

    @property
    def original_lengths(self) -> list[int]:
        """Length (in bp) of each raw sequence before padding/cropping."""
        return [len(s) for s in self._raw_sequences]

    @property
    def target_length(self) -> int:
        """Resolved target length (``model.input_length``)."""
        return self._target_length

    def __len__(self) -> int:
        """Number of sequences in the batch."""
        return len(self._raw_sequences)

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> SequenceData:
        """Return a new ``SequenceData`` containing the selected rows.

        Parameters
        ----------
        key
            Integer index, slice, list of indices, or boolean mask
            tensor.
        """
        indices = self._normalize_index(key)
        sub_seqs = [self._raw_sequences[i] for i in indices]
        sub_meta = self._metadata_df.iloc[indices].copy() if self._metadata_df is not None else None
        return SequenceData(sub_seqs, model=self._model, metadata_df=sub_meta)

    # ------------------------------------------------------------------ #
    # Encoded views (lazily computed)
    # ------------------------------------------------------------------ #

    @property
    def integer_encoded(self) -> torch.Tensor:
        """Integer-encoded sequences, shape ``(N, L)``.

        Sequences are centre-padded (with
        :data:`~enhancerdesigner.utils.sequence_encoding.PADDING_INDEX`)
        to ``model.input_length``.  Built eagerly at construction.

        Returns
        -------
        ``torch.Tensor`` with dtype ``torch.int64``.
        """
        return self._integer_encoded

    # ------------------------------------------------------------------ #
    # Metadata helpers
    # ------------------------------------------------------------------ #

    def metadata(self) -> list[dict]:
        """Per-sequence metadata dictionaries.

        Each dict contains ``original_length``, ``target_length``,
        ``left_pad``, ``right_pad``, and ``name`` (from
        ``metadata_df.index``).  Any extra columns in ``metadata_df``
        are included as well; columns whose names overlap with the
        reserved keys are skipped (with a warning).
        """
        tl = self._target_length
        names = self.names
        reserved = {"original_length", "target_length", "left_pad", "right_pad", "name"}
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
            if names is not None:
                entry["name"] = names[i]
            self._merge_extra_metadata(entry, i, reserved)
            result.append(entry)
        return result

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _build_integer_encoded(self) -> torch.Tensor:
        """Encode raw strings and pad/crop to the resolved target length."""
        raw_indices = [seq_to_indices(s) for s in self._raw_sequences]
        encoded = [torch.from_numpy(center_pad_or_crop(idx, self._target_length)) for idx in raw_indices]
        return torch.stack(encoded)
