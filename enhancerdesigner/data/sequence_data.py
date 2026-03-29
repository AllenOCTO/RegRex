"""
High-level SequenceData class for model inference.

Provides a convenient wrapper around raw DNA strings that handles
encoding, padding, and cropping so that downstream code
(``contribution_scores``, ``extract_layer_embeddings``, …) can accept
variable-length inputs without manual preprocessing.

Example
-------
>>> from enhancerdesigner.data.sequence_data import SequenceData
>>> seq = SequenceData(["ACGTACGT", "NNACGT"], target_length=196_608)
>>> seq.integer_encoded.shape   # (2, 196_608)
>>> seq.one_hot.shape           # (2, 196_608, 4)
"""

from __future__ import annotations

import pandas as pd
import torch

from enhancerdesigner.utils.sequence_encoding import (
    PADDING_INDEX,
    indices_to_onehot,
    seq_to_indices,
    validate_dna_sequence,
)
from enhancerdesigner.utils.sequence_utils import center_pad_or_crop


class SequenceData:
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
    target_length
        Pad or centre-crop every sequence to this length.  When
        omitted the longest sequence in the batch determines *L*.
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
    >>> seq = SequenceData("ACGTACGT", target_length=16)
    >>> seq.integer_encoded.shape
    torch.Size([1, 16])
    >>> seq.one_hot.shape
    torch.Size([1, 16, 4])
    """

    def __init__(
        self,
        sequences: str | list[str],
        target_length: int | None = None,
        metadata_df: pd.DataFrame | None = None,
    ) -> None:
        if target_length is not None:
            if not isinstance(target_length, int) or target_length <= 0:
                raise ValueError(f"target_length must be a positive integer or None, got {target_length!r}.")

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

        if metadata_df is not None and len(metadata_df) != len(sequences):
            raise ValueError(f"metadata_df has {len(metadata_df)} rows but {len(sequences)} sequences were provided.")
        self._metadata_df = metadata_df
        self._target_length: int | None = target_length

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
        """Human-readable identifiers inferred from ``metadata_df.index``."""
        if self._metadata_df is None:
            return None
        return [str(n) for n in self._metadata_df.index]

    @property
    def metadata_df(self) -> pd.DataFrame | None:
        """User-supplied metadata DataFrame (one row per sequence)."""
        return self._metadata_df

    @property
    def original_lengths(self) -> list[int]:
        """Length (in bp) of each raw sequence before padding/cropping."""
        return [len(s) for s in self._raw_sequences]

    @property
    def target_length(self) -> int | None:
        """Resolved target length.

        If the user provided a target length explicitly, that value is
        returned. Otherwise, if the integer-encoded representation has
        already been built, the length dimension of that tensor is
        returned. If neither is available yet, ``None`` is returned.
        """
        if self._target_length is not None:
            return self._target_length
        if self._integer_encoded is not None:
            return int(self._integer_encoded.shape[1])
        return None

    def __len__(self) -> int:
        """Number of sequences in the batch."""
        return len(self._raw_sequences)

    def __repr__(self) -> str:
        tl = self.target_length
        return f"SequenceData(n={len(self)}, original_lengths={self.original_lengths}, target_length={tl})"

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
        ``left_pad``, ``right_pad``, and ``name`` (from
        ``metadata_df.index``).  Any extra columns in ``metadata_df``
        are included as well.
        """
        tl = self.integer_encoded.shape[1]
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
            if self._metadata_df is not None:
                row = self._metadata_df.iloc[i]
                for key, val in row.to_dict().items():
                    if key not in reserved:
                        entry[key] = val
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

        encoded = [torch.from_numpy(center_pad_or_crop(idx, tl)) for idx in raw_indices]
        return torch.stack(encoded)
