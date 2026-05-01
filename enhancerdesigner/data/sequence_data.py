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
    PADDING_INDEX,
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

        self._raw_sequences: list[str] | None = sequences
        self._input_length = int(model.input_length)
        self._bin_size = int(model.bin_size)
        self._model_device = next(model.parameters()).device

        if metadata_df is not None and len(metadata_df) != len(sequences):
            raise ValueError(f"metadata_df has {len(metadata_df)} rows but {len(sequences)} sequences were provided.")
        self._metadata_df = metadata_df

        # Eagerly build the integer-encoded tensor: cheap, and avoids
        # a per-access None check / type-annotation mismatch with
        # ``BaseSequenceData._integer_encoded: torch.Tensor``.  Sequences
        # longer than ``input_length`` are centre-cropped here
        # (matching the documented contract); shorter sequences are
        # centre-padded with ``PADDING_INDEX``.
        self._integer_encoded: torch.Tensor = self._build_integer_encoded()

    # ------------------------------------------------------------------ #
    # Public properties
    # ------------------------------------------------------------------ #

    @property
    def raw_sequences(self) -> list[str]:
        """Original DNA strings as provided by the caller.

        When the instance was built from a pre-encoded integer tensor
        (via :meth:`from_integer_encoded`), the strings are derived from
        the integer tensor on access, with padding stripped and ``N``
        positions preserved.
        """
        if self._raw_sequences is None:
            from enhancerdesigner.utils.sequence_encoding import IDX_TO_NUC

            decoded: list[str] = []
            for row in self._integer_encoded.tolist():
                # Drop padding (PADDING_INDEX) so length reflects the
                # original (un-padded) sequence; preserve N as 'N'.
                decoded.append("".join(IDX_TO_NUC[i] for i in row if 0 <= i <= 4))
            return decoded
        return self._raw_sequences

    @property
    def original_lengths(self) -> list[int]:
        """Length (in bp) of each raw sequence before padding/cropping."""
        if self._raw_sequences is None:
            # Pre-encoded tensors carry padding markers; the original
            # length is the count of non-padding positions per row.
            return (self._integer_encoded != PADDING_INDEX).sum(dim=1).tolist()
        return [len(s) for s in self._raw_sequences]

    def __len__(self) -> int:
        """Number of sequences in the batch."""
        return int(self._integer_encoded.shape[0])

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> SequenceData:
        """Return a new ``SequenceData`` containing the selected rows.

        Parameters
        ----------
        key
            Integer index, slice, list of indices, or boolean mask
            tensor.
        """
        indices = self._normalize_index(key)
        sub_meta = self._metadata_df.iloc[indices].copy() if self._metadata_df is not None else None
        if self._raw_sequences is None:
            # Slice the encoded tensor directly so padding is preserved.
            return SequenceData._from_integer_encoded_components(
                integer_encoded=self._integer_encoded[indices].clone(),
                input_length=self._input_length,
                bin_size=self._bin_size,
                model_device=self._model_device,
                metadata_df=sub_meta,
            )
        sub_seqs = [self._raw_sequences[i] for i in indices]
        return SequenceData._from_components(
            sequences=sub_seqs,
            input_length=self._input_length,
            bin_size=self._bin_size,
            model_device=self._model_device,
            metadata_df=sub_meta,
        )

    @classmethod
    def _from_components(
        cls,
        sequences: list[str],
        input_length: int,
        bin_size: int,
        model_device: torch.device,
        metadata_df: pd.DataFrame | None = None,
    ) -> SequenceData:
        """Construct a :class:`SequenceData` from already-extracted fields.

        Bypasses the need for a :class:`BaseModel` reference; used by
        :meth:`__getitem__` and by
        :meth:`~enhancerdesigner.data.genomic_data.GenomicData.to_sequence_data`.
        """
        instance = object.__new__(cls)
        instance._raw_sequences = list(sequences)
        instance._input_length = int(input_length)
        instance._bin_size = int(bin_size)
        instance._model_device = model_device
        instance._metadata_df = metadata_df
        instance._integer_encoded = instance._build_integer_encoded()
        return instance

    @classmethod
    def from_integer_encoded(
        cls,
        integer_encoded: torch.Tensor,
        model: BaseModel,
        metadata_df: pd.DataFrame | None = None,
    ) -> SequenceData:
        """Build a :class:`SequenceData` from a pre-encoded integer tensor.

        This is the preferred path when you already have an integer
        tensor (e.g., the output of
        :func:`~enhancerdesigner.inference.encode_and_pad`) and want to
        avoid a lossy round-trip through DNA strings (which would clip
        :data:`~enhancerdesigner.utils.sequence_encoding.PADDING_INDEX`
        positions to ``A``).

        Parameters
        ----------
        integer_encoded
            Integer-encoded sequences, shape ``(N, L)``.  ``L`` must
            equal ``model.input_length``; the tensor is consumed as-is
            so any existing padding markers (``PADDING_INDEX``) are
            preserved end-to-end.
        model
            Model used to extract ``input_length``, ``bin_size`` and the
            target device.  Not stored on the resulting instance.
        metadata_df
            Optional per-sequence metadata DataFrame.

        Raises
        ------
        ValueError
            If *integer_encoded* is not 2-D, its second dimension does
            not match ``model.input_length``, or *metadata_df* row count
            does not match the number of sequences.
        """
        if integer_encoded.ndim != 2:
            raise ValueError(f"integer_encoded must be 2-D (N, L); got shape {tuple(integer_encoded.shape)}.")
        if integer_encoded.shape[1] != int(model.input_length):
            raise ValueError(
                f"integer_encoded length {integer_encoded.shape[1]} does not match "
                f"model.input_length {int(model.input_length)}."
            )
        if metadata_df is not None and len(metadata_df) != integer_encoded.shape[0]:
            raise ValueError(
                f"metadata_df has {len(metadata_df)} rows but {integer_encoded.shape[0]} sequences were provided."
            )
        return cls._from_integer_encoded_components(
            integer_encoded=integer_encoded.to(torch.int64),
            input_length=int(model.input_length),
            bin_size=int(model.bin_size),
            model_device=next(model.parameters()).device,
            metadata_df=metadata_df,
        )

    @classmethod
    def _from_integer_encoded_components(
        cls,
        integer_encoded: torch.Tensor,
        input_length: int,
        bin_size: int,
        model_device: torch.device,
        metadata_df: pd.DataFrame | None = None,
    ) -> SequenceData:
        """Internal counterpart to :meth:`_from_components` for pre-encoded data."""
        instance = object.__new__(cls)
        instance._raw_sequences = None
        instance._input_length = int(input_length)
        instance._bin_size = int(bin_size)
        instance._model_device = model_device
        instance._metadata_df = metadata_df
        instance._integer_encoded = integer_encoded
        return instance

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
        tl = self._input_length
        names = self.names
        reserved = {"original_length", "target_length", "left_pad", "right_pad", "name"}
        result = []
        raw_sources = self._raw_sequences if self._raw_sequences is not None else self.raw_sequences
        for i, seq in enumerate(raw_sources):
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
        encoded = [torch.from_numpy(center_pad_or_crop(idx, self._input_length)) for idx in raw_indices]
        return torch.stack(encoded)
