"""
High-level SequenceData class for model inference.

Provides a convenient wrapper around raw DNA strings that handles
encoding, padding, and cropping so that downstream code
(``contribution_scores``, ``extract_layer_embeddings``, …) can accept
variable-length inputs without manual preprocessing.

Example
-------
>>> from regrex.data.inputs.sequence_data import SequenceData
>>> seq = SequenceData(["ACGTACGT", "NNACGT"], input_length=16)
>>> seq.integer_encoded.shape   # (2, 16)
>>> seq.one_hot.shape           # (2, 16, 4)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import torch

from regrex.data.inputs.base import BaseSequenceData
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import (
    PADDING_INDEX,
    seq_to_indices,
    validate_dna_sequence,
)
from regrex.utils.sequence_utils import center_pad_or_crop, content_mask_for_length

if TYPE_CHECKING:
    from regrex.models.base import BaseModel

logger = setup_logger(__name__)


class SequenceData(BaseSequenceData):
    """Batch of DNA sequences ready for model consumption.

    The class lazily encodes, pads/crops, and converts sequences so that
    downstream functions can work with a single object instead of
    requiring the user to manually call ``seq_to_indices``,
    ``indices_to_onehot``, etc.

    Parameters
    ----------
    sequences
        One or more DNA strings (``ACGTN``).  A single string is
        automatically wrapped in a list.
    input_length
        Target sequence length in base pairs.  Every sequence is padded
        or centre-cropped to this length.
    bin_size
        Bin size used for padding alignment. Defaults to 1.
    device
        Device that one-hot batches are moved to in
        :meth:`prepare_onehot` / :meth:`iter_onehot_batches`.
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
    >>> seq = SequenceData("ACGTACGT", input_length=16)
    >>> seq.integer_encoded.shape
    torch.Size([1, 16])
    >>> seq.one_hot.shape
    torch.Size([1, 16, 4])
    """

    def __init__(
        self,
        sequences: str | list[str],
        input_length: int,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        metadata_df: pd.DataFrame | None = None,
        pad_value: int = PADDING_INDEX,
    ) -> None:
        self._validate_geometry(input_length, bin_size)

        if isinstance(sequences, str):
            sequences = [sequences]

        if not sequences:
            msg = "At least one sequence must be provided."
            logger.error(msg)
            raise ValueError(msg)

        for i, seq in enumerate(sequences):
            if not seq:
                msg = f"Invalid DNA sequence at index {i}: sequence is empty."
                logger.error(msg)
                raise ValueError(msg)
            if not validate_dna_sequence(seq, allow_n=True, allow_padding=False):
                preview = seq[:40] + ("…" if len(seq) > 40 else "")
                invalid_chars = sorted({c for c in seq if c.upper() not in "ACGTN"})
                msg = (
                    f"Invalid DNA sequence at index {i}: contains "
                    f"invalid character(s) {invalid_chars}. "
                    f"Only A, C, G, T, N are allowed. "
                    f"SequenceData: {preview}"
                )
                logger.error(msg)
                raise ValueError(msg)

        self._raw_sequences: list[str] | None = sequences
        self._content_mask: torch.Tensor | None = None
        self._input_length = int(input_length)
        self._bin_size = int(bin_size)
        self._model_device = device
        self._pad_value = int(pad_value)

        if metadata_df is not None and len(metadata_df) != len(sequences):
            msg = f"metadata_df has {len(metadata_df)} rows but {len(sequences)} sequences were provided."
            logger.error(msg)
            raise ValueError(msg)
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
            from regrex.utils.sequence_encoding import IDX_TO_NUC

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
            return SequenceData.from_integer_encoded(
                integer_encoded=self._integer_encoded[indices].clone(),
                input_length=self._input_length,
                bin_size=self._bin_size,
                device=self._model_device,
                metadata_df=sub_meta,
                content_mask=None if self._content_mask is None else self._content_mask[indices].clone(),
            )
        sub_seqs = [self._raw_sequences[i] for i in indices]
        return SequenceData(
            sequences=sub_seqs,
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
            metadata_df=sub_meta,
            pad_value=self._pad_value,
        )

    @classmethod
    def from_model(
        cls,
        sequences: str | list[str],
        model: BaseModel,
        metadata_df: pd.DataFrame | None = None,
    ) -> SequenceData:
        """Convenience constructor extracting input_length, bin_size, device from a model.

        Parameters
        ----------
        sequences
            One or more DNA strings (``ACGTN``).
        model
            Model whose ``input_length``, ``bin_size`` and parameter
            device define the container geometry.
        metadata_df
            Optional per-sequence metadata DataFrame.

        Returns
        -------
        :class:`SequenceData` bound to the model's geometry and device.
        """
        device = next(model.parameters()).device
        return cls(
            sequences,
            input_length=model.input_length,
            bin_size=model.bin_size,
            device=device,
            metadata_df=metadata_df,
        )

    @classmethod
    def from_integer_encoded(
        cls,
        integer_encoded: torch.Tensor,
        input_length: int,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        metadata_df: pd.DataFrame | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> SequenceData:
        """Build a :class:`SequenceData` from a pre-encoded integer tensor.

        This is the preferred path when you already have an integer
        tensor and want to
        avoid a lossy round-trip through DNA strings (which would clip
        :data:`~regrex.utils.sequence_encoding.PADDING_INDEX`
        positions to ``A``).

        Parameters
        ----------
        integer_encoded
            Integer-encoded sequences, shape ``(N, L)``.  ``L`` must
            equal *input_length*; the tensor is consumed as-is so any
            existing padding markers (``PADDING_INDEX``) are preserved
            end-to-end.
        input_length
            Expected sequence length in base pairs.
        bin_size
            Bin size used for padding alignment. Defaults to 1.
        device
            Device that one-hot batches are moved to.
        metadata_df
            Optional per-sequence metadata DataFrame.
        content_mask
            Optional authoritative boolean content mask ``(N, L)`` (``True`` = content), for
            example from stored padding geometry. Without it, :attr:`content_mask` falls back
            to ``integer_encoded != PADDING_INDEX``.

        Raises
        ------
        ValueError
            If *integer_encoded* is not 2-D, its second dimension does
            not match *input_length*, *metadata_df* row count does
            not match the number of sequences, or *content_mask* is not a boolean
            tensor of the same shape.
        """
        cls._validate_geometry(input_length, bin_size)
        if integer_encoded.ndim != 2:
            msg = f"integer_encoded must be 2-D (N, L); got shape {tuple(integer_encoded.shape)}."
            logger.error(msg)
            raise ValueError(msg)
        if integer_encoded.shape[1] != int(input_length):
            msg = f"integer_encoded length {integer_encoded.shape[1]} does not match input_length {int(input_length)}."
            logger.error(msg)
            raise ValueError(msg)
        if metadata_df is not None and len(metadata_df) != integer_encoded.shape[0]:
            msg = f"metadata_df has {len(metadata_df)} rows but {integer_encoded.shape[0]} sequences were provided."
            logger.error(msg)
            raise ValueError(msg)
        if content_mask is not None and (
            content_mask.dtype != torch.bool or content_mask.shape != integer_encoded.shape
        ):
            msg = (
                f"content_mask must be a boolean tensor of shape {tuple(integer_encoded.shape)}; "
                f"got {content_mask.dtype} {tuple(content_mask.shape)}."
            )
            logger.error(msg)
            raise ValueError(msg)
        instance = object.__new__(cls)
        instance._content_mask = None if content_mask is None else content_mask.cpu()
        instance._raw_sequences = None
        instance._input_length = int(input_length)
        instance._bin_size = int(bin_size)
        instance._model_device = device
        instance._pad_value = PADDING_INDEX
        instance._metadata_df = metadata_df
        instance._integer_encoded = integer_encoded.to(torch.int64)
        return instance

    @classmethod
    def from_integer_encoded_with_model(
        cls,
        integer_encoded: torch.Tensor,
        model: BaseModel,
        metadata_df: pd.DataFrame | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> SequenceData:
        """Build from a pre-encoded integer tensor using a model for geometry.

        Convenience wrapper around :meth:`from_integer_encoded` that
        extracts ``input_length``, ``bin_size``, and device from *model*.

        Parameters
        ----------
        integer_encoded
            Integer-encoded sequences, shape ``(N, L)``.
        model
            Model whose geometry and device define the container.
        metadata_df
            Optional per-sequence metadata DataFrame.
        content_mask
            Optional authoritative content mask, as for :meth:`from_integer_encoded`.
        """
        device = next(model.parameters()).device
        return cls.from_integer_encoded(
            integer_encoded=integer_encoded,
            input_length=model.input_length,
            bin_size=model.bin_size,
            device=device,
            metadata_df=metadata_df,
            content_mask=content_mask,
        )

    # ------------------------------------------------------------------ #
    # Encoded views (lazily computed)
    # ------------------------------------------------------------------ #

    @property
    def integer_encoded(self) -> torch.Tensor:
        """Integer-encoded sequences, shape ``(N, L)``.

        Sequences are centre-padded (with ``pad_value``, default
        :data:`~regrex.utils.sequence_encoding.PADDING_INDEX`)
        to ``model.input_length``.  Built eagerly at construction.

        Returns
        -------
        ``torch.Tensor`` with dtype ``torch.int64``.
        """
        return self._integer_encoded

    @property
    def content_mask(self) -> torch.Tensor:
        """Boolean content mask, shape ``(N, L)``; ``True`` = real content, ``False`` = fill.

        Polarity is fixed (``True`` = content, ``False`` = fill/padding; see
        :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`) and is *independent
        of* ``pad_value``: it is derived from each sequence's original length and the
        centre pad/crop geometry, so it is correct even when padding uses ``N``. There the
        fill-value heuristic ``integer_encoded != PADDING_INDEX`` breaks down: with no
        ``-1`` present it marks *every* position as content, so it cannot distinguish a
        real ``N`` base (genuinely content) from an ``N`` pad (fill) and silently counts
        the padding as content.

        For containers built from a pre-encoded integer tensor
        (:meth:`from_integer_encoded`) the raw lengths are unknown, so the mask falls
        back to ``integer_encoded != PADDING_INDEX`` — correct because that path always
        pads with :data:`~regrex.utils.sequence_encoding.PADDING_INDEX` — unless an explicit
        ``content_mask`` was given there.
        """
        if self._content_mask is not None:
            return self._content_mask
        if self._raw_sequences is None:
            return self._integer_encoded != PADDING_INDEX
        masks = [torch.from_numpy(content_mask_for_length(orig, self._input_length)) for orig in self.original_lengths]
        return torch.stack(masks)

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
                left_pad, right_pad = center_pad_offsets(orig, tl)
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
        encoded = [
            torch.from_numpy(center_pad_or_crop(idx, self._input_length, self._pad_value)) for idx in raw_indices
        ]
        return torch.stack(encoded)
