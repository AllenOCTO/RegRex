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
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pandas as pd
import torch

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, indices_to_onehot
from enhancerdesigner.utils.sequence_utils import calculate_padding, pad_sequence

if TYPE_CHECKING:
    from enhancerdesigner.models.base import BaseModel

logger = setup_logger(__name__)


class BaseSequenceData(ABC):
    """Read-only batch of encoded DNA sequences.

    Subclasses must populate ``_integer_encoded`` and ``_metadata_df``
    during construction.  All other properties are derived from those
    attributes.

    The interface guarantees that any ``BaseSequenceData`` instance
    exposes:

    * :attr:`model` — bound :class:`BaseModel` (defines input length / device)
    * :attr:`integer_encoded` — ``(N, L)`` ``int64`` tensor
    * :attr:`one_hot` — ``(N, L, 4)`` ``float32`` tensor (recomputed lazily)
    * :attr:`padding_mask` — ``(N, L)`` boolean tensor
    * :attr:`device` — device of the underlying integer-encoded tensor
    * :attr:`metadata_df` — per-sequence metadata DataFrame (or ``None``)
    * :attr:`names` — list of identifiers (or ``None``)
    * :attr:`original_lengths` — per-sequence lengths before padding
    * :attr:`target_length` — resolved sequence length (``int``)
    * :meth:`metadata` — list of per-sequence dicts
    * :meth:`prepare_onehot` — full padded one-hot tensor on device
    * :meth:`iter_onehot_batches` — memory-bounded batched iterator
    * :meth:`__getitem__` — slice/index/boolean-mask into a new instance

    Notes
    -----
    The :attr:`one_hot` property re-derives the one-hot tensor from
    :attr:`integer_encoded` on every access and is not cached.
    Callers that need the full tensor on a specific device should use
    :meth:`prepare_onehot`; callers that cannot fit the full tensor in
    memory should use :meth:`iter_onehot_batches`.
    """

    # Subclasses set these during __init__
    _integer_encoded: torch.Tensor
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

        Recomputed from :attr:`integer_encoded` on every access; not
        cached.  For repeated access prefer :meth:`prepare_onehot` or
        :meth:`iter_onehot_batches`.
        """
        return indices_to_onehot(self.integer_encoded).float()

    @property
    def padding_mask(self) -> torch.Tensor:
        """Boolean mask, shape ``(N, L)``. ``True`` at padding positions."""
        return self.integer_encoded == PADDING_INDEX

    @property
    def device(self) -> torch.device:
        """Device of the underlying integer-encoded tensor."""
        return self.integer_encoded.device

    @property
    @abstractmethod
    def model(self) -> BaseModel:
        """Model bound to this data container.

        Defines ``input_length``, ``bin_size``, and the target device
        for one-hot batches.
        """

    # ------------------------------------------------------------------ #
    # Padding helper
    # ------------------------------------------------------------------ #

    def _resolve_padding(self) -> tuple[int, int]:
        """Return ``(left_pad, right_pad)`` to reach ``model.input_length``.

        Returns ``(0, 0)`` when the sequence length already matches.

        Raises
        ------
        ValueError
            If the sequence length exceeds ``model.input_length``.
        """
        model = self.model
        seq_len = self.integer_encoded.shape[1]
        if seq_len == model.input_length:
            return 0, 0
        if seq_len > model.input_length:
            raise ValueError(f"Sequence length {seq_len} exceeds model input length {model.input_length}")
        _, left_pad, right_pad = calculate_padding(
            seq_len,
            model.input_length,
            model.bin_size,
            align_to_bins=True,
        )
        return left_pad, right_pad

    def prepare_onehot(self, requires_grad: bool = False) -> torch.Tensor:
        """One-hot encode and pad sequences to the bound model's input length.

        Converts :attr:`integer_encoded` to a channels-last one-hot
        tensor, pads (N-mode) to ``model.input_length`` when necessary,
        and moves the result to the model's device.

        Parameters
        ----------
        requires_grad
            If ``True``, enable autograd on the returned tensor (a
            detached clone).  Defaults to ``False`` since most callers
            (embeddings, ISM, contribution scoring) do not need
            gradients.  Saliency / IG should set this explicitly or
            clone-and-enable per batch.

        Returns
        -------
        ``torch.Tensor``
            One-hot tensor of shape ``(N, model.input_length, 4)``,
            ``float32``, on the model's device.

        Raises
        ------
        ValueError
            If the sequence length exceeds ``model.input_length``.
        """
        device = next(self.model.parameters()).device
        left_pad, right_pad = self._resolve_padding()
        onehot = self.one_hot
        if left_pad or right_pad:
            onehot = pad_sequence(onehot, left_pad, right_pad, mode="N")
        onehot = onehot.to(device)
        if requires_grad:
            onehot = onehot.detach().clone().requires_grad_(True)
        return onehot

    def iter_onehot_batches(
        self,
        batch_size: int,
        desc: str | None = None,
        requires_grad: bool = False,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield padded one-hot batches moved to the bound model's device.

        Unlike :meth:`prepare_onehot`, this iterator never materialises
        the full one-hot tensor on GPU.  Each batch is taken from the
        CPU integer-encoded tensor, transferred to the model's device,
        one-hot encoded, and (if needed) padded to ``model.input_length``.
        Use this when the full batch would not fit in GPU memory.

        Parameters
        ----------
        batch_size
            Number of sequences per yielded batch.
        desc
            Optional ``tqdm`` description; if provided, the iterator is
            wrapped in a progress bar.
        requires_grad
            If ``True``, each yielded batch is a detached clone with
            ``requires_grad=True``.

        Yields
        ------
        tuple
            ``(start, end, batch)`` where ``batch`` has shape
            ``(end - start, model.input_length, 4)``, dtype ``float32``,
            and lives on the model's device.

        Raises
        ------
        ValueError
            If the sequence length exceeds ``model.input_length``.
        """
        device = next(self.model.parameters()).device
        left_pad, right_pad = self._resolve_padding()
        needs_padding = bool(left_pad or right_pad)

        int_enc = self.integer_encoded
        n_total = int_enc.shape[0]

        n_batches = (n_total + batch_size - 1) // batch_size
        iterator: Iterator[int] = iter(range(0, n_total, batch_size))
        if desc:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=n_batches, desc=desc, unit="batch")

        for start in iterator:
            end = min(start + batch_size, n_total)
            batch_int = int_enc[start:end].to(device)
            batch_oh = indices_to_onehot(batch_int).float()
            if needs_padding:
                batch_oh = pad_sequence(batch_oh, left_pad, right_pad, mode="N")
            if requires_grad:
                batch_oh = batch_oh.detach().clone().requires_grad_(True)
            yield start, end, batch_oh

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #

    @property
    def metadata_df(self) -> pd.DataFrame | None:
        """Per-sequence metadata DataFrame (one row per sequence).

        Default implementation returns ``self._metadata_df``.  Subclasses
        may override.
        """
        return self._metadata_df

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
    def target_length(self) -> int:
        """Resolved target length (``L`` dimension of encoded tensors)."""

    @abstractmethod
    def metadata(self) -> list[dict]:
        """Per-sequence metadata as a list of dicts."""

    def _merge_extra_metadata(self, entry: dict, row_idx: int, reserved: set[str]) -> None:
        """Merge user metadata columns into *entry*, warning on collisions.

        Helper for subclasses' :meth:`metadata` implementations.
        Columns whose names overlap with *reserved* are skipped and a
        warning is emitted.
        """
        if self._metadata_df is None:
            return
        row = self._metadata_df.iloc[row_idx]
        for key, val in row.to_dict().items():
            if key in reserved:
                logger.warning(f"metadata_df column '{key}' collides with a reserved metadata key and will be ignored.")
                continue
            entry[key] = val

    # ------------------------------------------------------------------ #
    # Dunder helpers
    # ------------------------------------------------------------------ #

    @abstractmethod
    def __len__(self) -> int:
        """Number of sequences in the batch."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={len(self)}, target_length={self.target_length})"

    @abstractmethod
    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> BaseSequenceData:
        """Return a new instance containing the selected sequences.

        Parameters
        ----------
        key
            Integer index, slice, list of indices, or boolean mask
            tensor.  Integer indices are wrapped to length 1.
        """

    def _normalize_index(self, key: int | slice | list[int] | torch.Tensor) -> list[int]:
        """Convert a ``__getitem__`` key into a flat list of integer indices.

        Helper for subclasses' :meth:`__getitem__` implementations.
        Supports the same key types as :meth:`__getitem__`.

        Raises
        ------
        IndexError
            If a boolean mask length does not match ``len(self)``.
        TypeError
            If the key type is unsupported.
        """
        if isinstance(key, int):
            return [key if key >= 0 else key + len(self)]
        if isinstance(key, slice):
            return list(range(*key.indices(len(self))))
        if isinstance(key, torch.Tensor):
            if key.dtype == torch.bool:
                if key.numel() != len(self):
                    raise IndexError(f"Boolean mask length {key.numel()} != n_sequences {len(self)}")
                return torch.nonzero(key, as_tuple=False).flatten().tolist()
            return key.flatten().tolist()
        if isinstance(key, list):
            return list(key)
        raise TypeError(f"Unsupported index type: {type(key).__name__}")
