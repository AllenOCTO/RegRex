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

    Subclasses must populate ``_integer_encoded``, ``_metadata_df``,
    ``_input_length``, ``_bin_size``, and ``_model_device`` during
    construction.  All other properties are derived from those
    attributes.

    The interface guarantees that any ``BaseSequenceData`` instance
    exposes:

    * :attr:`input_length` — target sequence length (``int``)
    * :attr:`bin_size` — bin size used for padding alignment (``int``)
    * :attr:`model_device` — device that one-hot batches are moved to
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
    _input_length: int
    _bin_size: int
    _model_device: torch.device

    # ------------------------------------------------------------------ #
    # Geometry validation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate_geometry(input_length: int, bin_size: int) -> None:
        """Validate geometry parameters at construction time.

        Raises
        ------
        ValueError
            If *input_length* is not positive or *bin_size* is less than 1.
        """
        if input_length <= 0:
            msg = f"input_length must be > 0, got {input_length}"
            logger.error(msg)
            raise ValueError(msg)
        if bin_size < 1:
            msg = f"bin_size must be >= 1, got {bin_size}"
            logger.error(msg)
            raise ValueError(msg)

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
    def input_length(self) -> int:
        """Target sequence length (``L`` dimension of encoded tensors)."""
        return self._input_length

    @property
    def bin_size(self) -> int:
        """Bin size used for padding alignment."""
        return self._bin_size

    @property
    def model_device(self) -> torch.device:
        """Device that one-hot batches are moved to in :meth:`prepare_onehot`."""
        return self._model_device

    def assert_compatible_with(self, model: BaseModel) -> None:
        """Raise ``ValueError`` if *model* is not compatible with this batch.

        Verifies that ``model.spec`` geometry (``input_length``,
        ``bin_size``) and the device of ``model``'s parameters match the
        values cached on this container at construction time.  Call this
        at the start of any function that takes both a
        :class:`BaseSequenceData` and a model and forwards batches from
        the former through the latter — the container's
        :meth:`prepare_onehot` / :meth:`iter_onehot_batches` rely on the
        cached values, so a mismatch silently produces wrong-shape
        inputs, wrong padding, or device errors.

        Parameters
        ----------
        model
            Model that batches from this container will be fed to.

        Raises
        ------
        ValueError
            If ``input_length``, ``bin_size``, or device disagree.
        """
        spec = model.spec
        mismatches: list[str] = []
        if spec.input_length != self._input_length:
            mismatches.append(f"input_length: data={self._input_length}, model={spec.input_length}")
        if spec.bin_size != self._bin_size:
            mismatches.append(f"bin_size: data={self._bin_size}, model={spec.bin_size}")
        try:
            model_device = next(model.parameters()).device
        except StopIteration:  # pragma: no cover - models without parameters are rare
            model_device = self._model_device
        if model_device != self._model_device:
            mismatches.append(f"device: data={self._model_device}, model={model_device}")
        if mismatches:
            raise ValueError(
                f"{type(self).__name__} is not compatible with the provided model: " + "; ".join(mismatches)
            )

    # ------------------------------------------------------------------ #
    # Padding helper
    # ------------------------------------------------------------------ #

    def _resolve_padding(self) -> tuple[int, int]:
        """Return ``(left_pad, right_pad)`` to reach :attr:`input_length`.

        Returns ``(0, 0)`` when the sequence length already matches.

        Raises
        ------
        ValueError
            If the sequence length exceeds :attr:`input_length`.
        """
        seq_len = self.integer_encoded.shape[1]
        if seq_len == self._input_length:
            return 0, 0
        if seq_len > self._input_length:
            raise ValueError(f"Sequence length {seq_len} exceeds input length {self._input_length}")
        _, left_pad, right_pad = calculate_padding(
            seq_len,
            self._input_length,
            self._bin_size,
            align_to_bins=True,
        )
        return left_pad, right_pad

    def prepare_onehot(self, requires_grad: bool = False) -> torch.Tensor:
        """One-hot encode and pad sequences to :attr:`input_length`.

        Converts :attr:`integer_encoded` to a channels-last one-hot
        tensor, pads (N-mode) to :attr:`input_length` when necessary,
        and moves the result to :attr:`model_device`.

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
            One-hot tensor of shape ``(N, input_length, 4)``,
            ``float32``, on :attr:`model_device`.

        Raises
        ------
        ValueError
            If the sequence length exceeds :attr:`input_length`.
        """
        device = self._model_device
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
        """Yield padded one-hot batches moved to :attr:`model_device`.

        Unlike :meth:`prepare_onehot`, this iterator never materialises
        the full one-hot tensor on GPU.  Each batch is taken from the
        CPU integer-encoded tensor, transferred to :attr:`model_device`,
        one-hot encoded, and (if needed) padded to :attr:`input_length`.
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
            ``(end - start, input_length, 4)``, dtype ``float32``,
            and lives on :attr:`model_device`.

        Raises
        ------
        ValueError
            If the sequence length exceeds :attr:`input_length`.
        """
        device = self._model_device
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
    def target_length(self) -> int:
        """Alias for :attr:`input_length` (kept for backward compatibility)."""
        return self._input_length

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
        return f"{type(self).__name__}(n={len(self)}, target_length={self._input_length})"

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
