"""
PyTorch Dataset for MPRA (Massively Parallel Reporter Assay) data.

Sequences are stored as integer-encoded tensors following the project convention
(A=0, C=1, G=2, T=3, N=4, padding=-1).  One-hot encoding is applied on the fly
by :meth:`MPRABaseModel.forward`.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import seq_to_indices

logger = setup_logger(__name__)


class MPRADataset(Dataset):
    """
    Dataset for MPRA activity prediction.

    Holds integer-encoded sequences and float32 activity targets.  Each item
    is a ``(sequence, target)`` tuple where:

    * ``sequence`` has shape ``(L,)`` and dtype ``torch.int64`` (variable-length
      per sample; batches are padded by :func:`collate_mpra`).
    * ``target`` has shape ``(1, num_outputs)`` and dtype ``torch.float32``,
      matching the ``(B, 1, num_outputs)`` convention used by
      :class:`~enhancerdesigner.mpra.mpra_model.MPRABaseModel`.

    Parameters
    ----------
    sequences:
        List of DNA sequence strings.  May contain A, C, G, T, N (case-
        insensitive) and the project padding character ``"."``.
    targets:
        Activity measurements of shape ``(N, num_outputs)`` where
        ``N == len(sequences)``.
    target_names:
        Names of the output tracks; length must equal ``targets.shape[1]``.

    Examples
    --------
    >>> seqs = ["ACGT", "TGCA"]
    >>> tgts = np.array([[1.0, 2.0], [3.0, 4.0]])
    >>> ds = MPRADataset(seqs, tgts, ["brain", "liver"])
    >>> seq, target = ds[0]
    >>> seq.shape, target.shape
    (torch.Size([4]), torch.Size([1, 2]))
    """

    def __init__(
        self,
        sequences: list[str],
        targets: np.ndarray,
        target_names: list[str],
    ) -> None:
        targets = np.asarray(targets, dtype=np.float32)

        if len(sequences) != len(targets):
            raise ValueError(
                f"len(sequences)={len(sequences)} must equal len(targets)={len(targets)}"
            )
        if targets.ndim != 2:
            raise ValueError(
                f"targets must be 2-D (N, num_outputs), got shape {targets.shape}"
            )
        if len(target_names) != targets.shape[1]:
            raise ValueError(
                f"len(target_names)={len(target_names)} must equal "
                f"targets.shape[1]={targets.shape[1]}"
            )

        self._seqs: list[torch.Tensor] = [
            torch.from_numpy(seq_to_indices(s).astype(np.int64)) for s in sequences
        ]
        self._targets = torch.from_numpy(np.array(targets, dtype=np.float32))
        self._target_names = list(target_names)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._seqs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return ``(sequence, target)`` for sample ``idx``.

        Returns
        -------
        sequence:
            Integer-encoded DNA of shape ``(L,)`` and dtype ``torch.int64``.
        target:
            Activity tensor of shape ``(1, num_outputs)`` and dtype
            ``torch.float32``, with the leading ``1`` representing the single
            output bin.
        """
        return self._seqs[idx], self._targets[idx].unsqueeze(0)  # (L,), (1, C)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str]:
        """Names of the output tracks."""
        return self._target_names

    @property
    def celltype_names(self) -> list[str]:
        """Alias for :attr:`target_names`; matches the interface of other dataset classes."""
        return self._target_names

    @property
    def num_outputs(self) -> int:
        """Number of output tracks."""
        return len(self._target_names)
