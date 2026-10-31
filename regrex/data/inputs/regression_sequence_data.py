"""Sequence container that also carries aligned continuous regression target(s).

:class:`RegressionSequenceData` is the regression counterpart of
:class:`~regrex.data.inputs.labeled_sequence_data.LabeledSequenceData`: it extends
:class:`~regrex.data.inputs.sequence_data.SequenceData` with per-sequence float target(s), so it
reuses all encoding / crop-pad / validation and adds ``target_names``, ``celltype_names``,
and ``(N, 1, C)`` continuous targets that line up with a GAP/scalar model's ``(B, 1, C)``
output in the MSE path.

Padding defaults to ``N`` (:data:`N_INDEX`) rather than ``SequenceData``'s ``-1``, matching
:class:`LabeledSequenceData`: a single-bin GAP head masks out any bin that is majority
``-1`` padding, which would drop short sequences; ``N`` (one-hot ``[0, 0, 0, 0]``) keeps
the bin valid. (Fixed-length constructs — e.g. the 281 bp lentiMPRA reporter — are never
padded, so this only matters for variable-length inputs.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class RegressionSequenceData(SequenceData):
    """A :class:`SequenceData` with aligned continuous target(s) per sequence."""

    def __init__(
        self,
        sequences: str | list[str],
        targets: np.ndarray | list[float] | torch.Tensor,
        target_names: list[str],
        *,
        input_length: int,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        metadata_df: pd.DataFrame | None = None,
        pad_value: int = N_INDEX,
    ) -> None:
        """Initialize a regression sequence batch.

        Args:
            sequences: DNA strings (``A/C/G/T/N``).
            targets: Continuous targets, shape ``(N,)`` (single target) or ``(N, C)``.
            target_names: Ordered target/track names; index ``i`` is ``target_names[i]``.
            input_length: Target length; sequences are centre cropped/padded to it.
            bin_size: Bin size used for padding alignment.
            device: Device one-hot batches are moved to.
            metadata_df: Optional per-sequence metadata (one row per sequence).
            pad_value: Fill index for padded positions (default :data:`N_INDEX`).

        Raises:
            ValueError: If ``targets`` shape does not match ``sequences`` / ``target_names``.
        """
        super().__init__(
            sequences,
            input_length=input_length,
            bin_size=bin_size,
            device=device,
            metadata_df=metadata_df,
            pad_value=pad_value,
        )
        self.target_names = list(target_names)
        targets_arr = np.asarray(targets, dtype=np.float32)
        if targets_arr.ndim == 1:
            targets_arr = targets_arr[:, None]
        if targets_arr.ndim != 2:
            msg = f"targets must be 1-D or 2-D, got shape {targets_arr.shape}"
            logger.error(msg)
            raise ValueError(msg)
        if targets_arr.shape[0] != len(self):
            msg = f"targets ({targets_arr.shape[0]}) and sequences ({len(self)}) length mismatch"
            logger.error(msg)
            raise ValueError(msg)
        if targets_arr.shape[1] != len(self.target_names):
            msg = f"targets have {targets_arr.shape[1]} column(s) but {len(self.target_names)} target_names"
            logger.error(msg)
            raise ValueError(msg)
        self._targets = torch.as_tensor(targets_arr, dtype=torch.float32)  # (N, C)

    @property
    def num_targets(self) -> int:
        """Number of regression targets ``C``."""
        return len(self.target_names)

    @property
    def celltype_names(self) -> list[str]:
        """Target names, ``C`` entries; the name ``train.py`` reads to size the head."""
        return self.target_names

    def regression_targets(self) -> torch.Tensor:
        """Continuous targets, shape ``(N, 1, C)``, dtype ``float32``.

        The singleton bin axis lines up with a GAP/scalar model's ``(B, 1, C)`` output in
        the MSE path (mirrors :meth:`LabeledSequenceData.one_hot_targets`).
        """
        return self._targets.unsqueeze(1)

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> RegressionSequenceData:
        """Return a new ``RegressionSequenceData`` with the selected rows and their targets.

        Overrides ``SequenceData.__getitem__`` (which would return a target-less
        ``SequenceData`` and silently drop the targets).
        """
        indices = self._normalize_index(key)
        sub_meta = self._metadata_df.iloc[indices].copy() if self._metadata_df is not None else None
        return RegressionSequenceData(
            sequences=[self.raw_sequences[i] for i in indices],
            targets=self._targets[indices].numpy(),
            target_names=self.target_names,
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
            metadata_df=sub_meta,
            pad_value=self._pad_value,
        )
