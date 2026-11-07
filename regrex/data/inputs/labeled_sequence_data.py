"""Sequence container that also carries an aligned categorical label.

:class:`LabeledSequenceData` extends :class:`~regrex.data.inputs.sequence_data.SequenceData`
(and therefore :class:`~regrex.data.inputs.base.BaseSequenceData`) with a per-sequence class
index, so it reuses all encoding / crop-pad / validation and can be consumed anywhere a
``BaseSequenceData`` is expected (e.g. ``iter_onehot_batches``). It adds the pieces a
categorical classifier needs — ``class_names``, ``celltype_names``, and one-hot
``(N, 1, C)`` targets — without duplicating any of ``SequenceData``'s logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.data.targets.encoding import one_hot_targets
from regrex.utils.crop_geometry import center_pad_offsets
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX

logger = setup_logger(__name__)


class LabeledSequenceData(SequenceData):
    """A :class:`SequenceData` with an aligned integer class label per sequence.

    Padding defaults to ``N`` (:data:`N_INDEX`) rather than ``SequenceData``'s ``-1``.
    The masks do not depend on the pad value: a GAP model excludes fill from its pool via
    ``content_mask`` (no dilution) and the loss-side bin mask keeps a single-bin sample
    on any content (no drop). The pad value can still change predictions and the loss,
    because convolutions read fill next to content before the masked pool.
    """

    def __init__(
        self,
        sequences: str | list[str],
        labels: np.ndarray | list[int] | torch.Tensor,
        class_names: list[str],
        *,
        input_length: int,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        metadata_df: pd.DataFrame | None = None,
        pad_value: int = N_INDEX,
    ) -> None:
        """Initialize a labeled sequence batch.

        Args:
            sequences: DNA strings (``A/C/G/T/N``).
            labels: Integer class indices ``(N,)`` into ``class_names``.
            class_names: Ordered class names; index ``i`` is class ``class_names[i]``.
            input_length: Target length; sequences are centre cropped/padded to it.
            bin_size: Bin size used for padding alignment.
            device: Device one-hot batches are moved to.
            metadata_df: Optional per-sequence metadata (one row per sequence).
            pad_value: Fill index for padded positions (default :data:`N_INDEX`).

        Raises:
            ValueError: If ``labels`` length does not match ``sequences``, or any label
                is out of ``[0, len(class_names))``.
        """
        super().__init__(
            sequences,
            input_length=input_length,
            bin_size=bin_size,
            device=device,
            metadata_df=metadata_df,
            pad_value=pad_value,
        )
        self.class_names = list(class_names)
        labels_arr = np.asarray(labels)
        if labels_arr.shape[0] != len(self):
            msg = f"labels ({labels_arr.shape[0]}) and sequences ({len(self)}) length mismatch"
            logger.error(msg)
            raise ValueError(msg)
        if labels_arr.size and (labels_arr.min() < 0 or labels_arr.max() >= len(self.class_names)):
            msg = f"labels must be in [0, {len(self.class_names)}); got range [{labels_arr.min()}, {labels_arr.max()}]"
            logger.error(msg)
            raise ValueError(msg)
        self.labels = torch.as_tensor(labels_arr, dtype=torch.long)

    @property
    def num_classes(self) -> int:
        """Number of classes ``C``."""
        return len(self.class_names)

    @property
    def celltype_names(self) -> list[str]:
        """Class names, ``C`` entries; the name ``train.py`` reads to size the head."""
        return self.class_names

    @property
    def padding_mask(self) -> torch.Tensor:
        """Boolean ``(N, L)`` mask, ``True`` at padded positions.

        Overrides the base (which infers padding from ``== PADDING_INDEX``) because
        padding here uses ``N``, not ``-1``. Derived from the original sequence lengths
        and centre alignment so it is correct for any ``pad_value``.
        """
        length = self._input_length
        mask = torch.zeros(len(self), length, dtype=torch.bool)
        for i, orig in enumerate(self.original_lengths):
            if orig >= length:
                continue
            left, right = center_pad_offsets(orig, length)
            mask[i, :left] = True
            mask[i, length - right :] = True
        return mask

    def one_hot_targets(self) -> torch.Tensor:
        """One-hot class targets, shape ``(N, 1, C)``, dtype ``float32``.

        The singleton bin axis makes the target line up with a GAP model's
        ``(B, 1, C)`` output in the ``CrossEntropyLoss`` (class-probability) path.
        """
        return torch.from_numpy(one_hot_targets(self.labels.numpy(), self.num_classes))

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> LabeledSequenceData:
        """Return a new ``LabeledSequenceData`` with the selected rows and their labels.

        Overrides ``SequenceData.__getitem__`` (which would return a label-less
        ``SequenceData`` and silently drop the labels).
        """
        indices = self._normalize_index(key)
        sub_meta = self._metadata_df.iloc[indices].copy() if self._metadata_df is not None else None
        return LabeledSequenceData(
            sequences=[self.raw_sequences[i] for i in indices],
            labels=self.labels[indices],
            class_names=self.class_names,
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
            metadata_df=sub_meta,
            pad_value=self._pad_value,
        )
