"""NaN-masked mean squared error for masked multi-task regression."""

import torch
import torch.nn as nn

from regrex.utils.logger import setup_logger

__all__ = ["MaskedMSELoss"]

logger = setup_logger(__name__)


class MaskedMSELoss(nn.Module):
    r"""Mean squared error over observed entries; ``NaN`` targets are ignored.

    For masked multi-task regression an unmeasured track of a sample is marked ``NaN``
    (see :class:`~regrex.data.sequence_regression.SequenceRegressionDataModule` with
    ``allow_nan_targets=True``). Those entries drop out of the loss, so each sample
    back-propagates only through the tracks it actually measured. With no ``NaN`` present
    this is identical to :class:`torch.nn.MSELoss` (``reduction="mean"``).

    ``needs_window_structure`` makes ``batch_utils.compute_masked_loss`` route the intact
    ``(B, output_bins, C)`` predictions/targets and the ``(B, output_bins, C)`` content mask here, rather
    than the flattened ``(N_valid, C)`` fast path — the per-track ``NaN`` pattern is not
    channel-uniform, so the validity mask must be applied elementwise at this level.

    Shape:
        * ``y_pred``, ``y_true``: ``(B, output_bins, C)`` (batch, output bins, cell types).
        * ``mask``: optional ``(B, output_bins, C)`` boolean/float content mask (``True`` = valid
          bin); combined elementwise with ``~isnan(y_true)``. ``None`` treats all bins valid.
    """

    #: Signals batch_utils to pass the unflattened ``(B, bins, C)`` tensors + mask instead
    #: of the flattened fast path, so the elementwise ``NaN`` mask can be applied here.
    needs_window_structure = True

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the masked MSE.

        Args:
            y_pred: Predictions ``(B, bins, C)``.
            y_true: Targets ``(B, bins, C)``; ``NaN`` marks an unmeasured entry to ignore.
            mask: Optional content mask ``(B, bins, C)``; ``None`` treats all bins valid.

        Returns:
            Scalar MSE over the valid entries. A batch with no valid entry returns a
            graph-preserving zero (rather than ``NaN`` from a 0/0 mean).
        """
        if y_pred.dim() != 3:
            msg = (
                f"MaskedMSELoss expects 3-D (B, output_bins, C) input, got {tuple(y_pred.shape)}. "
                "This loss requires unflattened tensors so per-track NaN targets can be masked elementwise."
            )
            logger.error(msg)
            raise ValueError(msg)

        if y_pred.shape != y_true.shape:
            msg = (
                "MaskedMSELoss expects matching shapes, got "
                f"y_pred {tuple(y_pred.shape)} vs y_true {tuple(y_true.shape)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        if mask is not None and mask.shape != y_pred.shape:
            msg = (
                "MaskedMSELoss expects mask shape matching y_pred/y_true, got "
                f"mask {tuple(mask.shape)} vs y_pred {tuple(y_pred.shape)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        valid = ~torch.isnan(y_true)
        if mask is not None:
            valid = valid & mask.bool()
        if not valid.any():
            return (y_pred * 0.0).sum()
        diff = (y_pred - y_true)[valid]
        return diff.square().mean()
