"""Combined cosine-similarity + log-space MSE loss.

Reimplemented in PyTorch from CREsted:
https://github.com/aertslab/CREsted/blob/71ef0f4fbd9b7c297646350309e4a43606f66dd6/src/crested/tl/losses/_cosinemse_log.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from regrex.utils.logger import setup_logger

__all__ = ["CosineMSELogLoss"]

logger = setup_logger(__name__)


class CosineMSELogLoss(nn.Module):
    """Combined cosine-similarity + log-space MSE loss.

    The final loss is ``weight * cosine_loss + mse_loss`` where:

    * **cosine_loss** measures profile shape disagreement (L2-normalised inputs).
    * **mse_loss** operates in log-compressed space to give meaningful gradients
      across several orders of magnitude.
    * **weight** is the MSE value clamped to ``[min(1, max_weight), max(1, max_weight)]``,
      so MSE dynamically scales the cosine component.

    Args:
        max_weight:
            Controls the dynamic range of the cosine weight, anchored at 1.0.
            When ``max_weight=1`` (default), weight is fixed at 1 (equal contribution).
            When ``max_weight > 1``, high MSE can amplify cosine loss up to ``max_weight``.
            When ``0 < max_weight < 1``, the weight range is ``[max_weight, 1]``.
            Must be non-negative.
        multiplier:
            Scaling factor applied before the log transform: ``log(1 + multiplier * x)``.
            Amplifies small target values so the log provides meaningful compression
            and gradient signal near zero.  Default 1000 (from CREsted).
    """

    def __init__(self, max_weight: float = 1.0, multiplier: float = 1000.0):
        super().__init__()
        if max_weight < 0:
            raise ValueError(f"max_weight must be non-negative, got {max_weight}")
        if max_weight == 0:
            logger.warning("max_weight=0 will zero out the cosine loss component")
        self.max_weight = max_weight
        self.multiplier = multiplier

    @property
    def depends_on_whole_batch(self) -> bool:
        """Whether the loss is not a plain mean over the batch's values.

        With ``max_weight != 1`` the cosine weight is the batch's clamped MSE, so the loss of a
        batch split over ranks is not a weighted mean of the parts' losses.
        """
        return self.max_weight != 1

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute combined cosine + log-MSE loss.

        Args:
            y_pred: Predictions, any shape broadcastable with *y_true*.
            y_true: Targets (non-negative values expected).

        Returns:
            Scalar loss.
        """
        y_true = y_true.float()
        y_pred = y_pred.float()

        # L2 normalize for cosine component
        y_true_norm = F.normalize(y_true, p=2, dim=-1)
        y_pred_norm = F.normalize(y_pred, p=2, dim=-1)

        # Log transform (signed for pred, positive-only for true)
        log_y_pred = torch.log(1 + self.multiplier * y_pred.clamp(min=0)) - torch.log(
            1 + (self.multiplier * y_pred.clamp(max=0)).abs()
        )
        log_y_true = torch.log(1 + self.multiplier * y_true)

        mse_loss = (log_y_pred - log_y_true).pow(2).mean()
        lower_bound = min(1.0, self.max_weight)
        upper_bound = max(1.0, self.max_weight)
        weight = mse_loss.clamp(min=lower_bound, max=upper_bound)

        cosine_loss = -(y_true_norm * y_pred_norm).sum(dim=-1).mean()

        return weight * cosine_loss + mse_loss
