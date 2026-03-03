"""
Reimplemented in Pytorch from CREsted:
https://github.com/aertslab/CREsted/blob/71ef0f4fbd9b7c297646350309e4a43606f66dd6/src/crested/tl/losses/_cosinemse_log.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["CosineMSELogLoss"]


class CosineMSELogLoss(nn.Module):
    def __init__(self, max_weight: float = 1.0, multiplier: float = 1000.0):
        super().__init__()
        self.max_weight = max_weight
        self.multiplier = multiplier

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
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
        abs_mse = mse_loss.abs()
        lower_bound = min(1.0, self.max_weight)
        upper_bound = max(1.0, self.max_weight)
        weight = abs_mse.clamp(min=lower_bound, max=upper_bound)

        cosine_loss = -(y_true_norm * y_pred_norm).sum(dim=-1).mean()

        return weight * cosine_loss + mse_loss
