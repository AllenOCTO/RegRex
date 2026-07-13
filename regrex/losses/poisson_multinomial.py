"""Poisson-multinomial loss (Borzoi) for exact baskerville parity.

Ported to PyTorch from Calico's baskerville ``poisson_multinomial``:
https://github.com/calico/baskerville/blob/main/src/baskerville/metrics.py
(baskerville is Apache-2.0, (c) 2023 Calico LLC).

Significant changes from the reference:

* Reimplemented in PyTorch (reference is TensorFlow/Keras).
* Padding-neutral masking: masked bins contribute exactly zero to both the
  Poisson total and the multinomial term, and per-window normalization uses the
  valid-position count rather than a fixed sequence length.

On an unpadded window the loss matches the baskerville reference bit-for-bit.

A cross-cell-type specificity term (normalizing over the cell-type axis instead
of positions) is intentionally out of scope here; the choice of specificity
metric (cross-entropy vs KL vs log-fold-change) is still under design. Such a
term can be added later without touching the training loop: it is a structure-
aware loss, and ``batch_utils.compute_masked_loss`` already routes the
unflattened ``(output, target, mask)`` window to any loss that sets
``needs_window_structure`` (see the cell-type / factorized-head roadmap issue).
"""

import math

import torch
import torch.nn as nn

from regrex.utils.logger import setup_logger

__all__ = ["PoissonMultinomial"]

logger = setup_logger(__name__)


class PoissonMultinomial(nn.Module):
    r"""Poisson-multinomial loss (Borzoi), matching baskerville.

    The loss decomposes each ``(B, bins, C)`` prediction into a per-track total
    (magnitude) and a per-position distribution (shape)::

        loss = multinomial_pos                       # shape term over positions (axis -2)
             + total_weight * poisson_total          # magnitude term on per-track totals

    * **poisson_total** is a Poisson NLL on the per-track sums over bins.
    * **multinomial_pos** normalizes each position by its per-track total to a
      distribution over positions, scored ``-sum_pos y_true * log p_pred``. It is
      invariant to per-track magnitude scaling and does **not** supervise how
      signal is split across cell types.

    Note on ``total_weight``: at ``total_weight == 1`` the ``s_true * log s_pred``
    contributions cancel and the loss is algebraically equal to plain elementwise
    Poisson NLL, so up-weighting the position-shape term (Borzoi trains at 0.2) is
    the entire point of the decomposition.

    Args:
        total_weight: Weight of the Poisson total (magnitude) term. Default 0.2
            (Borzoi's training value); the baskerville reference defaults to 1.
        epsilon: Small value added to valid positions to avoid ``log(0)``.
        weight_range: Position-weighting range (>= 1). ``1`` (default) gives
            uniform position weights, matching Borzoi training.
        weight_exp: Exponent of the position-weighting kernel (reference default 4).
        rescale: If True, rescale the loss by ``2 / (1 + total_weight)``.

    Shape:
        * ``y_pred``, ``y_true``: ``(B, bins, C)`` (batch, positions/bins, cell types).
        * ``mask``: optional ``(B, bins, C)`` boolean/float validity mask, assumed
          channel-uniform (a bin is valid across all cell types or fully masked).
          If ``None``, all bins are valid.
    """

    #: Signals batch_utils to pass the unflattened ``(B, bins, C)`` tensors + mask
    #: instead of the flattened ``[N_valid, C]`` fast path used by elementwise losses.
    #: Required by the multinomial term, which needs per-window position totals.
    needs_window_structure = True

    def __init__(
        self,
        total_weight: float = 0.2,
        epsilon: float = 1e-7,
        weight_range: float = 1.0,
        weight_exp: int = 4,
        rescale: bool = False,
    ):
        super().__init__()
        if weight_range < 1:
            msg = f"weight_range must be >= 1, got {weight_range}"
            logger.error(msg)
            raise ValueError(msg)
        self.total_weight = total_weight
        self.epsilon = epsilon
        self.weight_range = weight_range
        self.weight_exp = weight_exp
        self.rescale = rescale

    def _position_weights(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Positional weight kernel ``(1, seq_len, 1)`` matching baskerville.

        ``weight_range == 1`` yields uniform (all-ones) weights.
        """
        if self.weight_range == 1:
            return torch.ones((1, seq_len, 1), device=device, dtype=dtype)
        pos_start = -(seq_len / 2 - 0.5)
        positions = torch.arange(pos_start, seq_len / 2 + 0.5, device=device, dtype=dtype)
        sigma = -pos_start / (math.log(self.weight_range) ** (1.0 / self.weight_exp))
        weights = torch.exp(-((positions / sigma) ** self.weight_exp))
        weights = weights / weights.max()
        return weights.view(1, seq_len, 1)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the loss.

        Args:
            y_pred: Predictions ``(B, bins, C)``, non-negative.
            y_true: Targets ``(B, bins, C)``, non-negative.
            mask: Optional validity mask ``(B, bins, C)``; ``None`` treats all bins valid.

        Returns:
            Scalar loss.
        """
        if y_pred.dim() != 3:
            msg = (
                f"PoissonMultinomial expects 3-D (B, bins, C) input, got {tuple(y_pred.shape)}. "
                "This loss needs per-window position structure: pass the unflattened "
                "(B, bins, C) predictions and targets (plus an optional (B, bins, C) "
                "validity mask via mask=), not flattened [N_valid, C] tensors."
            )
            logger.error(msg)
            raise ValueError(msg)

        y_pred = y_pred.float()
        y_true = y_true.float()
        seq_len = y_pred.shape[-2]

        # Per-bin validity (channel-uniform): v[b, l] in {0, 1}, shape (B, bins, 1).
        if mask is None:
            v = torch.ones(y_pred.shape[:-1] + (1,), device=y_pred.device, dtype=y_pred.dtype)
        else:
            v = mask.bool().all(dim=-1, keepdim=True).to(y_pred.dtype)

        pos_w = self._position_weights(seq_len, y_pred.device, y_pred.dtype)  # (1, bins, 1)
        # Effective per-bin weight combines position weighting and validity; padded
        # bins get weight 0 and thus contribute exactly zero everywhere below.
        w = pos_w * v  # (B, bins, 1)

        yt_w = y_true * w
        yp_w = y_pred * w

        # Per-track totals over positions (before epsilon, matching the reference).
        s_true = yt_w.sum(dim=-2)  # (B, C)
        s_pred = yp_w.sum(dim=-2)  # (B, C)
        denom = w.sum(dim=-2)  # (B, 1); valid-weight per window, replaces fixed seq_len

        # A fully-masked window (denom == 0, and s_pred == 0) must contribute exactly
        # zero, not NaN/Inf. Replace its denominators with 1 so the (all-zero)
        # numerators divide cleanly, then exclude it from the final reduction. Windows
        # with >= 1 valid bin are untouched, so parity is preserved.
        window_valid = denom > 0  # (B, 1)
        denom_safe = torch.where(window_valid, denom, torch.ones_like(denom))  # (B, 1)
        s_pred_safe = torch.where(window_valid, s_pred, torch.ones_like(s_pred))  # (B, C)

        poisson_term = (s_pred - s_true * torch.log(s_pred + self.epsilon)) / denom_safe  # (B, C)

        # Epsilon only on valid bins; padded bins stay exactly 0.
        yt_e = yt_w + self.epsilon * v
        yp_e = yp_w + self.epsilon * v

        # Distribution over positions. p_pred uses the pre-epsilon s_pred denominator
        # (reference behaviour). Padded bins have yp_e == 0 -> p_pred == 0; the
        # (1 - v) shift makes log(p_pred) finite there while y_true == 0 zeroes the term.
        p_pred = yp_e / s_pred_safe.unsqueeze(-2)  # (B, bins, C)
        log_p = torch.log(p_pred + (1.0 - v))
        multinomial_pos = -(yt_e * log_p).sum(dim=-2) / denom_safe  # (B, C)

        core = multinomial_pos + self.total_weight * poisson_term  # (B, C)
        if self.rescale:
            core = core * 2.0 / (1.0 + self.total_weight)

        # Mean over valid windows and channels. Fully-masked windows are exactly zero
        # above, so they drop out of the sum and are excluded from the count.
        num_valid = window_valid.sum() * core.shape[-1]
        return core.sum() / num_valid.clamp(min=1)
