"""Poisson-multinomial loss with an opt-in cross-cell-type specificity term.

The Poisson + position-multinomial core is ported to PyTorch from Calico's
baskerville ``poisson_multinomial``:
https://github.com/calico/baskerville/blob/main/src/baskerville/metrics.py
(baskerville is Apache-2.0, (c) 2023 Calico LLC).

Significant changes from the reference:

* Reimplemented in PyTorch (reference is TensorFlow/Keras).
* Padding-neutral masking: masked bins contribute exactly zero to both the
  Poisson total and the multinomial term, and per-window normalization uses the
  valid-position count rather than a fixed sequence length.
* Added an opt-in ``celltype_weight`` term that applies the same multinomial
  construction over the cell-type axis instead of the position axis, supervising
  cross-cell-type specificity (an axis the position multinomial cannot see).

With ``celltype_weight == 0`` (default) the loss reduces bit-for-bit to the
baskerville reference on an unpadded window.
"""

import math

import torch
import torch.nn as nn

from regrex.utils.logger import setup_logger

__all__ = ["PoissonMultinomial"]

logger = setup_logger(__name__)


class PoissonMultinomial(nn.Module):
    r"""Poisson-multinomial loss (Borzoi) with an opt-in cell-type specificity term.

    The loss decomposes each ``(B, bins, C)`` prediction into a per-track total
    (magnitude) and a per-position distribution (shape), following baskerville::

        loss = multinomial_pos                       # shape term over positions (axis -2)
             + total_weight   * poisson_total        # magnitude term on per-track totals
             + celltype_weight * multinomial_ct      # EXTENSION: shape term over cell types (axis -1)

    * **poisson_total** is a Poisson NLL on the per-track sums over bins.
    * **multinomial_pos** normalizes each position by its per-track total to a
      distribution over positions, scored ``-sum_pos y_true * log p_pred``. It is
      invariant to per-track magnitude scaling and does **not** supervise how
      signal is split across cell types.
    * **multinomial_ct** (only evaluated when ``celltype_weight != 0``) applies the
      same construction over the cell-type axis: ``q_pred = y_pred / sum_C y_pred``
      scored ``-sum_C y_true * log q_pred``, giving a signal-weighted per-bin
      cross-entropy across cell types. It catches specificity errors that
      ``multinomial_pos`` structurally cannot (see tests).

    With ``celltype_weight == 0`` the cell-type term is short-circuited (not
    computed) and the loss is identical to the baskerville reference on an
    unpadded window.

    Note on ``total_weight``: at ``total_weight == 1`` the ``s_true * log s_pred``
    contributions cancel and the loss is algebraically equal to plain elementwise
    Poisson NLL, so up-weighting the position-shape term (Borzoi trains at 0.2) is
    the entire point of the decomposition.

    Args:
        total_weight: Weight of the Poisson total (magnitude) term. Default 0.2
            (Borzoi's training value); the baskerville reference defaults to 1.
        celltype_weight: Weight of the cross-cell-type multinomial term. Default
            0.0 (exact Borzoi parity). Set > 0 to opt into specificity supervision;
            the right value depends on the relative scale of the position vs
            cell-type cross-entropies on the data and should be swept.
        epsilon: Small value added to valid positions to avoid ``log(0)``.
        weight_range: Position-weighting range (>= 1). ``1`` (default) gives
            uniform position weights, matching Borzoi training.
        weight_exp: Exponent of the position-weighting kernel (reference default 4).
        rescale: If True, rescale the Borzoi core by ``2 / (1 + total_weight)``.

    Shape:
        * ``y_pred``, ``y_true``: ``(B, bins, C)`` (batch, positions/bins, cell types).
        * ``mask``: optional ``(B, bins, C)`` boolean/float validity mask. The mask
          is assumed channel-uniform (a bin is valid across all cell types or fully
          masked); the cell-type term relies on this. If ``None``, all bins are valid.
    """

    #: Signals batch_utils to pass the unflattened ``(B, bins, C)`` tensors + mask
    #: instead of the flattened ``[N_valid, C]`` fast path used by elementwise losses.
    needs_window_structure = True

    def __init__(
        self,
        total_weight: float = 0.2,
        celltype_weight: float = 0.0,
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
        if celltype_weight < 0:
            msg = f"celltype_weight must be non-negative, got {celltype_weight}"
            logger.error(msg)
            raise ValueError(msg)
        self.total_weight = total_weight
        self.celltype_weight = celltype_weight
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
                "This loss needs per-window position structure; pass the unflattened "
                "(B, bins, C) tensors with mask= (do not flatten batch and positions)."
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

        poisson_term = (s_pred - s_true * torch.log(s_pred + self.epsilon)) / denom  # (B, C)

        # Epsilon only on valid bins; padded bins stay exactly 0.
        yt_e = yt_w + self.epsilon * v
        yp_e = yp_w + self.epsilon * v

        # Distribution over positions. p_pred uses the pre-epsilon s_pred denominator
        # (reference behaviour). Padded bins have yp_e == 0 -> p_pred == 0; the
        # (1 - v) shift makes log(p_pred) finite there while y_true == 0 zeroes the term.
        p_pred = yp_e / s_pred.unsqueeze(-2)  # (B, bins, C)
        log_p = torch.log(p_pred + (1.0 - v))
        multinomial_pos = -(yt_e * log_p).sum(dim=-2) / denom  # (B, C)

        core = multinomial_pos + self.total_weight * poisson_term  # (B, C)
        if self.rescale:
            core = core * 2.0 / (1.0 + self.total_weight)
        loss = core.mean()

        if self.celltype_weight != 0:
            loss = loss + self.celltype_weight * self._celltype_term(yt_e, yp_e, v)
        return loss

    def _celltype_term(self, yt_e: torch.Tensor, yp_e: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Cross-cell-type multinomial: per-bin cross-entropy over the cell-type axis.

        Mirrors the position multinomial but normalizes over ``C`` (axis -1) instead
        of positions. Reduced by mean over valid bins and batch. Inputs already carry
        epsilon on valid bins and zeros on padded bins.

        Args:
            yt_e: Masked, epsilon-shifted targets ``(B, bins, C)``.
            yp_e: Masked, epsilon-shifted predictions ``(B, bins, C)``.
            v: Per-bin validity ``(B, bins, 1)``.

        Returns:
            Scalar cell-type cross-entropy.
        """
        s_pred_c = yp_e.sum(dim=-1, keepdim=True)  # (B, bins, 1)
        # Padded bins have s_pred_c == 0; (1 - v) shifts their denominator/log to a
        # finite value while yt_e == 0 keeps their contribution exactly zero.
        q_pred = yp_e / (s_pred_c + (1.0 - v))
        log_q = torch.log(q_pred + (1.0 - v))
        ct_per_bin = -(yt_e * log_q).sum(dim=-1) * v.squeeze(-1)  # (B, bins)
        valid_bins = v.sum()
        return ct_per_bin.sum() / valid_bins.clamp(min=1.0)
