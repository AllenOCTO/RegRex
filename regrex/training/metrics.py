"""
Metrics tracking for training.

Two families of Pearson correlation metrics are provided:

* **Per-sequence, per-target** (``PearsonCorrPerSequencePerTarget``): correlates across the
  bin / sequence dimension (L) for each (sequence, target) pair.  Suitable for multi-bin
  models such as Enformer where the profile *shape* is informative.

* **Across-batch, per-target** (``PearsonCorrAcrossBatchPerTarget``): accumulates scalar
  predictions over the epoch and correlates across sequences for each target.  Suitable for
  GAP / scalar-output models such as DilatedCNN where each sequence produces a single value
  per target.

Use in config
-------------
``train_metrics`` — scalar-returning metrics for trend monitoring during training:

    - ``PearsonCorrPerSequencePerTarget`` (Enformer) — per-target (C,), correlates over L (bins)
    - ``PearsonCorrMeanAcrossBatchPerTarget`` (DilatedCNN) — scalar

``val_metrics`` — full epoch-level metrics:

    - ``MaskedMeanAbsoluteError``
    - ``MaskedMeanSquaredError``
    - ``MaskedCosineSimilarity``
    - ``PearsonCorrPerSequencePerTarget``       (Enformer)
    - ``PearsonCorrAcrossBatchPerTarget``    (DilatedCNN)

All custom metrics share the same ``update(preds, target, mask=None)`` signature
with tensors of shape ``(B, L, C)`` (or ``(B, 1, C)`` for scalar-output models),
making them interchangeable inside a single ``nn.ModuleList``.
"""

import torch
import torchmetrics
from torchmetrics.classification import (
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassRecall,
    MultilabelAUROC,
    MultilabelAveragePrecision,
    MultilabelF1Score,
)

from regrex.training.batch_utils import select_supervised_rows, supervised_rows
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def pearson_correlation_across_batch(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation across sequences (batch dimension) for each target.

    Use this for scalar outputs (L=1) where correlation per-sequence is undefined.
    Computes correlation between predicted and actual values across all sequences
    in the batch for each target separately.

    Args:
        pred: Predictions tensor (B, L, C)
        target: Target tensor (B, L, C)
        mask: Optional mask (B, L, C)

    Returns:
        correlations: (C,) correlation for each target across the batch
    """
    # Flatten batch and length dimensions: (B*L, C)
    pred_flat = pred.reshape(-1, pred.shape[-1])  # (B*L, C)
    target_flat = target.reshape(-1, target.shape[-1])  # (B*L, C)

    if mask is not None:
        mask_flat = mask.reshape(-1, mask.shape[-1]).bool()  # (B*L, C)
    else:
        mask_flat = None

    # Compute correlation for each target across all sequences
    correlations = []
    for c in range(pred_flat.shape[-1]):
        pred_c = pred_flat[:, c]
        target_c = target_flat[:, c]

        if mask_flat is not None:
            mask_c = mask_flat[:, c]
            pred_c = pred_c[mask_c]
            target_c = target_c[mask_c]

        # Need at least 2 sequences for correlation
        if len(pred_c) < 2:
            correlations.append(torch.tensor(0.0, device=pred.device))
            continue

        # Compute Pearson correlation
        pred_mean = pred_c.mean()
        target_mean = target_c.mean()

        pred_centered = pred_c - pred_mean
        target_centered = target_c - target_mean

        covariance = (pred_centered * target_centered).sum()
        pred_std = (pred_centered**2).sum().sqrt()
        target_std = (target_centered**2).sum().sqrt()

        denominator = pred_std * target_std
        if denominator > 1e-8:
            corr = covariance / denominator
        else:
            corr = torch.tensor(0.0, device=pred.device)

        correlations.append(corr)

    correlations_tensor = torch.stack(correlations)
    return torch.nan_to_num(correlations_tensor, nan=0.0)  # (C,)


def pearson_correlation_per_sequence_per_target(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation for each (sequence, target) pair using vectorized operations.

    Use this for multi-bin outputs where you want correlation across bins for each sequence.
    For scalar outputs (L=1), use pearson_correlation_across_batch instead.

    Args:
        pred: Predictions tensor (B, L, C)
        target: Target tensor (B, L, C)
        mask: Optional mask (B, L, C)

    Returns:
        correlations: (B, C) correlation for each (sequence, target) pair
    """
    # Handle masked case
    if mask is not None:
        # Excluded bins may hold NaN or Inf, and NaN * 0 is NaN: neutralise them first.
        mask_bool = mask.bool()
        pred = torch.where(mask_bool, pred, torch.zeros_like(pred))
        target = torch.where(mask_bool, target, torch.zeros_like(target))
        pred_masked = pred * mask
        target_masked = target * mask
        n_valid = mask_bool.sum(dim=1).clamp(min=1)  # (B, C)

        # Compute means
        pred_mean = pred_masked.sum(dim=1) / n_valid  # (B, C)
        target_mean = target_masked.sum(dim=1) / n_valid  # (B, C)

        # Center the data
        pred_centered = (pred - pred_mean.unsqueeze(1)) * mask  # (B, L, C)
        target_centered = (target - target_mean.unsqueeze(1)) * mask  # (B, L, C)

    # Handle unmasked case (faster path)
    else:
        pred_mean = pred.mean(dim=1, keepdim=True)  # (B, 1, C)
        target_mean = target.mean(dim=1, keepdim=True)  # (B, 1, C)

        pred_centered = pred - pred_mean  # (B, L, C)
        target_centered = target - target_mean  # (B, L, C)

    # Compute correlation components
    covariance = (pred_centered * target_centered).sum(dim=1)  # (B, C)
    pred_std = (pred_centered**2).sum(dim=1).sqrt()  # (B, C)
    target_std = (target_centered**2).sum(dim=1).sqrt()  # (B, C)

    # Compute correlation with safe division
    denominator = pred_std * target_std
    correlations = torch.where(denominator > 1e-8, covariance / denominator, torch.zeros_like(covariance))

    # Handle NaN values
    return torch.nan_to_num(correlations, nan=0.0)  # (B, C)


# ---------------------------------------------------------------------------
# TorchMetrics wrappers — all share update(preds, target, mask=None) signature
# with tensors of shape (B, L, C).
# ---------------------------------------------------------------------------


class PearsonCorrMeanPerTarget(torchmetrics.Metric):
    """Fast mean Pearson correlation for training monitoring.

    Computes Pearson r over the bin/sequence dimension (L) for each
    (sequence, target) pair using :func:`pearson_correlation_per_sequence_per_target`,
    then averages over sequences and targets to produce a scalar.

    Suitable for multi-bin models (Enformer) in training steps where a noisy
    trend indicator is sufficient.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "corr"
    is_per_target: bool = False

    corr_sum: torch.Tensor
    count: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("corr_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)`` predictions.
            target: ``(B, L, C)`` targets.
            mask: Optional ``(B, L, C)`` validity mask; rows with no valid bin are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        if preds.shape[0] == 0:
            return
        mask = None if mask is None else mask[supervised_rows(mask)]
        corr = pearson_correlation_per_sequence_per_target(preds, target, mask)  # (B, C)
        self.corr_sum += corr.mean()
        self.count += 1

    def compute(self) -> torch.Tensor:
        """Return scalar mean correlation."""
        return self.corr_sum / self.count.clamp(min=1)


class PearsonCorrPerSequencePerTarget(torchmetrics.Metric):
    """Per-sequence, per-target Pearson correlation accumulated over an epoch.

    Correlates over the bin/sequence dimension (L) for each (sequence, target)
    pair, producing ``(B, C)`` per batch.  Accumulates across batches and
    returns ``(C,)`` mean correlation per target at :meth:`compute` time.

    Use for multi-bin models (Enformer): measures profile shape agreement.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "corr"
    is_per_target: bool = True

    corrs: list[torch.Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.add_state("corrs", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)`` predictions.
            target: ``(B, L, C)`` targets.
            mask: Optional ``(B, L, C)`` validity mask; rows with no valid bin are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        mask = None if mask is None else mask[supervised_rows(mask)]
        # Without a supervised row this is a (0, C) entry computed by the same ops, so it keeps the
        # track axis and the dtype of a populated entry (FP32 under BF16 autocast with FP32
        # targets): DDP concatenates it against other ranks' (B, C) correlations, and compute()
        # still returns (C,).
        corr = pearson_correlation_per_sequence_per_target(preds, target, mask)  # (B, C)
        self.corrs.append(corr)

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` mean Pearson r per target."""
        # After DDP sync dist_reduce_fx="cat" may have already
        # concatenated the list into a single Tensor.
        if isinstance(self.corrs, torch.Tensor):
            all_corrs = self.corrs
        elif len(self.corrs) == 0:
            return torch.tensor(0.0, device=self.device)
        else:
            all_corrs = torch.cat(self.corrs, dim=0)
        if all_corrs.shape[0] == 0:
            # Every row seen was excluded: one zero per target keeps the per-track logging shape.
            return all_corrs.new_zeros(all_corrs.shape[1:])
        return all_corrs.mean(dim=0)  # (C,)


# Backwards-compatible alias: this metric was renamed from
# ``PearsonCorrPerSamplePerTarget`` (#182). Keep the old name importable so
# Lightning checkpoints trained before the rename still load — their saved
# ``hyper_parameters`` reference the old dotted path via Hydra ``_target_``.
PearsonCorrPerSamplePerTarget = PearsonCorrPerSequencePerTarget


class PearsonCorrAcrossBatchPerTarget(torchmetrics.Metric):
    """Pearson correlation across sequences per target, accumulated over an epoch.

    Accumulates scalar predictions and targets across batches, then computes
    Pearson r across the sequence dimension (N) for each target.

    Use for scalar-output models (DilatedCNN with GAP): each sequence produces a
    single value per target and correlation is measured across sequences.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "corr"
    is_per_target: bool = True

    preds_list: list[torch.Tensor]
    targets_list: list[torch.Tensor]

    def __init__(self, log_transform: bool = False, log_multiplier: float = 1000.0) -> None:
        """Initialize the metric.

        Args:
            log_transform: If True, correlate in log space — both inputs are
                ``relu``'d and passed through ``log1p(log_multiplier * x)`` before
                the Pearson computation (matches CREsted's ``PearsonCorrelationLog``).
                Useful when targets span orders of magnitude. Logs under ``corr_log``.
            log_multiplier: Pre-log scaling applied when ``log_transform`` is True.
        """
        super().__init__()
        self.log_transform = log_transform
        self.log_multiplier = log_multiplier
        # Per-instance log_key so the log variant doesn't collide with the raw one.
        self.log_key = "corr_log" if log_transform else "corr"
        self.add_state("preds_list", default=[], dist_reduce_fx="cat")
        self.add_state("targets_list", default=[], dist_reduce_fx="cat")

    def _maybe_log(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``log1p(multiplier * relu(x))`` when log_transform is enabled."""
        if not self.log_transform:
            return x
        return torch.log1p(self.log_multiplier * x.clamp(min=0.0))

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, 1, C)`` or ``(B, C)`` predictions.
            target: ``(B, 1, C)`` or ``(B, C)`` targets.
            mask: Optional ``(B, 1, C)`` validity mask; rows with no supervised value are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # (B, C)
        if target.dim() == 3:
            target = target.squeeze(1)  # (B, C)
        self.preds_list.append(preds)
        self.targets_list.append(target)

    @staticmethod
    def _cat_state(state: list[torch.Tensor] | torch.Tensor) -> torch.Tensor | None:
        """Safely concatenate a list-or-Tensor state.

        After DDP sync with ``dist_reduce_fx="cat"`` TorchMetrics may
        reduce the list into a single Tensor.  This helper handles both
        representations and returns ``None`` when the state is empty.
        """
        if isinstance(state, torch.Tensor):
            return state
        if len(state) == 0:
            return None
        return torch.cat(state, dim=0)

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` Pearson r per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)
        if all_preds.shape[0] == 0:
            return all_preds.new_zeros(all_preds.shape[1:])  # every row excluded: (C,) zeros

        all_preds = self._maybe_log(all_preds)
        all_targets = self._maybe_log(all_targets)

        pred_mean = all_preds.mean(dim=0, keepdim=True)  # (1, C)
        target_mean = all_targets.mean(dim=0, keepdim=True)  # (1, C)

        pred_c = all_preds - pred_mean  # (N, C)
        target_c = all_targets - target_mean  # (N, C)

        cov = (pred_c * target_c).sum(dim=0)  # (C,)
        pred_std = (pred_c**2).sum(dim=0).sqrt()  # (C,)
        target_std = (target_c**2).sum(dim=0).sqrt()  # (C,)

        denom = pred_std * target_std
        corr = torch.where(denom > 1e-8, cov / denom, torch.zeros_like(cov))
        return torch.nan_to_num(corr, nan=0.0)  # (C,)


class PearsonCorrMeanAcrossBatchPerTarget(PearsonCorrAcrossBatchPerTarget):
    """Scalar mean of :class:`PearsonCorrAcrossBatchPerTarget`.

    Identical to :class:`PearsonCorrAcrossBatchPerTarget` but returns the mean
    across targets as a scalar, making it suitable for :meth:`training_step`
    logging (``self.log`` requires scalars for ``on_step=True``).

    Use for scalar-output models (DilatedCNN) in training steps.
    """

    is_per_target: bool = False

    def compute(self) -> torch.Tensor:
        """Return scalar mean Pearson r across all targets."""
        return super().compute().mean()  # scalar


# Rows of PooledTrackPearsonR2's moment state, one column per track.
_COUNT, _MEAN_P, _MEAN_Y, _S_PP, _S_YY, _S_PY, _SSE = range(7)


def merge_track_moments(moments: torch.Tensor) -> torch.Tensor:
    """Merge stacked ``(K, 7, C)`` per-track moments into one ``(7, C)`` state (Chan et al.).

    Each slice holds a count, the two means, the centred sums of squares and cross-products
    and the squared error of disjoint data; this is :class:`PooledTrackPearsonR2`'s rank
    reduction and batch accumulation. Centred sums never subtract two large raw moments, so a
    small positive variance survives, and data with equal means keep exactly-zero spreads.
    """
    merged = moments[0].clone()
    for other in moments[1:]:
        merged = _merge_pair(merged, other)
    return merged


def _merge_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n_a, n_b = a[_COUNT], b[_COUNT]
    n = n_a + n_b
    weight_b = n_b / n.clamp(min=1)
    delta_p = b[_MEAN_P] - a[_MEAN_P]
    delta_y = b[_MEAN_Y] - a[_MEAN_Y]
    between = n_a * weight_b  # n_a * n_b / n
    merged = torch.empty_like(a)
    merged[_COUNT] = n
    merged[_MEAN_P] = a[_MEAN_P] + delta_p * weight_b
    merged[_MEAN_Y] = a[_MEAN_Y] + delta_y * weight_b
    merged[_S_PP] = a[_S_PP] + b[_S_PP] + delta_p * delta_p * between
    merged[_S_YY] = a[_S_YY] + b[_S_YY] + delta_y * delta_y * between
    merged[_S_PY] = a[_S_PY] + b[_S_PY] + delta_p * delta_y * between
    merged[_SSE] = a[_SSE] + b[_SSE]
    return merged


def _masked_mean(x: torch.Tensor, valid: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Per-column mean of the valid rows, centred on the first valid value.

    Centring keeps a constant column's mean exactly equal to that constant (baskerville does the
    same), so its spread below is exactly zero.
    """
    origin = x.gather(0, valid.int().argmax(dim=0, keepdim=True))
    offset = torch.where(valid, x - origin, 0.0).sum(dim=0) / count.clamp(min=1)
    return torch.where(count > 0, origin[0] + offset, 0.0)


def _track_moments(p: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``(7, C)`` moments of ``(rows, C)`` float64 predictions and targets over their valid rows."""
    count = valid.sum(dim=0).double()
    mean_p, mean_y = _masked_mean(p, valid, count), _masked_mean(y, valid, count)
    dp = torch.where(valid, p - mean_p, 0.0)
    dy = torch.where(valid, y - mean_y, 0.0)
    sse = torch.where(valid, (y - p).square(), 0.0)
    return torch.stack([count, mean_p, mean_y, dp.square().sum(0), dy.square().sum(0), (dp * dy).sum(0), sse.sum(0)])


class PooledTrackPearsonR2(torchmetrics.Metric):
    """Per-track Pearson r and R² pooled over every valid position, as in Borzoi training.

    Each track pools all of its valid ``(sequence, bin)`` pairs across the epoch, following
    baskerville's ``TrackMetrics``: ``r`` is the Pearson correlation of the pooled pairs and
    ``R² = 1 - SSE / Syy`` is the coefficient of determination (not ``r`` squared). A track
    with fewer than two valid pairs scores NaN; ``r`` is NaN without variance in either
    input; a constant target scores ``R² = 1`` for an exact fit and ``0`` otherwise; a
    nonfinite squared error scores NaN. Values are computed in the space the targets are
    stored in; no transform is applied.

    The state is one float64 ``(7, C)`` tensor of per-track sufficient statistics: count,
    means, centred sums of squares and cross-products, and squared error. Each batch is
    centred on its first valid value per track, as baskerville does, so a constant track has
    exactly zero spread; batches and ranks merge with Chan's formula
    (:func:`merge_track_moments`). No per-position values are stored, so memory is ``O(C)``.

    :meth:`compute` returns the track means (``nanmean`` over tracks) logged as
    ``track_r`` and ``track_r2``, and the selection score
    ``weighted_r_r2 = r_weight * track_r + r2_weight * track_r2``. The Lightning module sums
    the selection score over species into ``val__weighted_r_r2`` (see ``selection_key``).
    """

    higher_is_better: bool = True
    full_state_update: bool = False
    log_key: str = "track_r_r2"
    is_per_target: bool = False
    selection_key: str = "weighted_r_r2"

    # Bounds each float64 temporary at 32 MiB (or one track if a track is larger).
    _chunk_elements: int = 1 << 22

    moments: torch.Tensor

    def __init__(self, r_weight: float = 1.0, r2_weight: float = 0.25) -> None:
        """Initialize the metric.

        Args:
            r_weight: Weight of the track-mean Pearson r in the selection score.
            r2_weight: Weight of the track-mean R² in the selection score. The defaults are
                baskerville's ``stop_stat: {"weighted_r_r2": {"r": 1, "r2": 0.25}}``.
        """
        super().__init__()
        self.r_weight = float(r_weight)
        self.r2_weight = float(r2_weight)
        # The track count is only known at the first update, so the state starts empty.
        self.add_state("moments", default=torch.zeros(7, 0, dtype=torch.float64), dist_reduce_fx=merge_track_moments)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)`` predictions.
            target: ``(B, L, C)`` targets.
            mask: Optional ``(B, L, C)`` validity mask; only positions with ``mask == 1`` count.
        """
        if preds.dim() != 3 or preds.shape != target.shape or (mask is not None and mask.shape != preds.shape):
            message = (
                "PooledTrackPearsonR2 expects (B, L, C) preds, target and mask of one shape; got "
                f"{tuple(preds.shape)}, {tuple(target.shape)}, {None if mask is None else tuple(mask.shape)}."
            )
            logger.error(message)
            raise ValueError(message)
        rows, num_tracks = preds.shape[0] * preds.shape[1], preds.shape[2]
        if self.moments.shape[1] == 0:
            self.moments = torch.zeros(7, num_tracks, dtype=torch.float64, device=preds.device)
        elif self.moments.shape[1] != num_tracks:
            message = f"PooledTrackPearsonR2 accumulated {self.moments.shape[1]} tracks; got a batch with {num_tracks}."
            logger.error(message)
            raise ValueError(message)
        if rows == 0:
            return
        batch = torch.zeros_like(self.moments)
        chunk = max(1, self._chunk_elements // rows)
        for start in range(0, num_tracks, chunk):
            tracks = slice(start, start + chunk)
            p = preds[..., tracks].reshape(rows, -1).double()
            y = target[..., tracks].reshape(rows, -1).double()
            valid = torch.ones_like(p, dtype=torch.bool) if mask is None else mask[..., tracks].reshape(rows, -1).bool()
            batch[:, tracks] = _track_moments(p, y, valid)
        self.moments = _merge_pair(self.moments, batch)

    def compute_per_track(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float64 per-track ``(r, r2)``, each ``(C,)``; empty before any update."""
        n, spp, syy, spy, sse = (self.moments[i] for i in (_COUNT, _S_PP, _S_YY, _S_PY, _SSE))
        paired = n >= 2
        nan = torch.full_like(n, torch.nan)
        r = torch.where(paired & (spp > 0) & (syy > 0), spy / (spp * syy).sqrt(), nan)
        r2 = torch.where(syy == 0, (sse == 0).double(), 1 - sse / syy)
        r2 = torch.where(paired & sse.isfinite(), r2, nan)
        return r, r2

    def compute(self) -> dict[str, torch.Tensor]:
        """Return float32 scalars ``track_r``, ``track_r2`` and ``weighted_r_r2``."""
        r, r2 = self.compute_per_track()
        track_r, track_r2 = r.nanmean(), r2.nanmean()
        return {
            "track_r": track_r.float(),
            "track_r2": track_r2.float(),
            self.selection_key: (self.r_weight * track_r + self.r2_weight * track_r2).float(),
        }


class MaskedMeanAbsoluteError(torchmetrics.Metric):
    """Mean absolute error on masked, flattened predictions.

    Accepts ``(B, L, C)`` tensors with an optional ``(B, L, C)`` mask.
    Valid elements (mask == 1) are flattened before computing MAE.
    """

    higher_is_better: bool = False
    full_state_update: bool = True
    log_key: str = "mae"
    is_per_target: bool = False

    sum_abs_error: torch.Tensor
    count: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("sum_abs_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)``.
            target: ``(B, L, C)``.
            mask: Optional ``(B, L, C)``.
        """
        if mask is not None:
            m = mask.bool()
            preds = preds[m]
            target = target[m]
        else:
            preds = preds.reshape(-1)
            target = target.reshape(-1)
        self.sum_abs_error += (preds - target).abs().sum()
        self.count += preds.numel()

    def compute(self) -> torch.Tensor:
        """Return scalar MAE."""
        return self.sum_abs_error / self.count.clamp(min=1)


class MaskedMeanSquaredError(torchmetrics.Metric):
    """Mean squared error on masked, flattened predictions.

    Accepts ``(B, L, C)`` tensors with an optional ``(B, L, C)`` mask.
    Valid elements (mask == 1) are flattened before computing MSE.
    """

    higher_is_better: bool = False
    full_state_update: bool = True
    log_key: str = "mse"
    is_per_target: bool = False

    sum_sq_error: torch.Tensor
    count: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("sum_sq_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)``.
            target: ``(B, L, C)``.
            mask: Optional ``(B, L, C)``.
        """
        if mask is not None:
            m = mask.bool()
            preds = preds[m]
            target = target[m]
        else:
            preds = preds.reshape(-1)
            target = target.reshape(-1)
        self.sum_sq_error += ((preds - target) ** 2).sum()
        self.count += preds.numel()

    def compute(self) -> torch.Tensor:
        """Return scalar MSE."""
        return self.sum_sq_error / self.count.clamp(min=1)


class MaskedCosineSimilarity(torchmetrics.Metric):
    """Mean cosine similarity between predicted and target profiles.

    Valid bins (any channel unmasked) are selected from ``(B, L, C)``,
    giving shape ``(N_bins, C)``.  Cosine similarity is computed between
    each predicted and target bin vector across the C-dimensional track space.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "cosine"
    is_per_target: bool = False

    sum_cosine: torch.Tensor
    count: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("sum_cosine", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)``.
            target: ``(B, L, C)``.
            mask: Optional ``(B, L, C)``.
        """
        if mask is not None:
            # Select bins where at least one channel is valid
            valid = mask.any(dim=-1)  # (B, L)
            preds = preds[valid]  # (N_bins, C)
            target = target[valid]  # (N_bins, C)
        else:
            B, L, C = preds.shape
            preds = preds.reshape(B * L, C)
            target = target.reshape(B * L, C)

        dot = (preds * target).sum(dim=-1)  # (N_bins,)
        pred_norm = preds.norm(dim=-1).clamp(min=1e-8)
        target_norm = target.norm(dim=-1).clamp(min=1e-8)
        cos = dot / (pred_norm * target_norm)

        self.sum_cosine += cos.sum()
        self.count += cos.numel()

    def compute(self) -> torch.Tensor:
        """Return scalar mean cosine similarity."""
        return self.sum_cosine / self.count.clamp(min=1)


class ConcordanceCorrelationCoefficient(torchmetrics.Metric):
    """Concordance correlation coefficient (CCC) per target, accumulated over an epoch.

    Accumulates scalar predictions and targets across batches and computes CCC
    across the sequence dimension for each target:

    .. math::
        \\text{CCC}_c = \\frac{2 \\cdot \\text{cov}(\\hat{y}_c, y_c)}
                             {\\sigma^2_{\\hat{y}_c} + \\sigma^2_{y_c} + (\\mu_{\\hat{y}_c} - \\mu_{y_c})^2}

    CCC = 1 means perfect agreement, 0 means no agreement, -1 means perfect disagreement.

    Use for scalar-output models (DilatedCNN) in validation.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "ccc"
    is_per_target: bool = True

    preds_list: list[torch.Tensor]
    targets_list: list[torch.Tensor]

    def __init__(self) -> None:
        super().__init__()
        self.add_state("preds_list", default=[], dist_reduce_fx="cat")
        self.add_state("targets_list", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, 1, C)`` or ``(B, C)`` predictions.
            target: ``(B, 1, C)`` or ``(B, C)`` targets.
            mask: Optional ``(B, 1, C)`` validity mask; rows with no supervised value are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # (B, C)
        if target.dim() == 3:
            target = target.squeeze(1)  # (B, C)
        self.preds_list.append(preds)
        self.targets_list.append(target)

    @staticmethod
    def _cat_state(state: list[torch.Tensor] | torch.Tensor) -> torch.Tensor | None:
        """Safely concatenate a list-or-Tensor state (DDP-safe)."""
        if isinstance(state, torch.Tensor):
            return state
        if len(state) == 0:
            return None
        return torch.cat(state, dim=0)

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` CCC per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)
        if all_preds.shape[0] == 0:
            return all_preds.new_zeros(all_preds.shape[1:])  # every row excluded: (C,) zeros

        pred_mean = all_preds.mean(dim=0)  # (C,)
        target_mean = all_targets.mean(dim=0)  # (C,)

        pred_c = all_preds - pred_mean  # (N, C)
        target_c = all_targets - target_mean  # (N, C)

        cov = (pred_c * target_c).mean(dim=0)  # (C,)
        pred_var = (pred_c**2).mean(dim=0)  # (C,)
        target_var = (target_c**2).mean(dim=0)  # (C,)
        mean_diff_sq = (pred_mean - target_mean) ** 2  # (C,)

        denom = pred_var + target_var + mean_diff_sq
        ccc = torch.where(denom > 1e-8, 2 * cov / denom, torch.zeros_like(cov))
        return torch.nan_to_num(ccc, nan=0.0)  # (C,)


class ZeroPenaltyMetric(torchmetrics.Metric):
    """Measures mean prediction value for near-zero targets (lower is better).

    For each sequence-target pair where ``target < zero_threshold``, accumulates
    the corresponding prediction value.  The mean at epoch end measures how
    much spurious activity the model predicts for "silent" regions.  A
    well-behaved model should have a low score here.

    This mirrors the ``ZeroPenaltyMetric`` in CREsted.

    Args:
        zero_threshold:
            Targets below this value are considered "silent".
            Default ``0.5`` (suitable for Softplus-activated outputs).
    """

    higher_is_better: bool = False
    full_state_update: bool = True
    log_key: str = "zero_penalty"
    is_per_target: bool = False

    sum_pred: torch.Tensor
    count: torch.Tensor

    def __init__(self, zero_threshold: float = 0.5) -> None:
        super().__init__()
        self.zero_threshold = zero_threshold
        self.add_state("sum_pred", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, 1, C)`` or ``(B, C)`` predictions.
            target: ``(B, 1, C)`` or ``(B, C)`` targets.
            mask: Optional ``(B, 1, C)`` validity mask; rows with no supervised value are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # (B, C)
        if target.dim() == 3:
            target = target.squeeze(1)  # (B, C)
        silent = target < self.zero_threshold  # (B, C) bool
        self.sum_pred += preds[silent].sum()
        self.count += silent.sum()

    def compute(self) -> torch.Tensor:
        """Return scalar mean prediction for silent target positions."""
        return self.sum_pred / self.count.clamp(min=1)


# ---------------------------------------------------------------------------
# Classification metrics — thin wrappers over torchmetrics.classification that
# fit the update(preds, target, mask=None) contract used by the regression
# metrics above, so both families are interchangeable inside a single
# nn.ModuleList and reusable via the evaluation metrics registry.
# ---------------------------------------------------------------------------


class _ClassificationMetric(torchmetrics.Metric):
    """Base for torchmetrics.classification wrappers under the project metric contract.

    Shapes (C = number of classes/labels):
        preds: logits ``(B, 1, C)`` or ``(B, C)`` (the leading bin dim is squeezed).
        target: one-hot (multiclass) / multi-hot (multilabel) ``(B, 1, C)`` or ``(B, C)``.
        mask: ignored — classification models are scalar/GAP with no bin-level padding.

    Activation (softmax/sigmoid) and one-hot to index conversion happen here so subclasses
    only pick the backing torchmetrics class. The inner metric is always built with
    ``average=None`` so this wrapper can decide per-class validity itself:

    A class is *valid* iff it has both positives and negatives in the accumulated targets
    (``0 < support < total``); AUROC / average-precision are undefined otherwise. Invalid
    classes are set to NaN and macro reduction is ``nanmean`` over the valid classes only,
    mirroring ``_safe_auroc`` in ``validated_enhancers``. torchmetrics' own
    ``average="macro"`` is deliberately not used: it scores an absent class 0 and drags the
    mean down (and is inconsistent across metrics — AUROC returns 0, average-precision NaN).

    Pass ``num_classes`` for DDP training (states are allocated eagerly). Omit it for
    single-process evaluation, where C is inferred from the first batch.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    task: str  # "multiclass" | "multilabel"; set by subclass
    log_key: str  # set by subclass

    support: torch.Tensor
    total: torch.Tensor

    def __init__(self, num_classes: int | None = None, average: str | None = "macro") -> None:
        """Initialize the metric.

        Args:
            num_classes: Number of classes/labels. If given, states are allocated now
                (required for DDP). If ``None``, inferred from ``C`` on first ``update``.
            average: ``"macro"`` (scalar nanmean over valid classes) or ``None`` (per-class
                ``(C,)`` vector). ``None`` sets ``is_per_target=True``.
        """
        super().__init__()
        if average not in ("macro", None):
            msg = f"average must be 'macro' or None, got {average!r}"
            logger.error(msg)
            raise ValueError(msg)
        self.average = average
        self.is_per_target = average is None
        self._num_classes: int | None = None
        self._inner: torchmetrics.Metric | None = None
        if num_classes is not None:
            self._build(int(num_classes))

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        """Build the backing torchmetrics metric with ``average=None`` (subclass hook)."""
        raise NotImplementedError

    def _build(self, num_classes: int, device: torch.device | None = None) -> None:
        # When built lazily inside update() (num_classes inferred), Lightning has
        # already moved the metric to its device, so add_state defaults created on
        # CPU would mismatch. Allocate them on the batch device to stay consistent.
        self._num_classes = num_classes
        self._inner = self._make_inner(num_classes)
        if device is not None:
            self._inner = self._inner.to(device)
        # Integer counters: exact over long runs (float32 loses precision past ~1.6e7).
        self.add_state(
            "support", default=torch.zeros(num_classes, dtype=torch.long, device=device), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0, dtype=torch.long, device=device), dist_reduce_fx="sum")

    @staticmethod
    def _squeeze(x: torch.Tensor) -> torch.Tensor:
        """Squeeze the singleton bin dim: ``(B, 1, C)`` to ``(B, C)``.

        Classification wrappers operate on scalar / bin-collapsed outputs (``L == 1``);
        an unexpected rank or ``L != 1`` is a hard error, not a silent passthrough that
        would surface later as an obscure torchmetrics shape error.
        """
        if x.dim() == 2:
            return x
        if x.dim() == 3:
            if x.shape[1] != 1:
                msg = f"Classification metrics expect a single bin (L=1); got L={x.shape[1]} in shape {tuple(x.shape)}"
                logger.error(msg)
                raise ValueError(msg)
            return x.squeeze(1)
        msg = f"Expected preds/target of rank 2 (B, C) or 3 (B, 1, C); got shape {tuple(x.shape)}"
        logger.error(msg)
        raise ValueError(msg)

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits to probabilities (softmax for multiclass, sigmoid for multilabel)."""
        return torch.softmax(logits, dim=-1) if self.task == "multiclass" else torch.sigmoid(logits)

    def _labels(self, target: torch.Tensor) -> torch.Tensor:
        """Convert one-hot/multi-hot ``(B, C)`` targets to torchmetrics' expected label form."""
        return target.argmax(dim=-1) if self.task == "multiclass" else (target > 0.5).long()

    def _accumulate_support(self, labels: torch.Tensor, num_classes: int) -> None:
        if self.task == "multiclass":
            self.support += torch.bincount(labels, minlength=num_classes).to(self.support)
        else:
            self.support += (labels > 0).sum(dim=0).to(self.support)

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, 1, C)`` or ``(B, C)`` logits.
            target: ``(B, 1, C)`` or ``(B, C)`` one-hot / multi-hot targets.
            mask: Optional ``(B, 1, C)`` validity mask; rows with no supervised value are dropped.
        """
        preds, target = select_supervised_rows(preds, target, mask)
        preds = self._squeeze(preds).float()
        target = self._squeeze(target)
        num_classes = preds.shape[-1]
        if self._inner is None:
            self._build(num_classes, device=preds.device)
        elif num_classes != self._num_classes:
            msg = f"Expected {self._num_classes} classes, got {num_classes}"
            logger.error(msg)
            raise ValueError(msg)
        if preds.shape[0] == 0 and not self._inner_keeps_lists():
            # Nothing supervised. Counter-style backing metrics (stat scores, confusion
            # matrix) already hold DDP-shaped zeros and reject empty input, so stop here.
            # List-style ones (AUROC, average precision) fall through: their (0, C) entry
            # keeps a rank that saw only excluded rows in step with the other ranks' cat.
            return

        probs = self._probs(preds)
        labels = self._labels(target)
        self._inner.update(probs, labels)
        self._accumulate_support(labels, num_classes)
        self.total += preds.shape[0]

    def _inner_keeps_lists(self) -> bool:
        """Whether the backing metric accumulates list state (``dist_reduce_fx="cat"``)."""
        inner = self._inner
        assert inner is not None  # built before this is consulted
        return any(isinstance(getattr(inner, name), list) for name in inner._defaults)

    def _valid_mask(self) -> torch.Tensor:
        """Per-class validity: has both positives and negatives in the accumulated targets."""
        return (self.support > 0) & (self.support < self.total)

    def _reduce(self, per_class: torch.Tensor) -> torch.Tensor:
        """Mask invalid classes to NaN, then return the per-class vector or macro nanmean."""
        nan = torch.tensor(float("nan"), device=per_class.device)
        per_class = torch.where(self._valid_mask(), per_class.to(torch.float32), nan)
        if self.average is None:
            return per_class
        valid = per_class[~torch.isnan(per_class)]
        return valid.mean() if valid.numel() > 0 else nan

    def compute(self) -> torch.Tensor:
        """Return the macro scalar (or ``(C,)`` per-class) metric, NaN where undefined."""
        if self._inner is None or float(self.total) == 0:
            nan = torch.tensor(float("nan"), device=self.device)
            if self.average is None and self._num_classes is not None:
                return nan.repeat(self._num_classes)  # (C,): per-class callers index every class
            return nan
        return self._reduce(self._inner.compute())

    def reset(self) -> None:
        """Reset wrapper state and the nested torchmetrics metric."""
        super().reset()
        if self._inner is not None:
            self._inner.reset()


class MulticlassAUROCMetric(_ClassificationMetric):
    """Macro AUROC for softmax multiclass heads (NaN over classes lacking both signs)."""

    task = "multiclass"
    log_key = "auroc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MulticlassAUROC(num_classes=num_classes, average=None)


class MulticlassAveragePrecisionMetric(_ClassificationMetric):
    """Macro average precision (AUPRC) for softmax multiclass heads."""

    task = "multiclass"
    log_key = "auprc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MulticlassAveragePrecision(num_classes=num_classes, average=None)


class MulticlassF1Metric(_ClassificationMetric):
    """Macro F1 for softmax multiclass heads."""

    task = "multiclass"
    log_key = "f1"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MulticlassF1Score(num_classes=num_classes, average=None)


class MulticlassBalancedAccuracyMetric(_ClassificationMetric):
    """Balanced accuracy (macro recall over present classes) for multiclass heads."""

    task = "multiclass"
    log_key = "balanced_acc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MulticlassRecall(num_classes=num_classes, average=None)


class MulticlassMCCMetric(_ClassificationMetric):
    """Matthews correlation coefficient for multiclass heads (single scalar).

    MCC is not a per-class average, so it bypasses the base per-class reduction and
    returns the backing scalar directly — NaN when fewer than two classes are present.
    """

    task = "multiclass"
    log_key = "mcc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MulticlassMatthewsCorrCoef(num_classes=num_classes)

    def compute(self) -> torch.Tensor:
        """Return scalar MCC, NaN when fewer than two classes are present."""
        if self._inner is None or float(self.total) == 0 or int((self.support > 0).sum()) < 2:
            return torch.tensor(float("nan"), device=self.device)
        return self._inner.compute().to(torch.float32)


class MultilabelAUROCMetric(_ClassificationMetric):
    """Macro AUROC for sigmoid multilabel heads (multi-hot targets)."""

    task = "multilabel"
    log_key = "auroc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MultilabelAUROC(num_labels=num_classes, average=None)


class MultilabelAveragePrecisionMetric(_ClassificationMetric):
    """Macro average precision (AUPRC) for sigmoid multilabel heads."""

    task = "multilabel"
    log_key = "auprc"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MultilabelAveragePrecision(num_labels=num_classes, average=None)


class MultilabelF1Metric(_ClassificationMetric):
    """Macro F1 for sigmoid multilabel heads."""

    task = "multilabel"
    log_key = "f1"

    def _make_inner(self, num_classes: int) -> torchmetrics.Metric:
        return MultilabelF1Score(num_labels=num_classes, average=None)
