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

import re
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path

import pandas as pd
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
        mask_bool = mask.bool()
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
            mask: Optional ``(B, L, C)`` validity mask.
        """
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
            mask: Optional ``(B, L, C)`` validity mask.
        """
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
        if all_corrs.numel() == 0:
            return torch.tensor(0.0, device=self.device)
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
            mask: Ignored (GAP models have no bin-level padding).
        """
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
            return state if state.numel() > 0 else None
        if len(state) == 0:
            return None
        return torch.cat(state, dim=0)

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` Pearson r per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)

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


class PearsonCorrFlatPerTarget(torchmetrics.Metric):
    """Per-target Pearson r across all (sequence, bin) positions.

    Correlates over the flattened ``(N * L)`` axis for each output track,
    producing one Pearson value per track computed by pooling every valid bin
    across every accumulated sequence.  Matches Fig. 1c of Avsec et al. (2021),
    which reports Pearson r "across all 128-bp binned genomic positions in the
    human test set" for each of 5,313 predicted tracks.

    Distinct from :class:`PearsonCorrPerSequencePerTarget`, which averages
    per-sequence correlations across ``N``.  For multi-bin models the two
    quantities differ substantially.

    Uses running per-target sums in ``float64`` (``sum(x)``, ``sum(x**2)``,
    ``sum(x*y)``, ``count``) so state size is ``O(C)`` — safe for large
    validation sets where storing the full ``(N * L, C)`` tensor is infeasible.
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "corr_flat"
    is_per_target: bool = True

    sum_p: torch.Tensor
    sum_t: torch.Tensor
    sum_pp: torch.Tensor
    sum_tt: torch.Tensor
    sum_pt: torch.Tensor
    count: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        # Scalar defaults; the (C,)-shaped tensors are allocated lazily on the first update.
        for name in ("sum_p", "sum_t", "sum_pp", "sum_tt", "sum_pt", "count"):
            self.add_state(name, default=torch.zeros(1, dtype=torch.float64), dist_reduce_fx="sum")

    def _ensure_shape(self, num_targets: int, device: torch.device) -> None:
        if self.sum_p.shape != (num_targets,):
            for name in ("sum_p", "sum_t", "sum_pp", "sum_tt", "sum_pt", "count"):
                setattr(self, name, torch.zeros(num_targets, dtype=torch.float64, device=device))

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch.

        Args:
            preds: ``(B, L, C)`` predictions.
            target: ``(B, L, C)`` targets.
            mask: Optional ``(B, L, C)`` validity mask.  Invalid positions
                contribute zero to sums and zero to the count.
        """
        num_targets = preds.shape[-1]
        self._ensure_shape(num_targets, preds.device)

        p = preds.reshape(-1, num_targets).to(torch.float64)  # (B*L, C)
        t = target.reshape(-1, num_targets).to(torch.float64)

        if mask is not None:
            m = mask.reshape(-1, num_targets).to(torch.float64)
            p = p * m
            t = t * m
            count_batch = m.sum(dim=0)  # (C,)
        else:
            count_batch = torch.full((num_targets,), float(p.shape[0]), dtype=torch.float64, device=p.device)

        self.sum_p += p.sum(dim=0)
        self.sum_t += t.sum(dim=0)
        self.sum_pp += (p * p).sum(dim=0)
        self.sum_tt += (t * t).sum(dim=0)
        self.sum_pt += (p * t).sum(dim=0)
        self.count += count_batch

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` Pearson r per target across all accumulated positions."""
        # `sum_p` is scalar-shaped only before the first update; using `numel() <= 1`
        # to detect "no updates yet" would also swallow legitimate single-target (C == 1)
        # heads. Check `count` instead so we cover both empty and C == 1 correctly.
        if torch.all(self.count == 0):
            return torch.zeros_like(self.sum_p, dtype=torch.float32)

        n = self.count.clamp(min=1.0)
        mean_p = self.sum_p / n
        mean_t = self.sum_t / n
        var_p = (self.sum_pp / n - mean_p * mean_p).clamp(min=0.0)
        var_t = (self.sum_tt / n - mean_t * mean_t).clamp(min=0.0)
        cov = self.sum_pt / n - mean_p * mean_t

        denom = (var_p * var_t).sqrt()
        corr = torch.where(denom > 1e-8, cov / denom, torch.zeros_like(cov))
        return torch.nan_to_num(corr, nan=0.0).to(torch.float32)  # (C,)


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
            mask: Ignored (GAP models have no bin-level padding).
        """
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
            return state if state.numel() > 0 else None
        if len(state) == 0:
            return None
        return torch.cat(state, dim=0)

    def compute(self) -> torch.Tensor:
        """Return ``(C,)`` CCC per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)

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
            mask: Ignored.
        """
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
            mask: Ignored.
        """
        preds = self._squeeze(preds).float()
        target = self._squeeze(target)
        num_classes = preds.shape[-1]
        if self._inner is None:
            self._build(num_classes, device=preds.device)
        elif num_classes != self._num_classes:
            msg = f"Expected {self._num_classes} classes, got {num_classes}"
            logger.error(msg)
            raise ValueError(msg)

        probs = self._probs(preds)
        labels = self._labels(target)
        self._inner.update(probs, labels)
        self._accumulate_support(labels, num_classes)
        self.total += preds.shape[0]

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
            return torch.tensor(float("nan"), device=self.device)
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


def _resolve_label_table_path(path: str | Path) -> Path:
    """Resolve a label-table path, falling back to the packaged ``regrex.data`` directory.

    Args:
        path: Filesystem path, or a path relative to the ``regrex.data`` package.

    Returns:
        An existing path to the table.

    Raises:
        FileNotFoundError: If neither location exists.
    """
    candidate = Path(path)
    if candidate.exists():
        return candidate

    packaged = Path(str(files("regrex.data"))) / candidate
    if packaged.exists():
        return packaged

    msg = f"Track label table not found at {candidate} or {packaged}"
    logger.error(msg)
    raise FileNotFoundError(msg)


def load_track_label_map(
    paths: str | Path | Sequence[str | Path],
    key_column: str = "identifier",
    label_column: str = "description",
) -> dict[str, str]:
    """Build a track-name to label lookup from one or more delimited metadata tables.

    Track names carried by a dataset are often stable but opaque identifiers (e.g. an
    ENCODE accession) that say nothing about the assay. This reads side-car tables that
    pair each identifier with a richer label, so grouping can key off the label without
    the data-loading path having to change. Lookup is by key, not by row order, so the
    table need not be sorted to match the model's track axis.

    A relative path that does not exist on disk is retried against the installed
    ``regrex.data`` package, so configs can name shipped tables (e.g.
    ``enformer_targets/targets_human.txt``) without depending on the working directory.

    Args:
        paths: One path, or several to merge (e.g. one table per species).
        key_column: Column holding the track name used as the lookup key.
        label_column: Column holding the label to group on.

    Returns:
        Mapping from track name to label.

    Raises:
        FileNotFoundError: If a path resolves to no readable table.
        ValueError: If a table lacks either column, or a key appears twice with
            conflicting labels.
    """
    path_list = [paths] if isinstance(paths, (str, Path)) else list(paths)
    label_map: dict[str, str] = {}

    for path in path_list:
        table_path = _resolve_label_table_path(path)
        table = pd.read_csv(table_path, sep=None, engine="python")
        missing = {key_column, label_column} - set(table.columns)
        if missing:
            msg = f"{table_path} is missing column(s) {sorted(missing)}; found {list(table.columns)}"
            logger.error(msg)
            raise ValueError(msg)

        for key, label in zip(table[key_column].astype(str), table[label_column].astype(str), strict=True):
            previous = label_map.get(key)
            if previous is not None and previous != label:
                msg = f"Conflicting labels for track {key!r}: {previous!r} vs {label!r} (in {table_path})"
                logger.error(msg)
                raise ValueError(msg)
            label_map[key] = label

    logger.info(f"Loaded {len(label_map)} track labels from {len(path_list)} table(s)")
    return label_map


def parse_assay_groups(
    target_names: list[str],
    n_tokens: int = 1,
    group_re: str | None = None,
    name_to_label: Mapping[str, str] | None = None,
) -> dict[str, list[int]]:
    """Group track indices by label extracted from target names.

    When *name_to_label* is given, each track name is first resolved through it, and the
    grouping below is applied to the resulting label instead of the raw name. Names absent
    from the mapping fall back to themselves, so a partial table degrades gracefully rather
    than collapsing unmatched tracks into one bucket.

    Two modes:

    * **Regex** (``group_re`` is given): applies ``re.search(group_re, name)`` to
      each track name and uses the first capture group as the label.  Tracks that
      do not match are placed in ``"Other"``.  Useful when names lack a consistent
      underscore-delimited structure (e.g. plain cell-type labels).
    * **Token** (default): expects names formatted as
      ``{description}__{identifier}``.  The label is formed from the first
      *n_tokens* ``_``-delimited tokens of the description joined with ``_``.

    Example::

        >>> parse_assay_groups(["CHIP_seq_CTCF__ENC001", "DNase_seq__ENC002", "CHIP_seq_H3K4__ENC003"])
        {'CHIP': [0, 2], 'DNase': [1]}
        >>> parse_assay_groups(["CHIP_seq_CTCF__ENC001", "DNase_seq__ENC002"], n_tokens=2)
        {'CHIP_seq': [0], 'DNase_seq': [1]}
        >>> parse_assay_groups(["B_cell", "NK_cell", "B_cell_memory"], group_re="(B_cell|NK_cell)")
        {'B_cell': [0, 2], 'NK_cell': [1]}
        >>> parse_assay_groups(["CD8_T_cell", "B_cell"], group_re="(?P<T_NK>CD8)|(?P<B_cell>B_cell)")
        {'T_NK': [0], 'B_cell': [1]}
        >>> parse_assay_groups(["ENC001", "ENC002"], group_re="^([A-Z]+):",
        ...                    name_to_label={"ENC001": "DNASE:liver", "ENC002": "CAGE:brain"})
        {'DNASE': [0], 'CAGE': [1]}

    Args:
        target_names: Ordered list of track names.
        n_tokens: Number of ``_``-delimited tokens from the description to use as
            the label when *group_re* is not given.
        group_re: Optional regex.  When set, each track name is searched with
            ``re.search``.  If the regex contains named groups
            (``(?P<label>...)``), the matched group name becomes the label;
            otherwise the first capture group's text is used.  Non-matching
            tracks are placed in ``"Other"``.
        name_to_label: Optional lookup resolving each track name to a richer label
            to group on (see :func:`load_track_label_map`).  Unlisted names fall
            back to themselves.

    Returns:
        Mapping from label to sorted list of track indices.
    """
    if name_to_label is not None:
        target_names = [name_to_label.get(name, name) for name in target_names]

    groups: dict[str, list[int]] = {}
    if group_re is not None:
        pattern = re.compile(group_re)
        has_named = bool(pattern.groupindex)
        if not has_named and pattern.groups < 1:
            msg = f"group_re must contain at least one capture group or named group; got {group_re!r}"
            logger.error(msg)
            raise ValueError(msg)
        for i, name in enumerate(target_names):
            m = pattern.search(name)
            if m:
                label = m.lastgroup if has_named else m.group(1)
            else:
                label = "Other"
            groups.setdefault(label, []).append(i)
    else:
        if n_tokens < 1:
            msg = f"n_tokens must be >= 1, got {n_tokens}"
            logger.error(msg)
            raise ValueError(msg)
        for i, name in enumerate(target_names):
            desc = name.split("__")[0] if "__" in name else name
            tokens = desc.split("_")
            label = "_".join(tokens[:n_tokens])
            groups.setdefault(label, []).append(i)
    return groups
