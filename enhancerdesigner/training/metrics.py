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

    - ``PearsonCorrPerSequencePerTarget`` (Enformer) — per-target [C], correlates over L (bins)
    - ``PearsonCorrMeanAcrossBatchPerTarget`` (DilatedCNN) — scalar

``val_metrics`` — full epoch-level metrics:

    - ``MaskedMeanAbsoluteError``
    - ``MaskedMeanSquaredError``
    - ``MaskedCosineSimilarity``
    - ``PearsonCorrPerSequencePerTarget``       (Enformer)
    - ``PearsonCorrAcrossBatchPerTarget``    (DilatedCNN)

All custom metrics share the same ``update(preds, target, mask=None)`` signature
with tensors of shape ``[B, L, C]`` (or ``[B, 1, C]`` for scalar-output models),
making them interchangeable inside a single ``nn.ModuleList``.
"""

import torch
import torchmetrics


def pearson_correlation_across_batch(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation across sequences (batch dimension) for each target.

    Use this for scalar outputs (L=1) where correlation per-sequence is undefined.
    Computes correlation between predicted and actual values across all sequences
    in the batch for each target separately.

    Args:
        pred: Predictions tensor [B, L, C]
        target: Target tensor [B, L, C]
        mask: Optional mask [B, L, C]

    Returns:
        correlations: [C] correlation for each target across the batch
    """
    # Flatten batch and length dimensions: [B*L, C]
    pred_flat = pred.reshape(-1, pred.shape[-1])  # [B*L, C]
    target_flat = target.reshape(-1, target.shape[-1])  # [B*L, C]

    if mask is not None:
        mask_flat = mask.reshape(-1, mask.shape[-1]).bool()  # [B*L, C]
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
    return torch.nan_to_num(correlations_tensor, nan=0.0)  # [C]


def pearson_correlation_per_sequence_per_target(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute Pearson correlation for each (sequence, target) pair using vectorized operations.

    Use this for multi-bin outputs where you want correlation across bins for each sequence.
    For scalar outputs (L=1), use pearson_correlation_across_batch instead.

    Args:
        pred: Predictions tensor [B, L, C]
        target: Target tensor [B, L, C]
        mask: Optional mask [B, L, C]

    Returns:
        correlations: [B, C] correlation for each (sequence, target) pair
    """
    # Handle masked case
    if mask is not None:
        mask_bool = mask.bool()
        pred_masked = pred * mask
        target_masked = target * mask
        n_valid = mask_bool.sum(dim=1).clamp(min=1)  # [B, C]

        # Compute means
        pred_mean = pred_masked.sum(dim=1) / n_valid  # [B, C]
        target_mean = target_masked.sum(dim=1) / n_valid  # [B, C]

        # Center the data
        pred_centered = (pred - pred_mean.unsqueeze(1)) * mask  # [B, L, C]
        target_centered = (target - target_mean.unsqueeze(1)) * mask  # [B, L, C]

    # Handle unmasked case (faster path)
    else:
        pred_mean = pred.mean(dim=1, keepdim=True)  # [B, 1, C]
        target_mean = target.mean(dim=1, keepdim=True)  # [B, 1, C]

        pred_centered = pred - pred_mean  # [B, L, C]
        target_centered = target - target_mean  # [B, L, C]

    # Compute correlation components
    covariance = (pred_centered * target_centered).sum(dim=1)  # [B, C]
    pred_std = (pred_centered**2).sum(dim=1).sqrt()  # [B, C]
    target_std = (target_centered**2).sum(dim=1).sqrt()  # [B, C]

    # Compute correlation with safe division
    denominator = pred_std * target_std
    correlations = torch.where(denominator > 1e-8, covariance / denominator, torch.zeros_like(covariance))

    # Handle NaN values
    return torch.nan_to_num(correlations, nan=0.0)  # [B, C]


# ---------------------------------------------------------------------------
# TorchMetrics wrappers — all share update(preds, target, mask=None) signature
# with tensors of shape [B, L, C].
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
            preds: ``[B, L, C]`` predictions.
            target: ``[B, L, C]`` targets.
            mask: Optional ``[B, L, C]`` validity mask.
        """
        corr = pearson_correlation_per_sequence_per_target(preds, target, mask)  # [B, C]
        self.corr_sum += corr.mean()
        self.count += 1

    def compute(self) -> torch.Tensor:
        """Return scalar mean correlation."""
        return self.corr_sum / self.count.clamp(min=1)


class PearsonCorrPerSequencePerTarget(torchmetrics.Metric):
    """Per-sequence, per-target Pearson correlation accumulated over an epoch.

    Correlates over the bin/sequence dimension (L) for each (sequence, target)
    pair, producing ``[B, C]`` per batch.  Accumulates across batches and
    returns ``[C]`` mean correlation per target at :meth:`compute` time.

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
            preds: ``[B, L, C]`` predictions.
            target: ``[B, L, C]`` targets.
            mask: Optional ``[B, L, C]`` validity mask.
        """
        corr = pearson_correlation_per_sequence_per_target(preds, target, mask)  # [B, C]
        self.corrs.append(corr)

    def compute(self) -> torch.Tensor:
        """Return ``[C]`` mean Pearson r per target."""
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
        return all_corrs.mean(dim=0)  # [C]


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
        """Args:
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
            preds: ``[B, 1, C]`` or ``[B, C]`` predictions.
            target: ``[B, 1, C]`` or ``[B, C]`` targets.
            mask: Ignored (GAP models have no bin-level padding).
        """
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # [B, C]
        if target.dim() == 3:
            target = target.squeeze(1)  # [B, C]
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
        """Return ``[C]`` Pearson r per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)

        all_preds = self._maybe_log(all_preds)
        all_targets = self._maybe_log(all_targets)

        pred_mean = all_preds.mean(dim=0, keepdim=True)  # [1, C]
        target_mean = all_targets.mean(dim=0, keepdim=True)  # [1, C]

        pred_c = all_preds - pred_mean  # [N, C]
        target_c = all_targets - target_mean  # [N, C]

        cov = (pred_c * target_c).sum(dim=0)  # [C]
        pred_std = (pred_c**2).sum(dim=0).sqrt()  # [C]
        target_std = (target_c**2).sum(dim=0).sqrt()  # [C]

        denom = pred_std * target_std
        corr = torch.where(denom > 1e-8, cov / denom, torch.zeros_like(cov))
        return torch.nan_to_num(corr, nan=0.0)  # [C]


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


class MaskedMeanAbsoluteError(torchmetrics.Metric):
    """Mean absolute error on masked, flattened predictions.

    Accepts ``[B, L, C]`` tensors with an optional ``[B, L, C]`` mask.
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
            preds: ``[B, L, C]``.
            target: ``[B, L, C]``.
            mask: Optional ``[B, L, C]``.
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

    Accepts ``[B, L, C]`` tensors with an optional ``[B, L, C]`` mask.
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
            preds: ``[B, L, C]``.
            target: ``[B, L, C]``.
            mask: Optional ``[B, L, C]``.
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

    Valid bins (any channel unmasked) are selected from ``[B, L, C]``,
    giving shape ``[N_bins, C]``.  Cosine similarity is computed between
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
            preds: ``[B, L, C]``.
            target: ``[B, L, C]``.
            mask: Optional ``[B, L, C]``.
        """
        if mask is not None:
            # Select bins where at least one channel is valid
            valid = mask.any(dim=-1)  # [B, L]
            preds = preds[valid]  # [N_bins, C]
            target = target[valid]  # [N_bins, C]
        else:
            B, L, C = preds.shape
            preds = preds.reshape(B * L, C)
            target = target.reshape(B * L, C)

        dot = (preds * target).sum(dim=-1)  # [N_bins]
        pred_norm = preds.norm(dim=-1).clamp(min=1e-8)
        target_norm = target.norm(dim=-1).clamp(min=1e-8)
        cos = dot / (pred_norm * target_norm)

        self.sum_cosine += cos.sum()
        self.count += cos.numel()

    def compute(self) -> torch.Tensor:
        """Return scalar mean cosine similarity."""
        return self.sum_cosine / self.count.clamp(min=1)


def spearman_across_targets(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-region Spearman correlation across the target (cell-type) axis.

    For each region (row), ranks predictions and targets across the ``C``
    tracks (via :func:`scipy.stats.rankdata`, average-rank ties) and computes
    Pearson r on those ranks. This measures whether the model recovers the
    *relative ordering of cell types within a region* — the axis that
    per-target (across-region) metrics are blind to.

    Args:
        preds: ``[N, C]`` predicted scores (one row per region).
        target: ``[N, C]`` target scores.

    Returns:
        ``[N]`` Spearman correlation per region (CPU float tensor).
    """
    import numpy as np
    from scipy.stats import rankdata

    p = preds.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    pr = rankdata(p, axis=-1)
    tr = rankdata(t, axis=-1)
    pr = pr - pr.mean(axis=-1, keepdims=True)
    tr = tr - tr.mean(axis=-1, keepdims=True)
    cov = (pr * tr).sum(axis=-1)
    denom = np.sqrt((pr**2).sum(axis=-1) * (tr**2).sum(axis=-1))
    corr = cov / np.clip(denom, 1e-8, None)
    return torch.from_numpy(corr).float()


class SpearmanCorrAcrossTargets(torchmetrics.Metric):
    """Mean per-region Spearman correlation across the target (cell-type) axis.

    Complements the per-target (across-region) Pearson metrics: those ask
    "within a cell type, are regions ranked correctly?"; this asks "within a
    region, are cell types ranked correctly?" — the specificity axis needed
    for cell-type-targeted enhancer design.

    Valid bins (any channel unmasked) are selected from ``[B, L, C]``. Regions
    whose target is (near-)constant across tracks carry no cell-type ordering
    and are excluded. Undefined when ``C < 2`` (returns NaN).
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "spearman_across_targets"
    is_per_target: bool = False

    sum_corr: torch.Tensor
    count: torch.Tensor

    def __init__(self, min_target_std: float = 1e-6) -> None:
        super().__init__()
        self.min_target_std = min_target_std
        self.add_state("sum_corr", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch of shape ``[B, L, C]`` (mask optional)."""
        if preds.shape[-1] < 2:
            return  # across-target correlation undefined for a single track

        if mask is not None:
            valid = mask.any(dim=-1)  # [B, L]
            preds = preds[valid]  # [N, C]
            target = target[valid]  # [N, C]
        else:
            preds = preds.reshape(-1, preds.shape[-1])
            target = target.reshape(-1, target.shape[-1])

        # Drop regions with no cell-type variation in the target.
        keep = target.std(dim=-1) > self.min_target_std
        if not bool(keep.any()):
            return
        preds, target = preds[keep], target[keep]

        corr = spearman_across_targets(preds, target)  # [N], on CPU
        self.sum_corr += corr.sum().to(self.sum_corr.device)
        self.count += corr.numel()

    def compute(self) -> torch.Tensor:
        """Return scalar mean per-region across-target Spearman r (NaN if empty)."""
        if self.count == 0:
            return torch.tensor(float("nan"))
        return self.sum_corr / self.count


def specificity_corr_per_target(preds: torch.Tensor, target: torch.Tensor, method: str = "spearman") -> torch.Tensor:
    """Per-target correlation of the cell-type-*specific* signal across regions.

    Each region's vector is mean-centered across the cell-type axis to remove
    the shared accessibility component, then predictions and targets are
    correlated **per cell type across regions** on those centered values. This
    isolates whether the model captures each cell type's region-to-region
    *specificity*, rather than the shared signal that inflates the plain
    per-target correlation.

    Args:
        preds: ``[N, C]`` predicted scores (one row per region).
        target: ``[N, C]`` target scores.
        method: ``"spearman"`` (rank) or ``"pearson"`` (linear).

    Returns:
        ``[C]`` correlation per cell type (CPU float tensor).
    """
    import numpy as np
    from scipy.stats import rankdata

    x = preds.detach().cpu().numpy().astype(np.float64)
    y = target.detach().cpu().numpy().astype(np.float64)
    # Remove the per-region shared component (mean across cell types).
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    if method == "spearman":
        # Rank across regions (axis=0) within each cell type.
        x = rankdata(x, axis=0)
        y = rankdata(y, axis=0)
    # Pearson per cell type across regions.
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    cov = (xc * yc).sum(axis=0)
    denom = np.sqrt((xc**2).sum(axis=0) * (yc**2).sum(axis=0))
    corr = np.where(denom > 1e-8, cov / np.clip(denom, 1e-8, None), 0.0)
    return torch.from_numpy(np.nan_to_num(corr, nan=0.0)).float()  # [C]


class SpecificityCorrPerTarget(torchmetrics.Metric):
    """Per-target correlation of cell-type-specific signal, accumulated over an epoch.

    For each cell type, correlates predictions vs targets across regions **after
    removing each region's shared (across-cell-type) component** — see
    :func:`specificity_corr_per_target`. Reports ``[C]`` per-target values
    (logged per track + mean), mirroring :class:`PearsonCorrAcrossBatchPerTarget`
    but measuring *specificity* rather than the shared-component-dominated signal.

    Suitable for scalar-output models (DilatedCNN); accepts ``[B, 1, C]`` or
    ``[B, C]``. Mask is ignored (GAP models have no bin-level padding).

    Args:
        method: ``"spearman"`` (rank, default) or ``"pearson"`` (linear).
    """

    higher_is_better: bool = True
    full_state_update: bool = True
    log_key: str = "specificity"
    is_per_target: bool = True

    preds_list: list[torch.Tensor]
    targets_list: list[torch.Tensor]

    def __init__(self, method: str = "spearman") -> None:
        super().__init__()
        if method not in ("spearman", "pearson"):
            msg = f"method must be 'spearman' or 'pearson', got {method!r}"
            raise ValueError(msg)
        self.method = method
        self.add_state("preds_list", default=[], dist_reduce_fx="cat")
        self.add_state("targets_list", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Accumulate one batch (``[B, 1, C]`` or ``[B, C]``); mask ignored."""
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # [B, C]
        if target.dim() == 3:
            target = target.squeeze(1)  # [B, C]
        self.preds_list.append(preds)
        self.targets_list.append(target)

    @staticmethod
    def _cat_state(state: list[torch.Tensor] | torch.Tensor) -> torch.Tensor | None:
        """Concatenate a list-or-Tensor state (handles post-DDP-sync Tensor)."""
        if isinstance(state, torch.Tensor):
            return state if state.numel() > 0 else None
        if len(state) == 0:
            return None
        return torch.cat(state, dim=0)

    def compute(self) -> torch.Tensor:
        """Return ``[C]`` per-target specificity correlation across all regions."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)
        corr = specificity_corr_per_target(all_preds, all_targets, self.method)  # [C], CPU
        return corr.to(self.device)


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
            preds: ``[B, 1, C]`` or ``[B, C]`` predictions.
            target: ``[B, 1, C]`` or ``[B, C]`` targets.
            mask: Ignored (GAP models have no bin-level padding).
        """
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # [B, C]
        if target.dim() == 3:
            target = target.squeeze(1)  # [B, C]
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
        """Return ``[C]`` CCC per target across all accumulated sequences."""
        all_preds = self._cat_state(self.preds_list)
        all_targets = self._cat_state(self.targets_list)
        if all_preds is None or all_targets is None:
            return torch.tensor(0.0, device=self.device)

        pred_mean = all_preds.mean(dim=0)  # [C]
        target_mean = all_targets.mean(dim=0)  # [C]

        pred_c = all_preds - pred_mean  # [N, C]
        target_c = all_targets - target_mean  # [N, C]

        cov = (pred_c * target_c).mean(dim=0)  # [C]
        pred_var = (pred_c**2).mean(dim=0)  # [C]
        target_var = (target_c**2).mean(dim=0)  # [C]
        mean_diff_sq = (pred_mean - target_mean) ** 2  # [C]

        denom = pred_var + target_var + mean_diff_sq
        ccc = torch.where(denom > 1e-8, 2 * cov / denom, torch.zeros_like(cov))
        return torch.nan_to_num(ccc, nan=0.0)  # [C]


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
            preds: ``[B, 1, C]`` or ``[B, C]`` predictions.
            target: ``[B, 1, C]`` or ``[B, C]`` targets.
            mask: Ignored.
        """
        if preds.dim() == 3:
            preds = preds.squeeze(1)  # [B, C]
        if target.dim() == 3:
            target = target.squeeze(1)  # [B, C]
        silent = target < self.zero_threshold  # [B, C] bool
        self.sum_pred += preds[silent].sum()
        self.count += silent.sum()

    def compute(self) -> torch.Tensor:
        """Return scalar mean prediction for silent target positions."""
        return self.sum_pred / self.count.clamp(min=1)
