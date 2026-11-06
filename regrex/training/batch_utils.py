"""
Training utilities for batch processing and logging.
"""

from collections.abc import Mapping

import torch

from regrex.models.base import OutputGeometry, model_output_geometry
from regrex.models.forward import forward_with_content_mask
from regrex.utils.crop_geometry import center_crop_bins_to_bp, center_crop_bounds
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

logger = setup_logger(__name__)

# One-shot guard so the content_mask fallback deprecation is logged at most once per
# process, not once per batch (which would flood logs during training).
_CONTENT_MASK_FALLBACK_WARNED = False


def resolve_content_mask(
    batch: dict[str, torch.Tensor],
    seq: torch.Tensor,
    pad_value: int = PADDING_INDEX,
) -> torch.Tensor:
    """Resolve the bp-resolution content mask for a batch, preferring an explicit one.

    Polarity (see :data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`):
    ``True`` = real biological content, ``False`` = fill/padding.

    - If ``batch`` carries ``"content_mask"`` it is used directly (moved to ``seq``'s
      device, cast to ``bool``).
    - Otherwise the mask is *inferred* from ``seq != pad_value`` and a one-time
      deprecation warning is emitted. This is a documented transitional shim (not a
      silent fallback): the inferred mask is correct **only** for pad-token / ``-1``
      fill, because with ``N`` padding a real ``N`` base is indistinguishable from an
      ``N`` pad. Producers should emit an explicit ``content_mask`` (see
            :class:`~regrex.data.inputs.sequence_data.SequenceData`).

    Args:
        batch: Batch dict, optionally containing ``"content_mask"`` of shape ``(B, L)``.
        seq: Integer-encoded sequence tensor ``(B, L)``.
        pad_value: Fill value used to infer the mask when ``content_mask`` is absent.

    Returns:
        Boolean content mask ``(B, L)`` on ``seq``'s device.
    """
    if "content_mask" in batch:
        return batch["content_mask"].to(seq.device, non_blocking=True).bool()

    global _CONTENT_MASK_FALLBACK_WARNED
    if not _CONTENT_MASK_FALLBACK_WARNED:
        logger.warning(
            "Batch has no 'content_mask'; inferring it from `seq != %d`. This transitional "
            "fallback is correct ONLY for pad-token/-1 fill (with N padding a real N base "
            "cannot be distinguished from an N pad). Update the data producer to emit an "
            "explicit content_mask.",
            pad_value,
        )
        _CONTENT_MASK_FALLBACK_WARNED = True
    return seq != pad_value


def _resolve_and_check_content_mask(batch: dict[str, torch.Tensor], seq: torch.Tensor) -> torch.Tensor:
    """Resolve the content mask for a batch and validate its shape against ``seq``.

    Thin wrapper around :func:`resolve_content_mask` that also enforces the ``(B, L)``
    shape contract. Called by the batch processors so the content mask is carried and
    validated end-to-end (and the one-time fallback deprecation surfaces) *before*
    mask-aware pooling consumes it in a follow-up. The returned mask does not yet feed
    the loss, so this is behaviour-neutral.

    Args:
        batch: Batch dict, optionally containing ``"content_mask"``.
        seq: Integer-encoded sequence tensor ``(B, L)``.

    Returns:
        Boolean content mask ``(B, L)`` on ``seq``'s device.

    Raises:
        ValueError: If the resolved mask shape does not match ``seq``.
    """
    content_mask = resolve_content_mask(batch, seq)
    if content_mask.shape != seq.shape:
        msg = f"content_mask shape {tuple(content_mask.shape)} does not match seq shape {tuple(seq.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    return content_mask


def center_crop_target(
    target: torch.Tensor, mask: torch.Tensor | None, output_length: int, *, input_bins: int | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select the model's input-relative central bins from a target and optional mask.

    A crop of a crop is not generally a direct centre crop. With ``input_bins=16``,
    a stored 7-bin target starts at input bin 4, while 4 model bins start at bin 6:
    keep target indices ``[2, 6)``, not the independently centred ``[1, 5)``.

    Args:
        target: Target tensor ``(B, L, C)``.
        mask: Optional mask tensor ``(B, L)`` or ``(B, L, C)``.
        output_length: Desired temporal length after cropping.
        input_bins: Original model-input bin count. Both the stored target and model
            output are centred on this grid. If omitted, the target is the full grid.

    Returns:
        Tuple of (cropped_target, cropped_mask). Mask is ``None`` if input mask was ``None``.
        Mask shape is preserved: 2-D input returns 2-D, 3-D returns 3-D.
    """
    start, end = center_crop_bounds(target.size(1), output_length)
    if input_bins is not None:
        stored_start, _ = center_crop_bounds(input_bins, target.size(1))
        model_start, model_end = center_crop_bounds(input_bins, output_length)
        start, end = model_start - stored_start, model_end - stored_start
    cropped_target = target.narrow(1, start, end - start)
    if mask is None:
        return cropped_target, None
    return cropped_target, mask.narrow(1, start, end - start)


def content_mask_for_output(content_mask: torch.Tensor, output_bins: int, bin_size: int) -> torch.Tensor:
    """Crop a ``(B, L)`` content mask to the bp span the model's ``output_bins`` cover.

    The model crops its binned output on the bin grid, so the span is
    :func:`~regrex.utils.crop_geometry.center_crop_bins_to_bp` of the ``L // bin_size`` input
    bins, not a bp-centred crop (for ``L=2048``, ``bin_size=128``, ``output_bins=7`` the span
    starts at bp ``512``, not ``576``). Masks that already cover ``output_bins * bin_size`` or
    fewer bp are returned unchanged.

    Raises:
        ValueError: ``L`` is not a multiple of ``bin_size`` while a crop is needed, or
            ``output_bins`` exceeds the input bins.
    """
    seq_len = content_mask.size(1)
    if seq_len <= output_bins * bin_size:
        return content_mask
    bp_start, bp_end = center_crop_bins_to_bp(seq_len, bin_size, output_bins)
    return content_mask.narrow(1, bp_start, bp_end - bp_start)


# A multi-bin bin is supervised only if this fraction of its base pairs is real
# content — a mostly-padded chromosome-end bin should not be supervised. Single-bin
# (GAP) models use an any-content rule instead (see bin_mask_from_content_mask).
# The value is ~1.0 ("essentially all content"), not exactly 1.0, purely as tolerance
# for float error and adaptive_avg_pool1d fractional bin boundaries — NOT a deliberate
# "1% padding is acceptable" policy (side effect: at bin_size=128 it admits <=1 pad bp
# per bin).
_MULTI_BIN_CONTENT_THRESHOLD = 0.99


def bin_mask_from_content_mask(
    content_mask: torch.Tensor, n_bins: int, n_channels: int, bin_size: int = 128
) -> torch.Tensor:
    """Reduce a bp-resolution content mask to a bin-level loss/metric mask.

    Canonical ``content_mask (B, L) -> bin_mask (B, n_bins, n_channels)`` reduction.
    The pooling mechanics (exact-division ``reshape().mean()`` or adaptive pooling)
    match the historical sequence-derived mask; only the source of validity changes
    (an explicit content mask instead of ``seq != PADDING_INDEX``), so the pad value
    no longer affects masking.

    The bin-validity rule branches on output geometry:

    - **Multi-bin** (``n_bins > 1``): a bin is valid only if more than
      :data:`_MULTI_BIN_CONTENT_THRESHOLD` of its positions are content. Conservative:
      a bin that is mostly chromosome-end padding is not supervised.
    - **Single-bin / GAP** (``n_bins == 1``): a bin is valid if it contains *any*
      content. The whole construct pools to one bin, so a near-full-content rule would
      drop every short/padded sample from the loss. Every real sample has content, so
      it stays supervised (the masked GAP already de-dilutes its ``(B, 1, C)`` output).

    This helper only knows the bin count. Training reduces masks through
    :func:`support_mask_from_content`, which selects the rule from the model's declared
    output geometry so a one-bin profile is not treated as a pooled scalar.

    Args:
        content_mask: Boolean bp-resolution mask ``(B, L)``; ``True``
            (:data:`~regrex.utils.sequence_encoding.CONTENT_MASK_CONTENT`) marks real
            content, ``False`` marks fill/padding.
        n_bins: Number of bins in the target.
        n_channels: Number of channels in the target.
        bin_size: Number of base pairs per bin (default: 128).

    Returns:
        Mask tensor ``(B, n_bins, n_channels)`` where 1=valid, 0=masked, on
        ``content_mask``'s device.
    """
    device = content_mask.device
    B, L = content_mask.shape

    mask_f = content_mask.float()  # (B, L), on the caller's device

    # Fast path for base-pair resolution models where bins == bases
    if bin_size == 1 and L == n_bins:
        return mask_f.unsqueeze(-1).expand(B, n_bins, n_channels)

    # A single output bin (GAP) is valid on any content; multi-bin uses the
    # conservative content-fraction rule.
    threshold = 0.0 if n_bins == 1 else _MULTI_BIN_CONTENT_THRESHOLD

    # Reduce the bp mask to a per-bin content fraction on the caller's device. Only the
    # non-divisible case leaves the device: F.adaptive_avg_pool1d has a GPU kernel bug
    # (cudaErrorIllegalAddress when L % n_bins != 0), so that path pools on CPU.
    if L % n_bins == 0:
        bin_width = L // n_bins
        content_fraction = mask_f.reshape(B, n_bins, bin_width).mean(dim=2)  # (B, n_bins)
    else:
        import torch.nn.functional as F

        content_fraction = F.adaptive_avg_pool1d(mask_f.cpu().unsqueeze(1), n_bins).squeeze(1).to(device)

    bin_mask = (content_fraction > threshold).float()  # (B, n_bins)

    # Expand to (B, n_bins, n_channels) and move to original device
    bin_mask = bin_mask.unsqueeze(-1).expand(B, n_bins, n_channels)

    return bin_mask.to(device)


def create_bin_mask_from_sequence(seq: torch.Tensor, n_bins: int, n_channels: int, bin_size: int = 128) -> torch.Tensor:
    """Back-compat shim: build a bin mask from a sentinel-padded sequence.

    Infers the content mask as ``seq != PADDING_INDEX`` and delegates to
    :func:`bin_mask_from_content_mask`. Correct only for ``-1``/pad-token fill — with
    ``N`` padding a real ``N`` base is indistinguishable from an ``N`` pad (see
    :func:`resolve_content_mask`). Prefer building the bin mask from an explicit
    ``content_mask`` via :func:`bin_mask_from_content_mask`.

    Intentionally silent (no deprecation warning): unlike :func:`resolve_content_mask`,
    which runs on the live per-batch training path, this shim is not called by any batch
    processor and is retained only for tests and external back-compat, so a per-call
    warning would be noise.

    Args:
        seq: Sequence tensor ``(B, L)`` with :data:`PADDING_INDEX` for padding.
        n_bins: Number of bins in the target.
        n_channels: Number of channels in the target.
        bin_size: Number of base pairs per bin (default: 128).

    Returns:
        Mask tensor ``(B, n_bins, n_channels)`` where 1=valid, 0=padded.
    """
    return bin_mask_from_content_mask(seq != PADDING_INDEX, n_bins, n_channels, bin_size)


def select_valid_bins(
    output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select valid bins for the loss, **preserving the track (C) axis**.

    A bin is kept if all its tracks are valid (``mask.all(dim=-1)``), yielding
    ``(N_valid_bins, C)`` tensors. Keeping the trailing ``C`` axis is required
    by profile losses such as :class:`CosineMSELogLoss`, whose cosine term
    operates across cell types (``dim=-1``); flattening with ``output[mask]``
    would collapse ``C`` and make that term degenerate.

    For element-wise losses (Poisson, MSE, ...) the result is numerically
    identical to the flattened form: their ``mean``/``sum`` reduction is over
    all elements regardless of shape, and the bin mask is uniform across the
    track axis (see :func:`bin_mask_from_content_mask`), so ``all`` and
    ``any`` select the same bins.

    Args:
        output: Predictions ``(B, L, C)``.
        target: Targets ``(B, L, C)``.
        mask: Boolean validity mask ``(B, L, C)``.

    Returns:
        Tuple of ``(output_valid, target_valid)``, each ``(N_valid_bins, C)``.
    """
    valid = mask.all(dim=-1)  # (B, L); == any() under the channel-uniform mask
    return output[valid], target[valid]


def compute_masked_loss(
    loss_fn: torch.nn.Module, output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Apply the mask and compute the loss, dispatching on the loss's structure needs.

    Structure-aware losses (``loss_fn.needs_window_structure``) require the intact
    ``(B, L, C)`` window to reduce over positions per sample; they receive the
    unflattened tensors plus the mask. Element-wise losses take the existing
    flattened ``(N_valid_bins, C)`` fast path, which is numerically identical for
    them (see :func:`select_valid_bins`).

    Args:
        loss_fn: Loss function.
        output: Predictions ``(B, L, C)``.
        target: Targets ``(B, L, C)``.
        mask: Boolean validity mask ``(B, L, C)``.

    Returns:
        Scalar loss. Zero (with graph) when ``mask`` excludes every value; excluded
        targets and predictions are replaced by zero before a structure-aware loss
        sees them.

    A zero loss still runs the optimizer step: weight decay and stale momentum move
    the parameters once, with no gradient. Skipping the step safely would need every
    distributed rank to agree first, so the one decay step is accepted.
    """
    if getattr(loss_fn, "needs_window_structure", False):
        # Excluded values may be NaN or Inf, in the target (stored invalid) or in the
        # prediction (a model that leaves fill bins undefined). A structured loss weights
        # by the mask, and NaN * 0 is NaN, so neutralise both before any arithmetic.
        output = torch.where(mask, output, torch.zeros_like(output))
        target = torch.where(mask, target, torch.zeros_like(target))
        return loss_fn(output, target, mask=mask)
    output_valid, target_valid = select_valid_bins(output, target, mask)
    if output_valid.numel() == 0:
        # Nothing is supervised (for example every row is fill). The loss of an empty
        # selection would be NaN; its sum is zero, keeps the graph so every distributed
        # rank still steps, and never reads an excluded (possibly non-finite) prediction.
        logger.warning(
            "No supervised values in this batch: all %d rows are excluded; contributing a zero loss.",
            output.size(0),
        )
        return output_valid.sum()
    return loss_fn(output_valid, target_valid)


def supervised_rows(mask: torch.Tensor) -> torch.Tensor:
    """Boolean ``(B,)`` selector of the rows that hold at least one supervised value."""
    return mask.reshape(mask.shape[0], -1).any(dim=1)


def select_supervised_rows(
    preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop the rows of a batch that have no supervised value.

    Row-level metrics (scalar correlation, CCC, zero penalty, classification) have no
    bin to exclude; the only exclusion the mask can express for them is a whole row,
    such as an all-fill window. Those rows carry placeholder or invalid targets and
    must not be scored.

    Args:
        preds: ``(B, ...)`` predictions.
        target: ``(B, ...)`` targets, same leading size.
        mask: ``(B, ...)`` validity mask broadcastable to ``target``, or ``None``.

    Returns:
        ``(preds, target)`` restricted to rows where ``mask`` has any truthy value.
    """
    if mask is None:
        return preds, target
    keep = supervised_rows(mask)
    return preds[keep], target[keep]


def supervised_count(loss_fn: torch.nn.Module, mask: torch.Tensor) -> int:
    """Number of units :func:`compute_masked_loss` averaged over, for epoch-weighted logging.

    A structure-aware loss averages over the windows with any valid bin; an element-wise
    loss averages over the valid values. Passed as ``batch_size`` to
    ``LightningModule.log``, this count makes the epoch mean of per-batch losses equal
    the mean over every supervised unit of the epoch, instead of weighting each batch
    by its row count. It is zero when nothing is supervised, so the zero loss of such a
    batch drops out of the epoch mean.

    Args:
        loss_fn: The loss ``compute_masked_loss`` dispatched on.
        mask: Boolean validity mask ``(B, L, C)``.

    Returns:
        Python int; the host transfer belongs at the logging boundary only.
    """
    if getattr(loss_fn, "needs_window_structure", False):
        return int(supervised_rows(mask).sum().item())
    return int(mask.sum().item())


def supervised_weighted_mean(losses: Mapping[str, torch.Tensor], counts: Mapping[str, int]) -> torch.Tensor:
    """Mean of per-group losses weighted by their supervised counts, for logging.

    Each group's loss (one species, say) already averages over its own supervised units,
    so weighting by ``counts`` gives the mean over every supervised unit of the batch.
    Logged with ``batch_size=sum(counts.values())`` the epoch mean is then exact, which
    an unweighted mean of the groups is not when their counts differ.

    Args:
        losses: Scalar loss per group.
        counts: :func:`supervised_count` per group, same keys.

    Returns:
        Scalar tensor; zero when nothing is supervised.
    """
    first = next(iter(losses.values()))
    total = sum(counts.values())
    if total == 0:
        return first * 0.0
    weighted = torch.zeros((), device=first.device, dtype=first.dtype)
    for name, loss in losses.items():
        weighted = weighted + loss * counts[name]
    return weighted / total


def forward_batch(
    batch: dict[str, torch.Tensor], model: torch.nn.Module, device: torch.device
) -> tuple[torch.Tensor | dict[str, torch.Tensor], torch.Tensor]:
    """Predict from a batch using the shared sequence and content-mask contract.

    Used by loss/metric processing and prediction visualization. Move sequences to
    ``device``, normalize invalid indices, resolve and check the explicit/fallback
    ``(B, L)`` content mask, and forward it only to models that consume it.
    Returns predictions (a tensor or species-keyed mapping) and the resolved mask.
    No loss is computed and autograd/precision contexts are left to the caller.
    """
    seq = batch["seq"].to(device, non_blocking=True)
    if seq.max() > N_INDEX:
        logger.warning(
            "Sequence tensor contains values > %d; replacing them with %d for padding.",
            N_INDEX,
            PADDING_INDEX,
        )
        seq = torch.where(seq > N_INDEX, PADDING_INDEX, seq)
    content_mask = _resolve_and_check_content_mask(batch, seq)
    output = forward_with_content_mask(model, seq, content_mask=content_mask)
    return output, content_mask


def prepare_targets(
    target: torch.Tensor,
    target_mask: torch.Tensor | None,
    content_mask: torch.Tensor,
    *,
    output_bins: int,
    bin_size: int,
    target_coordinates: torch.Tensor | None = None,
    output_geometry: OutputGeometry | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop targets and resolve the effective supervision mask for loss and validation.

    With ``target_coordinates (B, 4)``, validate the measured interval and select
    supervision on the declared model geometry, never by tensor shape alone.
    Without coordinates, retain the historical input-grid crop (unverified legacy
    placement). Scalar geometry never treats interface ``bin_size=1`` as one bp.

    Targets are ``(B, output_bins, C)`` after selection. A bin is supervised only
    when two distinct facts agree: the explicit assay validity ``target_mask``
    ``(B, output_bins)``, when the store declares one, and the input support
    :func:`support_mask_from_content` reduces from the content mask by the declared
    output geometry. A stored value whose input is all fill is excluded even when
    the store marks it valid; an invalid (for example NaN) stored value stays
    excluded however much content its input has, so it never reaches the loss or the
    run's target checks. Without coordinates, the content mask is reduced over the
    scored region on the original input bin grid, not the wider model input; both
    target and content-mask crops use that grid so odd bin counts stay aligned. The
    returned mask is boolean, contiguous and has the same shape as the cropped
    targets, preserving the track axis.
    """
    if target_coordinates is not None:
        target, target_mask, content_mask = _align_target_coordinates(
            target,
            target_mask,
            content_mask,
            target_coordinates,
            output_bins=output_bins,
            bin_size=bin_size,
            output_geometry=output_geometry,
        )
    elif output_bins < target.size(1):
        target, target_mask = center_crop_target(
            target, target_mask, output_bins, input_bins=content_mask.size(1) // bin_size
        )
    if target.ndim != 3 or target.size(1) != output_bins:
        msg = f"Expected targets (B, {output_bins}, C), got {tuple(target.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    support = support_mask_from_content(
        content_mask,
        output_bins=output_bins,
        bin_size=bin_size,
        output_geometry=output_geometry,
        on_prediction_grid=target_coordinates is not None,
    )
    mask = support.to(target.device, non_blocking=True).unsqueeze(-1).expand_as(target)
    if target_mask is not None:
        if target_mask.shape != target.shape[:2]:
            msg = f"target_mask shape {tuple(target_mask.shape)} does not match targets {tuple(target.shape[:2])}"
            logger.error(msg)
            raise ValueError(msg)
        mask = mask & target_mask.to(target.device, non_blocking=True).bool().unsqueeze(-1).expand_as(target)
    # expand() is non-contiguous; boolean indexing on it can fail on CUDA under DDP.
    return target, mask.contiguous()


def support_mask_from_content(
    content_mask: torch.Tensor,
    *,
    output_bins: int,
    bin_size: int,
    output_geometry: OutputGeometry | None,
    on_prediction_grid: bool = False,
) -> torch.Tensor:
    """Reduce a ``(B, L)`` content mask to the ``(B, output_bins)`` predictions the input supports.

    Input support says which predictions rest on biological content. It comes from the
    recorded geometry (``content_mask``: fill is ``False``; every real base, ``N``
    included, is ``True``), never from nucleotide values. Assay validity
    (``target_mask``) is a separate fact; :func:`prepare_targets` requires both.

    The rule follows the declared output geometry, not the number of bins. With an
    ``L=8`` input written as content ``X`` and fill ``.`` at positions ``0..7``:

    - ``"scalar"``: the model pools its input into one prediction, so it is supported
      when any position of the scored region is content. ``XXXX....``, ``....XXXX``,
      ``X.......`` and ``...X....`` are all supported; only ``........`` is not. The
      scored region is the whole window, or the measured interval when
      ``target_coordinates`` record one (:func:`prepare_targets` restricts the mask to
      it first), so content outside the measured interval does not count.
    - ``"profile"``: each bin is supported when essentially all of its positions are
      content (:data:`_MULTI_BIN_CONTENT_THRESHOLD`). This includes a one-bin profile,
      whose bin covers the ``bin_size`` central positions of the input grid: with
      ``bin_size=1`` and ``output_bins=1`` only position 3
      (:func:`~regrex.utils.crop_geometry.center_crop_bins_to_bp`) counts, so
      ``XXXX....`` is supported and ``....XXXX`` is not.
    - ``None`` (no :class:`~regrex.models.base.ModelConstraints`): a one-bin output is
      ambiguous between a pooled scalar and a one-bin profile and is refused. A
      multi-bin output follows the profile rule.

    Args:
        content_mask: Boolean ``(B, L)`` content mask.
        output_bins: Bins the model predicts.
        bin_size: Base pairs per output bin.
        output_geometry: The model's declared output geometry.
        on_prediction_grid: ``True`` when ``content_mask`` already covers exactly the
            model's prediction interval (coordinate-aligned targets); otherwise a
            profile mask is first cropped to it with :func:`content_mask_for_output`.

    Returns:
        Boolean ``(B, output_bins)`` mask on ``content_mask``'s device.

    Raises:
        ValueError: ``output_geometry`` is ``None`` for a one-bin output, or
            ``"scalar"`` with more than one bin.
    """
    if output_geometry == "scalar":
        if output_bins != 1:
            msg = f"Scalar output geometry predicts one pooled bin, got output_bins={output_bins}."
            logger.error(msg)
            raise ValueError(msg)
        return content_mask.bool().any(dim=1, keepdim=True)
    if output_geometry is None and output_bins == 1:
        msg = (
            "A one-bin output without declared output geometry is ambiguous between a pooled scalar and a "
            "one-bin profile; declare ModelConstraints.output_geometry on the model class."
        )
        logger.error(msg)
        raise ValueError(msg)
    if not on_prediction_grid:
        content_mask = content_mask_for_output(content_mask, output_bins, bin_size)
    if output_bins == 1:
        # One spatial bin is not a pooled prediction: it still requires essentially all bp.
        return content_mask.float().mean(dim=1, keepdim=True) > _MULTI_BIN_CONTENT_THRESHOLD
    return bin_mask_from_content_mask(content_mask, output_bins, 1, bin_size)[:, :, 0].bool()


def _align_target_coordinates(
    target: torch.Tensor,
    target_mask: torch.Tensor | None,
    content_mask: torch.Tensor,
    coordinates: torch.Tensor,
    *,
    output_bins: int,
    bin_size: int,
    output_geometry: OutputGeometry | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Map targets and masks together from nominal input bp to the prediction grid."""

    def fail(message: str) -> None:
        logger.error(message)
        raise ValueError(message)

    if output_geometry not in ("scalar", "profile"):
        fail("Coordinate-aware targets require model ModelConstraints declaring scalar or profile output geometry.")
    if target.ndim != 3 or coordinates.shape != (target.size(0), 4) or coordinates.dtype != torch.long:
        fail("Expected targets (B, stored_bins, C) and integer target_coordinates (B, 4).")
    if target_mask is not None and target_mask.shape != target.shape[:2]:
        fail("target_mask must match the stored targets (B, stored_bins) before coordinate selection.")
    coordinates = coordinates.to(target.device, non_blocking=True)
    length, start, end, width = coordinates.unbind(dim=1)
    if not torch.all(
        (length == content_mask.size(1))
        & (start >= 0)
        & (end <= length)
        & (width > 0)
        & (end - start == target.size(1) * width)
    ):
        fail("Invalid target_coordinates: nominal input length, measured interval and aggregation width disagree.")
    if output_geometry == "scalar":
        if target.size(1) != 1 or output_bins != 1:
            fail("Scalar supervision requires one measured value; aggregate during preparation, not by cropping bins.")
        # Keep the full nominal mask but exclude bases outside each measured region.
        positions = torch.arange(content_mask.size(1), device=target.device)
        measured = (positions[None, :] >= start[:, None]) & (positions[None, :] < end[:, None])
        return target, target_mask, content_mask.to(target.device) & measured

    prediction_start, prediction_end = center_crop_bins_to_bp(content_mask.size(1), bin_size, output_bins)
    if not torch.all(width == bin_size):
        fail(f"Target aggregation width must equal profile model bin_size={bin_size}; rebuild compatible targets.")
    if not torch.all((prediction_start - start) % bin_size == 0):
        fail(
            f"Target bin origins are incompatible with model prediction interval [{prediction_start}, {prediction_end})."
        )
    if not torch.all((start <= prediction_start) & (end >= prediction_end)):
        fail(f"Stored target must cover model prediction interval [{prediction_start}, {prediction_end}).")
    indices = (prediction_start - start[:, None]) // bin_size + torch.arange(output_bins, device=target.device)
    target = target.gather(1, indices[:, :, None].expand(-1, -1, target.size(2)))
    if target_mask is not None:
        target_mask = target_mask.to(target.device, non_blocking=True).gather(1, indices)
    return target, target_mask, content_mask[:, prediction_start:prediction_end]


def process_single_batch(
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process a single-species batch.

    Args:
        batch: Dict with ``"seq"`` and ``"target"`` keys.
        model: Sequence-to-function model.
        loss_fn: Loss function.
        device: Target device.

    Returns:
        Tuple of ``(loss, output, target, mask)``.
    """
    output, content_mask = forward_batch(batch, model, device)
    assert isinstance(output, torch.Tensor), "Single-species model must return a tensor"
    target = batch["target"].to(device, non_blocking=True)  # B, bins, C

    # Debug logging
    logger.debug("Output shape after model forward: %s", output.shape)
    logger.debug("Target shape before cropping: %s", target.shape)
    logger.debug(
        "Model attributes - bin_size: %s, output_bins: %s",
        getattr(model, "bin_size", "NOT FOUND"),
        getattr(model, "output_bins", "NOT FOUND"),
    )

    bin_size = getattr(model, "bin_size", 128)
    target, mask = prepare_targets(
        target,
        batch.get("target_mask"),
        content_mask,
        output_bins=output.size(1),
        bin_size=bin_size,
        target_coordinates=batch.get("target_coordinates"),
        output_geometry=model_output_geometry(model),
    )
    logger.debug(
        "Mask shape: %s, created with n_bins=%s, n_channels=%s, bin_size=%s",
        mask.shape,
        output.size(1),
        output.size(2),
        bin_size,
    )

    loss = compute_masked_loss(loss_fn, output, target, mask)
    regularization_loss = getattr(model, "regularization_loss", None)
    if regularization_loss is not None:
        loss = loss + regularization_loss()
    return loss, output, target, mask


def process_multi_batch(
    batch_dict: dict[str, dict[str, torch.Tensor]],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    species_list: list[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Process a multi-species batch.

    Args:
        batch_dict: Dict mapping species to batch dicts.
        model: Sequence-to-function model.
        loss_fn: Loss function.
        device: Target device.
        species_list: Species to process.

    Returns:
        Tuple of ``(losses, outputs, targets, masks)`` dicts keyed by species.
    """
    losses = {}
    outputs = {}
    targets = {}
    masks = {}

    for species in species_list:
        if species not in batch_dict:
            continue

        batch = batch_dict[species]
        predictions, content_mask = forward_batch(batch, model, device)
        assert isinstance(predictions, dict), "Multi-species model must return a species-keyed mapping"
        output = predictions[species]
        target = batch["target"].to(device, non_blocking=True)

        bin_size = getattr(model, "bin_size", 128)
        target, mask = prepare_targets(
            target,
            batch.get("target_mask"),
            content_mask,
            output_bins=output.size(1),
            bin_size=bin_size,
            target_coordinates=batch.get("target_coordinates"),
            output_geometry=model_output_geometry(model),
        )
        losses[species] = compute_masked_loss(loss_fn, output, target, mask)
        outputs[species] = output
        targets[species] = target
        masks[species] = mask

    return losses, outputs, targets, masks


def process_multi_batch_cross_species() -> dict[str, torch.Tensor]:
    """Process a multi-species batch with orthologous targets (Mode 4).

    Not yet implemented. Requires data loader modifications to provide
    orthologous targets. See ``zarr_dataset.py`` for TODOs.
    """
    raise NotImplementedError(
        "Mode 4 requires data loader modifications to provide orthologous targets. See zarr_dataset.py for TODOs."
    )

    # Future implementation sketch:
    # losses = {}
    # for input_species in species_list:
    #     batch = batch_dict[input_species]
    #     seq = batch["seq"].to(device)
    #
    #     # Get all head outputs
    #     all_outputs = model(seq)
    #
    #     # Get orthologous targets for ALL species
    #     targets = {}
    #     masks = {}
    #     for target_species in species_list:
    #         targets[target_species] = batch[f"target_{target_species}"].to(device)
    #         masks[target_species] = batch[f"mask_{target_species}"].to(device)
    #
    #     # Get similarity scores
    #     similarity_scores = {}
    #     for other_species in species_list:
    #         if other_species != input_species:
    #             similarity_scores[other_species] = batch[f"similarity_{other_species}"].to(device)
    #
    #     # Loss function handles conservation weighting
    #     losses[input_species] = loss_fn(
    #         predictions=all_outputs,
    #         targets=targets,
    #         masks=masks,
    #         similarity_scores=similarity_scores,
    #     )
    #
    # return losses


def process_finetune_batch(
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Process a batch for finetuning with HeadAdapterWrapper.

    Handles one-hot encoding conversion and HeadAdapterWrapper's special forward signature
    (returns loss when target is provided, predictions otherwise).

    Args:
        batch: Batch dict with 'seq' and 'target' keys
        model: HeadAdapterWrapper instance
        loss_fn: Loss function (not used directly, HeadAdapterWrapper handles loss internally)
        device: Device to move tensors to

    Returns:
        Tuple of (loss, output, target, mask)
    """
    from regrex.utils.sequence_encoding import indices_to_onehot

    seq = batch["seq"].to(device, non_blocking=True)  # (B, L) integer encoded
    if seq.max() > N_INDEX:
        logger.warning(
            "Sequence tensor contains values > %d; replacing them with %d for padding.",
            N_INDEX,
            PADDING_INDEX,
        )
        seq = torch.where(seq > N_INDEX, PADDING_INDEX, seq)
    # Resolve the content mask end-to-end. Finetune models (HeadAdapterWrapper over
    # Enformer/Borzoi) are binned, not GAP models, so they do not consume it in the
    # forward pass, but the loss-side bin mask is still built from it.
    content_mask = _resolve_and_check_content_mask(batch, seq)

    target = batch["target"].to(device, non_blocking=True)  # (B, bins, C)

    # Convert to one-hot encoding using the project's canonical encoding
    seq_one_hot = indices_to_onehot(seq)  # (B, L, 4)

    # Settle the output grid before anything is collected. With auto_set_target_length (the
    # upstream default) the adapter crops its output to the supplied target's bin count on the
    # loss call, so the target defines the grid and both are centred on the input bins. With a
    # fixed crop the model defines the grid and the stored target is mapped onto it.
    bin_size = getattr(model, "bin_size", 128)
    fixed_bins = target.size(1)
    if not getattr(model, "auto_set_target_length", False):
        with torch.no_grad():
            fixed_bins = model(seq_one_hot, target=None).size(1)
        if fixed_bins > target.size(1):
            msg = (
                f"The fine-tuning model keeps {fixed_bins} output bins but the batch supplies {target.size(1)} "
                "target bins; a fixed crop cannot be supervised by fewer bins. Store targets covering the "
                "output or enable auto_set_target_length."
            )
            logger.error(msg)
            raise ValueError(msg)

    # The adapter's auto crop still uses the model grid, not the stored placement.
    # Validate before targets can reach its internal loss, including equal shapes.
    target, mask = prepare_targets(
        target,
        batch.get("target_mask"),
        content_mask,
        output_bins=fixed_bins,
        bin_size=bin_size,
        target_coordinates=batch.get("target_coordinates"),
        output_geometry="profile",
    )

    # HeadAdapterWrapper returns loss when given the target; it may update its crop first.
    loss = model(seq_one_hot, target=target)
    if isinstance(loss, torch.Tensor) and loss.dim() > 0:
        loss = loss.mean()

    # Predictions on the grid the loss just used.
    with torch.no_grad():
        output = model(seq_one_hot, target=None)
    if output.size(1) != target.size(1):
        msg = (
            f"Fine-tuning predictions have {output.size(1)} bins but the aligned target has {target.size(1)}; "
            "the adapter's crop did not settle on the target grid."
        )
        logger.error(msg)
        raise ValueError(msg)

    if batch.get("target_mask") is None:
        # Preserve the adapter processor's existing public mask dtype.
        mask = mask.float()

    return loss, output, target, mask
