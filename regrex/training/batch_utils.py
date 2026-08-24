"""
Training utilities for batch processing and logging.
"""

from collections.abc import Mapping

import torch

from regrex.data.target_processing import TargetChunk, TargetPipeline
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX

logger = setup_logger(__name__)


def _apply_target_pipeline(
    target: torch.Tensor,
    target_mask: torch.Tensor | None,
    pipeline: TargetPipeline | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transform on-device targets through ``pipeline``, preserving invalid bins.

    Runs after ``target`` is on ``device`` so the transform (and its per-device
    parameter cache) execute where the batch already lives. Masked bins keep their
    source fill value: :meth:`TargetPipeline.forward_chunk` transforms only valid bins.

    Args:
        target: Targets ``(B, output_bins, C)`` already on ``device``.
        target_mask: Optional per-bin validity mask ``(B, output_bins)``; moved to
            ``device`` and cast to ``bool`` only when a pipeline is applied.
        pipeline: Pipeline to apply, or ``None`` for the no-op path.
        device: Device the targets live on.

    Returns:
        ``(target, target_mask)`` unchanged when ``pipeline`` is ``None`` (no clone, no
        transfer); otherwise the transformed targets and the on-device boolean mask.
    """
    if pipeline is None:
        return target, target_mask
    mask = target_mask.to(device, non_blocking=True).bool() if target_mask is not None else None
    chunk = pipeline.forward_chunk(TargetChunk(values=target, valid_mask=mask))
    return chunk.values, chunk.valid_mask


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
      :class:`~regrex.data.sequence_data.SequenceData`).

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
    target: torch.Tensor, mask: torch.Tensor | None, output_length: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Center crop target and optionally mask to match output length.

    Args:
        target: Target tensor ``(B, L, C)``.
        mask: Optional mask tensor ``(B, L)`` or ``(B, L, C)``.
        output_length: Desired temporal length after cropping.

    Returns:
        Tuple of (cropped_target, cropped_mask). Mask is ``None`` if input mask was ``None``.
        Mask shape is preserved: 2-D input returns 2-D, 3-D returns 3-D.
    """
    target_center = target.size(1) // 2
    start = target_center - output_length // 2
    end = start + output_length

    if mask is not None:
        cropped_mask = mask[:, start:end] if mask.dim() == 2 else mask[:, start:end, :]
        return target[:, start:end, :], cropped_mask
    else:
        return target[:, start:end, :], None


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

    # Compute the mask on CPU to avoid a PyTorch GPU kernel bug where
    # F.adaptive_avg_pool1d crashes with cudaErrorIllegalAddress when
    # L % n_bins != 0.  The mask is small so the CPU→GPU transfer is cheap.
    mask_cpu = content_mask.cpu().float()  # (B, L)

    # Fast path for base-pair resolution models where bins == bases
    if bin_size == 1 and L == n_bins:
        bin_mask = mask_cpu.unsqueeze(-1).expand(B, n_bins, n_channels)
        return bin_mask.to(device)

    # A single output bin (GAP) is valid on any content; multi-bin uses the
    # conservative content-fraction rule.
    threshold = 0.0 if n_bins == 1 else _MULTI_BIN_CONTENT_THRESHOLD

    # Reduce the bp mask to a per-bin content fraction.
    # Exact division uses reshape for efficiency/numerical stability; otherwise
    # fall back to adaptive pooling (CPU only — avoids the GPU kernel bug).
    if L % n_bins == 0:
        bin_width = L // n_bins
        content_fraction = mask_cpu.view(B, n_bins, bin_width).mean(dim=2)  # (B, n_bins)
    else:
        import torch.nn.functional as F

        content_fraction = F.adaptive_avg_pool1d(mask_cpu.unsqueeze(1), n_bins).squeeze(1)  # (B, n_bins)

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
        Scalar loss.
    """
    if getattr(loss_fn, "needs_window_structure", False):
        return loss_fn(output, target, mask=mask)
    output_valid, target_valid = select_valid_bins(output, target, mask)
    return loss_fn(output_valid, target_valid)


def process_single_batch(
    batch: dict[str, torch.Tensor],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    target_pipeline: TargetPipeline | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process a single-species batch.

    Args:
        batch: Dict with ``"seq"`` and ``"target"`` keys.
        model: Sequence-to-function model.
        loss_fn: Loss function.
        device: Target device.
        target_pipeline: Optional target-processing pipeline applied on-device to the
            targets before cropping/loss. ``None`` (default) leaves targets unchanged.

    Returns:
        Tuple of ``(loss, output, target, mask)``.
    """
    seq = batch["seq"].to(device, non_blocking=True)  # B (batch), L (seq len)
    if seq.max() > N_INDEX:
        logger.warning(
            "Sequence tensor contains values > %d; replacing them with %d for padding.",
            N_INDEX,
            PADDING_INDEX,
        )
        seq = torch.where(seq > N_INDEX, PADDING_INDEX, seq)  # replace invalid indices with padding
    content_mask = _resolve_and_check_content_mask(batch, seq)
    target = batch["target"].to(device, non_blocking=True)  # B, bins, C
    # Transform targets on-device before cropping; masked bins are preserved and the
    # returned mask is threaded downstream so it stays consistent with the values.
    target_mask_full = batch.get("target_mask")
    target, target_mask_full = _apply_target_pipeline(target, target_mask_full, target_pipeline, device)

    # Pass the content mask only to models that consume it (length-pooling models
    # exclude fill from the GAP); others keep the unchanged single-arg call.
    if getattr(model, "consumes_content_mask", False):
        output = model(seq, content_mask=content_mask)  # B, bins, C
    else:
        output = model(seq)  # B, bins, C

    # Debug logging
    logger.debug("Output shape after model forward: %s", output.shape)
    logger.debug("Target shape before cropping: %s", target.shape)
    logger.debug(
        "Model attributes - bin_size: %s, output_bins: %s",
        getattr(model, "bin_size", "NOT FOUND"),
        getattr(model, "output_bins", "NOT FOUND"),
    )

    # Center crop target if needed FIRST
    if output.size(1) < target.size(1):
        target, target_mask_from_item = center_crop_target(
            target=target,
            mask=target_mask_full,
            output_length=output.size(1),
        )
        logger.debug("Target shape after cropping: %s", target.shape)
    else:
        target_mask_from_item = target_mask_full

    # Get bin_size from model if available, default to 128
    bin_size = getattr(model, "bin_size", 128)

    # Build the bin-level loss mask from explicit target_mask when available.
    # When absent (legacy or unpadded batches), derive it from content_mask.
    # IMPORTANT: for models whose input window is wider than the scored target
    # window (e.g. Enformer 196 kbp input / 114 kbp target, Borzoi 524 kbp / 197 kbp),
    # pooling the full-input content_mask to target bins produces incorrect results
    # because the outer-input padding falls outside the target window.  Always crop
    # content_mask to the central output_bins * bin_size region before pooling.
    if target_mask_from_item is not None:
        target_mask_t = target_mask_from_item.to(device, non_blocking=True).bool()
        # Expand to (B, output_bins, C)
        mask = target_mask_t.unsqueeze(-1).expand(output.size(0), output.size(1), output.size(2))
    else:
        output_coverage = output.size(1) * bin_size
        seq_len = content_mask.size(1)
        if seq_len > output_coverage:
            # Crop to the central output_coverage bases; matches the model's scored region.
            cm_start = (seq_len - output_coverage) // 2
            content_mask_for_target = content_mask[:, cm_start : cm_start + output_coverage]
        else:
            content_mask_for_target = content_mask
        mask = bin_mask_from_content_mask(content_mask_for_target, output.size(1), output.size(2), bin_size)
    logger.debug(
        "Mask shape: %s, created with n_bins=%s, n_channels=%s, bin_size=%s",
        mask.shape,
        output.size(1),
        output.size(2),
        bin_size,
    )

    # Apply mask to exclude padded regions from loss, preserving the track
    # axis so profile losses (CosineMSELogLoss) can compare across cell types.
    # .contiguous() is required: expand() produces a non-contiguous tensor and
    # boolean indexing on non-contiguous CUDA tensors causes illegal memory access under DDP
    mask = mask.bool().contiguous()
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
    target_pipelines: Mapping[str, TargetPipeline] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Process a multi-species batch.

    Args:
        batch_dict: Dict mapping species to batch dicts.
        model: Sequence-to-function model.
        loss_fn: Loss function.
        device: Target device.
        species_list: Species to process.
        target_pipelines: Optional per-species target-processing pipelines applied
            on-device before cropping/loss. Species absent from the mapping (or a
            ``None`` mapping) leave their targets unchanged.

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
        seq = batch["seq"].to(device, non_blocking=True)
        if seq.max() > N_INDEX:
            logger.warning(
                "Sequence tensor contains values > %d; replacing them with %d for padding.",
                N_INDEX,
                PADDING_INDEX,
            )
            seq = torch.where(seq > N_INDEX, PADDING_INDEX, seq)  # Replace invalid indices with padding
        content_mask = _resolve_and_check_content_mask(batch, seq)
        target = batch["target"].to(device, non_blocking=True)
        # Transform this species' targets on-device before cropping (see process_single_batch).
        species_pipeline = target_pipelines.get(species) if target_pipelines is not None else None
        target_mask_full = batch.get("target_mask")
        target, target_mask_full = _apply_target_pipeline(target, target_mask_full, species_pipeline, device)

        # Pass the content mask only to models that consume it (see process_single_batch).
        if getattr(model, "consumes_content_mask", False):
            output = model(seq, content_mask=content_mask)[species]
        else:
            output = model(seq)[species]

        # Center crop target if needed FIRST
        if output.size(1) < target.size(1):
            target, target_mask_from_item = center_crop_target(
                target=target, mask=target_mask_full, output_length=output.size(1)
            )
        else:
            target_mask_from_item = target_mask_full

        # Get bin_size from model if available, default to 128
        bin_size = getattr(model, "bin_size", 128)

        # Build the bin-level loss mask; prefer explicit target_mask, else derive
        # from content_mask cropped to the central output region (see process_single_batch).
        if target_mask_from_item is not None:
            target_mask_t = target_mask_from_item.to(device, non_blocking=True).bool()
            mask = target_mask_t.unsqueeze(-1).expand(output.size(0), output.size(1), output.size(2))
        else:
            output_coverage = output.size(1) * bin_size
            seq_len = content_mask.size(1)
            if seq_len > output_coverage:
                cm_start = (seq_len - output_coverage) // 2
                content_mask_for_target = content_mask[:, cm_start : cm_start + output_coverage]
            else:
                content_mask_for_target = content_mask
            mask = bin_mask_from_content_mask(content_mask_for_target, output.size(1), output.size(2), bin_size)

        # Apply mask to exclude padded regions from loss, preserving the track
        # axis so profile losses (CosineMSELogLoss) can compare across cell types.
        # .contiguous() is required: expand() produces a non-contiguous tensor and
        # boolean indexing on non-contiguous CUDA tensors causes illegal memory access under DDP
        mask = mask.bool().contiguous()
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
    target_pipeline: TargetPipeline | None = None,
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
        target_pipeline: Optional target-processing pipeline applied on-device to the
            targets before the loss/prediction forward. ``None`` (default) leaves targets
            unchanged. Applied before the internal loss so both loss and metrics see the
            transformed target space.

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
    # Transform targets on-device before the loss forward, preserving masked bins.
    target, _ = _apply_target_pipeline(target, batch.get("target_mask"), target_pipeline, device)

    # Convert to one-hot encoding using the project's canonical encoding
    seq_one_hot = indices_to_onehot(seq)  # (B, L, 4)

    # HeadAdapterWrapper returns loss when target is provided
    loss = model(seq_one_hot, target=target)

    # Ensure scalar loss
    if isinstance(loss, torch.Tensor) and loss.dim() > 0:
        loss = loss.mean()

    # Get predictions for metrics (forward without target)
    with torch.no_grad():
        output = model(seq_one_hot, target=None)

    # Center crop target if needed
    if output.size(1) < target.size(1):
        target, _ = center_crop_target(target, None, output.size(1))

    # Create bin-level mask from the resolved content mask
    # Note: HeadAdapterWrapper uses standard Enformer bin_size=128
    mask = bin_mask_from_content_mask(content_mask, output.size(1), output.size(2), bin_size=128)

    return loss, output, target, mask
