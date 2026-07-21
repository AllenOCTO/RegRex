"""
Training utilities for batch processing and logging.
"""

import torch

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
        mask: Optional mask tensor ``(B, L, C)``.
        output_length: Desired temporal length after cropping.

    Returns:
        Tuple of (cropped_target, cropped_mask). Mask is ``None`` if input mask was ``None``.
    """
    target_center = target.size(1) // 2
    start = target_center - output_length // 2
    end = start + output_length

    if mask is not None:
        return target[:, start:end, :], mask[:, start:end, :]
    else:
        return target[:, start:end, :], None


def create_bin_mask_from_sequence(seq: torch.Tensor, n_bins: int, n_channels: int, bin_size: int = 128) -> torch.Tensor:
    """
    Create a bin-level mask from sequence-level padding.

    This function handles variable bin sizes, including base-pair resolution (bin_size=1).
    For binned models, it pools the sequence mask to bin level. For bp-resolution models,
    it returns a per-base mask directly.

    Args:
        seq: Sequence tensor [B, L] with -1 for padding
        n_bins: Number of bins in the target
        n_channels: Number of channels in the target
        bin_size: Number of base pairs per bin (default: 128)

    Returns:
        Mask tensor [B, n_bins, n_channels] where 1=valid, 0=padded
    """
    device = seq.device
    B, L = seq.shape

    # Compute the mask on CPU to avoid a PyTorch GPU kernel bug where
    # F.adaptive_avg_pool1d crashes with cudaErrorIllegalAddress when
    # seq_length % n_bins != 0.  The mask is small so the CPU→GPU transfer is cheap.
    seq_cpu = seq.cpu()

    # Create sequence-level mask [B, L]
    seq_mask = (seq_cpu != PADDING_INDEX).float()

    # Fast path for base-pair resolution models where bins == bases
    if bin_size == 1 and L == n_bins:
        bin_mask = seq_mask.unsqueeze(-1).expand(B, n_bins, n_channels)
        return bin_mask.to(device)

    # Pool mask to bin level
    # When L is exactly divisible by n_bins, use reshape for efficiency and numerical stability
    # Otherwise, fall back to adaptive pooling
    if L % n_bins == 0:
        # Exact division: reshape and take mean
        bin_width = L // n_bins
        # Reshape [B, L] -> [B, n_bins, bin_width] and take mean over bin_width
        seq_mask_reshaped = seq_mask.view(B, n_bins, bin_width)
        # Bin is valid if all positions in it are valid (to be conservative)
        bin_mask = (seq_mask_reshaped.mean(dim=2) > 0.99).float()  # [B, n_bins]
    else:
        # Non-exact division: use adaptive pooling (CPU only — avoids GPU kernel bug)
        import torch.nn.functional as F

        # Reshape to [B, 1, L] for adaptive pooling
        seq_mask_pooled = F.adaptive_avg_pool1d(seq_mask.unsqueeze(1), n_bins)  # [B, 1, n_bins]
        # Bin is valid if all positions in it are valid (to be conservative)
        bin_mask = (seq_mask_pooled.squeeze(1) > 0.99).float()  # [B, n_bins]

    # Expand to [B, n_bins, n_channels] and move to original device
    bin_mask = bin_mask.unsqueeze(-1).expand(B, n_bins, n_channels)

    return bin_mask.to(device)


def select_valid_bins(
    output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select valid bins for the loss, **preserving the track (C) axis**.

    A bin is kept if all its tracks are valid (``mask.all(dim=-1)``), yielding
    ``[N_valid_bins, C]`` tensors. Keeping the trailing ``C`` axis is required
    by profile losses such as :class:`CosineMSELogLoss`, whose cosine term
    operates across cell types (``dim=-1``); flattening with ``output[mask]``
    would collapse ``C`` and make that term degenerate.

    For element-wise losses (Poisson, MSE, ...) the result is numerically
    identical to the flattened form: their ``mean``/``sum`` reduction is over
    all elements regardless of shape, and the bin mask is uniform across the
    track axis (see :func:`create_bin_mask_from_sequence`), so ``all`` and
    ``any`` select the same bins.

    Args:
        output: Predictions ``[B, L, C]``.
        target: Targets ``[B, L, C]``.
        mask: Boolean validity mask ``[B, L, C]``.

    Returns:
        Tuple of ``(output_valid, target_valid)``, each ``[N_valid_bins, C]``.
    """
    valid = mask.all(dim=-1)  # [B, L]; == any() under the channel-uniform mask
    return output[valid], target[valid]


def compute_masked_loss(
    loss_fn: torch.nn.Module, output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Apply the mask and compute the loss, dispatching on the loss's structure needs.

    Structure-aware losses (``loss_fn.needs_window_structure``) require the intact
    ``[B, L, C]`` window to reduce over positions per sample; they receive the
    unflattened tensors plus the mask. Element-wise losses take the existing
    flattened ``[N_valid_bins, C]`` fast path, which is numerically identical for
    them (see :func:`select_valid_bins`).

    Args:
        loss_fn: Loss function.
        output: Predictions ``[B, L, C]``.
        target: Targets ``[B, L, C]``.
        mask: Boolean validity mask ``[B, L, C]``.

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
        target = center_crop_target(target=target, mask=None, output_length=output.size(1))[0]
        logger.debug("Target shape after cropping: %s", target.shape)

    # Get bin_size from model if available, default to 128
    bin_size = getattr(model, "bin_size", 128)

    # Create bin-level mask from sequence padding (now with correct output size)
    mask = create_bin_mask_from_sequence(seq, output.size(1), output.size(2), bin_size)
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

        # Pass the content mask only to models that consume it (see process_single_batch).
        if getattr(model, "consumes_content_mask", False):
            output = model(seq, content_mask=content_mask)[species]
        else:
            output = model(seq)[species]

        # Center crop target if needed FIRST
        if output.size(1) < target.size(1):
            target, _ = center_crop_target(target=target, mask=None, output_length=output.size(1))

        # Get bin_size from model if available, default to 128
        bin_size = getattr(model, "bin_size", 128)

        # Create bin-level mask from sequence padding (now with correct output size)
        mask = create_bin_mask_from_sequence(seq, output.size(1), output.size(2), bin_size)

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

    seq = batch["seq"].to(device, non_blocking=True)  # [B, L] integer encoded
    if seq.max() > N_INDEX:
        logger.warning(
            "Sequence tensor contains values > %d; replacing them with %d for padding.",
            N_INDEX,
            PADDING_INDEX,
        )
        seq = torch.where(seq > N_INDEX, PADDING_INDEX, seq)
    # Validate the content mask end-to-end. Finetune models (HeadAdapterWrapper over
    # Enformer/Borzoi) are binned, not GAP models, so they do not consume it.
    _resolve_and_check_content_mask(batch, seq)

    target = batch["target"].to(device, non_blocking=True)  # [B, bins, C]

    # Convert to one-hot encoding using the project's canonical encoding
    seq_one_hot = indices_to_onehot(seq)  # [B, L, 4]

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

    # Create bin-level mask from sequence padding
    # Note: HeadAdapterWrapper uses standard Enformer bin_size=128
    mask = create_bin_mask_from_sequence(seq, output.size(1), output.size(2), bin_size=128)

    return loss, output, target, mask
