"""Shared utilities for the interpretation module."""

from typing import Literal

import torch

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


def prepare_onehot(
    x: torch.Tensor,
    model: BaseModel,
    padding_mode: Literal["random", "N"] = "N",
) -> torch.Tensor:
    """Convert integer-encoded sequences to one-hot and pad to model input length.

    Parameters
    ----------
    x
        Integer-encoded sequences ``(B, L)`` with values in ``{0..4, -1}``.
    model
        Model whose ``input_length`` and ``bin_size`` determine padding.
    padding_mode
        How to pad sequences shorter than the model input length. Accepted values
        are ``"random"`` and ``"N"``. Passed to :func:`pad_sequence`. See its
        documentation for details.

    Returns
    -------
    One-hot tensor ``(B, input_length, 4)`` channels-last, with
    ``requires_grad`` set to ``True``.

    Raises
    ------
    ValueError
        If sequence length exceeds model input length.
    """
    if x.dim() != 2:
        raise ValueError(f"Expected integer-encoded (B, L) input, got shape {x.shape}")

    seq_len = x.shape[1]
    onehot = indices_to_onehot(x)  # (B, L, 4)

    if seq_len == model.input_length:
        return onehot.float().requires_grad_(True)

    if seq_len > model.input_length:
        raise ValueError(f"Sequence length {seq_len} exceeds model input length {model.input_length}")

    # Pad to model input length using the same logic as predict_on_design
    from enhancerdesigner.utils.sequence_utils import calculate_padding, pad_sequence

    _, left_pad, right_pad = calculate_padding(seq_len, model.input_length, model.bin_size, align_to_bins=True)
    padded = pad_sequence(onehot, left_pad, right_pad, mode=padding_mode)  # (B, input_length, 4)
    return padded.float().requires_grad_(True)


def reduce_output(
    output: torch.Tensor,
    target_idx: int | None,
    reduce_bins: str = "sum",
) -> torch.Tensor:
    """Reduce model output to a scalar suitable for backprop.

    Parameters
    ----------
    output
        Model output ``(B, output_bins, num_tracks)``.
    target_idx
        Track index to select. ``None`` sums across all tracks.
    reduce_bins
        How to reduce across output bins: ``"sum"`` or ``"mean"``.

    Returns
    -------
    Scalar tensor per sample ``(B,)``.
    """
    # Select target track(s)
    if target_idx is not None:
        out = output[:, :, target_idx]  # (B, output_bins)
    else:
        out = output.sum(dim=-1)  # (B, output_bins)

    # Reduce across bins
    if reduce_bins == "sum":
        return out.sum(dim=-1)  # (B,)
    elif reduce_bins == "mean":
        return out.mean(dim=-1)  # (B,)
    else:
        raise ValueError(f"Unknown reduce_bins mode: {reduce_bins!r}")


def make_baselines(
    x_onehot: torch.Tensor,
    baseline_type: str,
    num_samples: int = 25,
    seed: int = 42,
) -> torch.Tensor:
    """Create baseline sequences for integrated gradients.

    Parameters
    ----------
    x_onehot
        One-hot input ``(B, L, 4)``.
    baseline_type
        ``"zeros"`` for a single zero baseline, ``"random"`` for shuffled
        sequence baselines.
    num_samples
        Number of shuffled baselines (only used with ``baseline_type="random"``).
    seed
        RNG seed for reproducible shuffling.

    Returns
    -------
    Baselines of shape ``(B, S, L, 4)`` where S is 1 for zeros or
    ``num_samples`` for random.
    """
    if baseline_type == "zeros":
        return torch.zeros_like(x_onehot).unsqueeze(1)  # (B, 1, L, 4)

    if baseline_type == "random":
        B, L, D = x_onehot.shape
        baselines = torch.zeros(B, num_samples, L, D, dtype=x_onehot.dtype, device=x_onehot.device)
        gen = torch.Generator(device=x_onehot.device)
        if seed is not None:
            gen.manual_seed(seed)
        for b in range(B):
            for s in range(num_samples):
                perm = torch.randperm(L, device=x_onehot.device, generator=gen)
                baselines[b, s] = x_onehot[b, perm]
        return baselines

    raise ValueError(f"Unknown baseline_type {baseline_type!r}. Must be 'zeros' or 'random'.")


def _batched_gradients(
    inputs: torch.Tensor,
    model: BaseModel,
    tidx: int | None,
    species: str | None,
    reduce_bins: str,
    batch_size: int,
) -> torch.Tensor:
    """Compute gradients of model output w.r.t. *inputs* in batches.

    Returns a tensor with the same shape as *inputs*.
    """
    all_grads = []

    for start in range(0, inputs.shape[0], batch_size):
        end = min(start + batch_size, inputs.shape[0])
        chunk = inputs[start:end].detach().clone().requires_grad_(True)
        out = model.forward_onehot(chunk, species=species)
        scalar = reduce_output(out, tidx, reduce_bins)
        (grad,) = torch.autograd.grad(scalar.sum(), chunk)
        all_grads.append(grad.detach())

    return torch.cat(all_grads, dim=0)


def _batched_forward(
    inputs: torch.Tensor,
    model: BaseModel,
    target_indices: list[int | None],
    species: str | None,
    reduce_bins: str,
    batch_size: int,
) -> dict[int | None, torch.Tensor]:
    """Run batched forward passes and return reduced predictions per target.

    Returns a dict mapping each target index to a ``(N,)`` tensor of
    reduced scalar predictions.
    """
    all_preds: dict[int | None, list[torch.Tensor]] = {tidx: [] for tidx in target_indices}

    for start in range(0, inputs.shape[0], batch_size):
        end = min(start + batch_size, inputs.shape[0])
        chunk = inputs[start:end]
        out = model.forward_onehot(chunk, species=species)
        for tidx in target_indices:
            pred = reduce_output(out, tidx, reduce_bins)
            all_preds[tidx].append(pred.detach())

    return {tidx: torch.cat(preds, dim=0) for tidx, preds in all_preds.items()}
