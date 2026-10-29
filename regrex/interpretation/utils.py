"""Shared utilities for the interpretation module.

Per-sequence batching and one-hot/device handling now live on
:class:`~regrex.data.inputs.base.BaseSequenceData`.  This module
keeps only helpers that operate on pre-built tensors (model output
reductions, baseline construction, batched forward/backward over
already-materialised tensors).
"""

from contextlib import contextmanager

import torch

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@contextmanager
def eval_mode(model: torch.nn.Module):
    """Temporarily switch *model* to ``eval`` mode and restore on exit.

    All interpretation methods need ``training=False`` (BatchNorm / Dropout
    behaviour) but should not silently mutate caller state.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train()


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
        msg = f"Unknown reduce_bins mode: {reduce_bins!r}"
        logger.error(msg)
        raise ValueError(msg)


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
    Baselines of shape ``(B, n_baselines, L, 4)`` where n_baselines is 1 for
    zeros or ``num_samples`` for random.
    """
    if baseline_type == "zeros":
        return torch.zeros_like(x_onehot).unsqueeze(1)  # (B, 1, L, 4)

    if baseline_type == "random":
        B, L, num_bases = x_onehot.shape
        baselines = torch.zeros(B, num_samples, L, num_bases, dtype=x_onehot.dtype, device=x_onehot.device)
        gen = torch.Generator(device=x_onehot.device)
        if seed is not None:
            gen.manual_seed(seed)
        for b in range(B):
            for s in range(num_samples):
                perm = torch.randperm(L, device=x_onehot.device, generator=gen)
                baselines[b, s] = x_onehot[b, perm]
        return baselines

    msg = f"Unknown baseline_type {baseline_type!r}. Must be 'zeros' or 'random'."
    logger.error(msg)
    raise ValueError(msg)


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

    n = inputs.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = inputs[start:end].detach().clone().requires_grad_(True)
        out = model.forward_onehot(chunk, species=species)
        scalar = reduce_output(out, tidx, reduce_bins)
        (grad,) = torch.autograd.grad(scalar.sum(), chunk)
        all_grads.append(grad.detach())

    return torch.cat(all_grads, dim=0)
