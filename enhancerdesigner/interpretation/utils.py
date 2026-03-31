"""Shared utilities for the interpretation module."""

from collections.abc import Iterator

import torch
from tqdm import tqdm

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


def _batch_iterator(
    total: int,
    batch_size: int,
    desc: str | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield (start, end) batch indices for processing data in chunks.

    Parameters
    ----------
    total
        Total number of items to batch.
    batch_size
        Maximum batch size.
    desc
        Optional description for progress bar. If provided, wraps iterator in tqdm.

    Yields
    ------
    Tuples of (start_index, end_index) for each batch.
    """
    n_batches = (total + batch_size - 1) // batch_size
    iterator = range(0, total, batch_size)
    if desc:
        iterator = tqdm(iterator, total=n_batches, desc=desc, unit="batch")
    for start in iterator:
        yield start, min(start + batch_size, total)


def _batched_forward_with_device_transfer(
    sequences: torch.Tensor,
    model: BaseModel,
    species: str | None,
    batch_size: int,
    model_device: torch.device,
    desc: str | None = None,
) -> Iterator[torch.Tensor]:
    """Batch sequences, transfer to device, one-hot encode, and yield forward outputs.

    This handles the common pattern of:
    1. Batching integer-encoded sequences (kept on CPU to avoid OOM)
    2. Transferring each batch to model device
    3. One-hot encoding
    4. Running forward pass
    5. Yielding the output

    Parameters
    ----------
    sequences
        Integer-encoded sequences ``(N, L)`` on CPU.
    model
        Model to run forward on.
    species
        Species head for multi-species models.
    batch_size
        Batch size for processing.
    model_device
        Device where model resides.
    desc
        Optional progress bar description.

    Yields
    ------
    Output tensors from model forward pass, one per batch.
    """
    for start, end in _batch_iterator(sequences.shape[0], batch_size, desc):
        batch = prepare_onehot(sequences[start:end].to(model_device), model).detach()
        with torch.no_grad():
            yield model.forward_onehot(batch, species=species)


def prepare_onehot(
    x: BaseSequenceData | torch.Tensor,
    model: BaseModel,
) -> torch.Tensor:
    """Convert sequences to one-hot and pad to model input length.

    When *x* is a :class:`~enhancerdesigner.data.base.BaseSequenceData`
    the conversion is delegated to
    :meth:`~enhancerdesigner.data.base.BaseSequenceData.prepare_onehot`.
    Raw integer-encoded tensors ``(B, L)`` are still accepted for
    backward compatibility.

    Parameters
    ----------
    x
        A :class:`BaseSequenceData` instance **or** an integer-encoded
        tensor ``(B, L)`` with values in ``{0..4, -1}``.
    model
        Model whose ``input_length`` and ``bin_size`` determine padding.

    Returns
    -------
    One-hot tensor ``(B, input_length, 4)`` channels-last, with
    ``requires_grad`` set to ``True``.

    Raises
    ------
    ValueError
        If sequence length exceeds model input length.
    """
    if isinstance(x, BaseSequenceData):
        return x.prepare_onehot(model)

    # --- raw tensor path (backward compatibility) ---
    if x.dim() != 2:
        raise ValueError(f"Expected integer-encoded (B, L) input, got shape {x.shape}")

    device = next(model.parameters()).device
    seq_len = x.shape[1]
    onehot = indices_to_onehot(x)  # (B, L, 4)

    if seq_len == model.input_length:
        return onehot.float().to(device).requires_grad_(True)

    if seq_len > model.input_length:
        raise ValueError(f"Sequence length {seq_len} exceeds model input length {model.input_length}")

    from enhancerdesigner.utils.sequence_utils import calculate_padding, pad_sequence

    _, left_pad, right_pad = calculate_padding(seq_len, model.input_length, model.bin_size, align_to_bins=True)
    padded = pad_sequence(onehot, left_pad, right_pad, mode="N")  # (B, input_length, 4)
    return padded.float().to(device).requires_grad_(True)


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

    for start, end in _batch_iterator(inputs.shape[0], batch_size):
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

    for start, end in _batch_iterator(inputs.shape[0], batch_size):
        chunk = inputs[start:end]
        out = model.forward_onehot(chunk, species=species)
        for tidx in target_indices:
            pred = reduce_output(out, tidx, reduce_bins)
            all_preds[tidx].append(pred.detach())

    return {tidx: torch.cat(preds, dim=0) for tidx, preds in all_preds.items()}
