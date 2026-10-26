"""Shared utilities for the interpretation module.

Per-sequence batching and one-hot/device handling now live on
:class:`~regrex.data.base.BaseSequenceData`.  This module
keeps only helpers that operate on pre-built tensors (model output
reductions and integrated-gradients references).
"""

from contextlib import contextmanager

import torch

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot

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


REFERENCE_TYPES = ("zeros", "shuffle", "dinucleotide_shuffle")


def concrete_base_mask(integer_encoded: torch.Tensor) -> torch.Tensor:
    """Return ``True`` where the canonical integer encoding holds A, C, G or T.

    N and padding are ``False``: attribution methods hold them fixed and score them zero.
    """
    return (integer_encoded >= 0) & (integer_encoded < NUM_BASES)


def make_references(
    integer_encoded: torch.Tensor,
    reference_type: str,
    num_references: int = 25,
    seed: int = 42,
) -> torch.Tensor:
    """Build integrated-gradients references for one sequence, holding N and padding fixed.

    Parameters
    ----------
    integer_encoded
        One integer-encoded sequence ``(L,)``.
    reference_type
        ``"zeros"`` sets every A/C/G/T position to the all-zero row (one reference);
        ``"shuffle"`` permutes the A/C/G/T bases among A/C/G/T positions;
        ``"dinucleotide_shuffle"`` dinucleotide-shuffles the A/C/G/T bases read in order,
        skipping N and padding, and writes them back to those positions.
    num_references
        Number of shuffled references; ``"zeros"`` always returns one.
    seed
        RNG seed for the shuffles.

    Returns
    -------
    One-hot references ``(R, L, 4)``, ``float32``, on the input's device. N and padding
    positions equal the input's one-hot rows exactly, so they never move along the path.
    """
    if integer_encoded.ndim != 1:
        msg = f"make_references takes one sequence (L,), got shape {tuple(integer_encoded.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if reference_type not in REFERENCE_TYPES:
        msg = f"Unknown reference type {reference_type!r}; choose from {REFERENCE_TYPES}."
        logger.error(msg)
        raise ValueError(msg)
    if num_references < 1:
        msg = f"num_references must be positive, got {num_references}"
        logger.error(msg)
        raise ValueError(msg)

    concrete = concrete_base_mask(integer_encoded)
    if reference_type == "zeros":
        reference = indices_to_onehot(integer_encoded).float()
        reference[concrete] = 0.0
        return reference.unsqueeze(0)

    positions = concrete.nonzero().squeeze(1)
    bases = integer_encoded[positions].cpu()
    references = integer_encoded.cpu().repeat(num_references, 1)  # (R, L)
    if reference_type == "shuffle":
        generator = torch.Generator().manual_seed(seed)
        shuffled = torch.stack([bases[torch.randperm(len(bases), generator=generator)] for _ in range(num_references)])
    elif len(bases) < 3:
        # Too few bases to form a dinucleotide path; the shuffle is the identity.
        shuffled = bases.repeat(num_references, 1)
    else:
        from tangermeme.ersatz import dinucleotide_shuffle

        onehot = indices_to_onehot(bases).float().T.unsqueeze(0)  # (1, 4, K)
        shuffled = dinucleotide_shuffle(onehot, n=num_references, random_state=seed)[0].argmax(dim=1)  # (R, K)
    references[:, positions.cpu()] = shuffled
    return indices_to_onehot(references.to(integer_encoded.device)).float()
