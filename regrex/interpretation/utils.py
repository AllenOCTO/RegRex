"""Shared utilities for the interpretation module.

Per-sequence batching and one-hot/device handling now live on
:class:`~regrex.data.inputs.base.BaseSequenceData`.  This module
keeps only helpers that operate on pre-built tensors (model output
reductions and integrated-gradients baselines).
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


BASELINE_TYPES = ("zeros", "shuffle", "dinucleotide_shuffle")


def concrete_base_mask(integer_encoded: torch.Tensor) -> torch.Tensor:
    """Return ``True`` where the canonical integer encoding holds A, C, G or T.

    N and padding are ``False``: attribution methods hold them fixed and score them zero.
    """
    return (integer_encoded >= 0) & (integer_encoded < NUM_BASES)


def scored_positions(integer_encoded: torch.Tensor, content_mask: torch.Tensor) -> torch.Tensor:
    """Positions attribution scores and perturbs: A/C/G/T bases that are content.

    N bases and fill (``content_mask == False``, whatever value it holds) are held fixed.
    """
    return concrete_base_mask(integer_encoded) & content_mask.to(integer_encoded.device)


def make_baselines(
    integer_encoded: torch.Tensor,
    baseline_type: str,
    num_baselines: int = 25,
    seed: int = 42,
    scored: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build integrated-gradients baselines for one sequence, holding N and padding fixed.

    Parameters
    ----------
    integer_encoded
        One integer-encoded sequence ``(L,)``.
    baseline_type
        ``"zeros"`` sets every A/C/G/T position to the all-zero row (one baseline);
        ``"shuffle"`` permutes the A/C/G/T bases among A/C/G/T positions;
        ``"dinucleotide_shuffle"`` dinucleotide-shuffles the A/C/G/T bases read in order,
        skipping N and padding, and writes them back to those positions.
    num_baselines
        Number of shuffled baselines; ``"zeros"`` always returns one.
    seed
        RNG seed for the shuffles.
    scored
        Boolean ``(L,)`` positions to perturb, from :func:`scored_positions`; defaults to
        the A/C/G/T positions. Every other position keeps the input's one-hot row.

    Returns
    -------
    One-hot baselines ``(R, L, 4)``, ``float32``, on the input's device. N and padding
    positions equal the input's one-hot rows exactly, so they never move along the path.
    """
    if integer_encoded.ndim != 1:
        msg = f"make_baselines takes one sequence (L,), got shape {tuple(integer_encoded.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if baseline_type not in BASELINE_TYPES:
        msg = f"Unknown baseline type {baseline_type!r}; choose from {BASELINE_TYPES}."
        logger.error(msg)
        raise ValueError(msg)
    if num_baselines < 1:
        msg = f"num_baselines must be positive, got {num_baselines}"
        logger.error(msg)
        raise ValueError(msg)

    concrete = concrete_base_mask(integer_encoded) if scored is None else scored.to(integer_encoded.device)
    if baseline_type == "zeros":
        reference = indices_to_onehot(integer_encoded).float()
        reference[concrete] = 0.0
        return reference.unsqueeze(0)

    positions = concrete.nonzero().squeeze(1)
    bases = integer_encoded[positions].cpu()
    references = integer_encoded.cpu().repeat(num_baselines, 1)  # (R, L)
    if baseline_type == "shuffle":
        generator = torch.Generator().manual_seed(seed)
        shuffled = torch.stack([bases[torch.randperm(len(bases), generator=generator)] for _ in range(num_baselines)])
    elif len(bases) < 3:
        # Too few bases to form a dinucleotide path; the shuffle is the identity.
        shuffled = bases.repeat(num_baselines, 1)
    else:
        from tangermeme.ersatz import dinucleotide_shuffle

        onehot = indices_to_onehot(bases).float().T.unsqueeze(0)  # (1, 4, K)
        try:
            references_onehot = dinucleotide_shuffle(onehot, n=num_baselines, random_state=seed)[0]
        except ValueError as error:
            if not str(error).startswith("All dinucleotide shuffles yield identical sequences"):
                raise
            # Diversity is not required for IG. Request independent single draws to avoid
            # tangermeme's ensemble-diversity check without replacing valid references
            # with the input (identical draws need not equal the original sequence).
            references_onehot = torch.cat(
                [dinucleotide_shuffle(onehot, n=1, random_state=seed + i)[0] for i in range(num_baselines)]
            )
        shuffled = references_onehot.argmax(dim=1)  # (R, K)
    references[:, positions.cpu()] = shuffled
    return indices_to_onehot(references.to(integer_encoded.device)).float()
