"""Shared utilities for the interpretation module.

Per-sequence batching and one-hot/device handling live on
[`BaseSequenceData`][regrex.data.inputs.base.BaseSequenceData].  This module
keeps only helpers that operate on pre-built tensors (model output
reductions and integrated-gradients baselines).
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot
from regrex.utils.sequence_shuffle import (
    GAP_HANDLING_MODES,
    GapHandling,
    dinucleotide_shuffle,
    mononucleotide_shuffle,
    unchanged_fraction,
)

logger = setup_logger(__name__)


@contextmanager
def eval_mode(model: torch.nn.Module) -> Iterator[None]:
    """Run the block with *model* in `eval` mode and put every module's mode back afterwards.

    Interpretation needs `training=False` (BatchNorm / Dropout behaviour) but must not
    mutate caller state. Modes are restored per module rather than by `model.train()` on
    the root: a partially frozen model keeps its frozen BatchNorm and Dropout in eval (see
    `regrex.training.freezing.set_train_modes()`), and a root `train()` would flip
    them. The restore also undoes mode changes made inside the block, such as a library's
    own `eval()` or `train()` on the model.
    """
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, was_training in modes:
            module.training = was_training


def reduce_output(
    output: torch.Tensor,
    target_idx: int | None,
    reduce_bins: str = "sum",
) -> torch.Tensor:
    """Reduce model output to a scalar suitable for backprop.

    Parameters
    ----------
    output
        Model output `(B, output_bins, num_tracks)`.
    target_idx
        Track index to select. `None` sums across all tracks.
    reduce_bins
        How to reduce across output bins: `"sum"` or `"mean"`.

    Returns
    -------
    Scalar tensor per sample `(B,)`.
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

#: Warn when more than this fraction of scored positions equals the input in every shuffled
#: baseline. A diverse sequence leaves about a quarter of positions unchanged after a single
#: shuffle and almost none across 25, so a majority unchanged marks references that hold
#: most scored positions at the input: low-complexity sequence, or runs fragmented by N,
#: padding or masked bases into stretches a segment dinucleotide shuffle cannot move.
BASELINE_UNCHANGED_WARNING_FRACTION = 0.5


def concrete_base_mask(integer_encoded: torch.Tensor) -> torch.Tensor:
    """Return `True` where the canonical integer encoding holds A, C, G or T.

    N and padding are `False`: attribution methods hold them fixed and score them zero.
    """
    return (integer_encoded >= 0) & (integer_encoded < NUM_BASES)


def scored_positions(integer_encoded: torch.Tensor, content_mask: torch.Tensor) -> torch.Tensor:
    """Positions attribution scores and perturbs: A/C/G/T bases that are content.

    N bases and fill (`content_mask == False`, whatever value it holds) are held fixed.
    """
    return concrete_base_mask(integer_encoded) & content_mask.to(integer_encoded.device)


def make_baselines(
    integer_encoded: torch.Tensor,
    baseline_type: str,
    num_baselines: int = 25,
    seed: int = 42,
    scored: torch.Tensor | None = None,
    *,
    gap_handling: GapHandling = "segment",
) -> torch.Tensor:
    """Build integrated-gradients baselines for one sequence, holding N and padding fixed.

    Parameters
    ----------
    integer_encoded
        One integer-encoded sequence `(L,)`.
    baseline_type
        `"zeros"` sets every scored position to the all-zero row (one baseline);
        `"shuffle"` permutes the scored bases (`mononucleotide_shuffle()`);
        `"dinucleotide_shuffle"` shuffles them keeping adjacent-pair counts
        (`dinucleotide_shuffle()`).
    num_baselines
        Number of shuffled baselines; `"zeros"` always returns one.
    seed
        Non-negative seed for the shuffles; together with the sequence and *scored*, it
        fixes the baselines.
    scored
        Boolean `(L,)` positions to perturb, from `scored_positions()`; defaults to
        the A/C/G/T positions. Every other position keeps the input's one-hot row.
    gap_handling
        How unscored positions split a shuffle. `"segment"` (default) shuffles each
        contiguous scored run on its own, so a dinucleotide shuffle keeps every run's end
        bases and every adjacent pair of the sequence; runs of up to three bases cannot
        change. `"join"` shuffles the scored bases read in order as one sequence and
        writes them back, so pairs across unscored positions may change. Ignored for
        `"zeros"`.

    Returns
    -------
    One-hot baselines `(R, L, 4)`, `float32`, on the input's device. Unscored positions
    equal the input's one-hot rows exactly, so they never move along the path. Baselines
    may repeat or equal the input. When more than
    `BASELINE_UNCHANGED_WARNING_FRACTION` of scored positions equal the input in every
    shuffled baseline, a warning reports the observed fraction.
    """
    if integer_encoded.ndim != 1:
        msg = f"make_baselines takes one sequence (L,), got shape {tuple(integer_encoded.shape)}"
        logger.error(msg)
        raise ValueError(msg)
    if baseline_type not in BASELINE_TYPES:
        msg = f"Unknown baseline type {baseline_type!r}; choose from {BASELINE_TYPES}."
        logger.error(msg)
        raise ValueError(msg)
    if gap_handling not in GAP_HANDLING_MODES:
        msg = f"Unknown gap_handling {gap_handling!r}; choose from {GAP_HANDLING_MODES}."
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

    shuffle = dinucleotide_shuffle if baseline_type == "dinucleotide_shuffle" else mononucleotide_shuffle
    original = integer_encoded.unsqueeze(0)
    mask = concrete.unsqueeze(0)
    references = shuffle(original, num_baselines, seed=seed, shuffle_mask=mask, gap_handling=gap_handling)
    fraction = float(unchanged_fraction(original, references, mask)[0])
    if fraction > BASELINE_UNCHANGED_WARNING_FRACTION:
        logger.warning(
            f"{fraction:.0%} of the {int(mask.sum())} scored positions equal the input in all "
            f"{num_baselines} {baseline_type} baselines (gap_handling={gap_handling!r}; warning "
            f"above {BASELINE_UNCHANGED_WARNING_FRACTION:.0%}). Integrated gradients attributes "
            "little to those positions; low-complexity or gap-fragmented sequences cause this."
        )
    return indices_to_onehot(references[0]).float()
