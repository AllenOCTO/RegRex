"""Attribution / contribution-score methods for sequence-to-function models.

All methods accept any model implementing
:class:`~regrex.models.base.BaseModel` and a
:class:`~regrex.data.base.BaseSequenceData` instance.
Gradient-based methods use
:meth:`~regrex.models.base.BaseModel.forward_onehot` to
preserve gradient flow.

Every method returns hypothetical scores ``(N, C, L, 4)``: a score for each of the four
bases at every position. :func:`observed_scores` keeps the observed base, which is what a
sequence logo shows. Only A/C/G/T positions are scored; N and padding are held fixed and
score zero.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from regrex.data.base import BaseSequenceData
from regrex.interpretation.utils import (
    concrete_base_mask,
    eval_mode,
    make_baselines,
    reduce_output,
    scored_positions,
)
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot

logger = setup_logger(__name__)

# Median |completeness residual| / |f(x) - mean_r f(r)| above which integrated gradients
# warns that ``num_steps`` is too coarse for the model.
COMPLETENESS_WARNING_FRACTION = 0.1


# ---------------------------------------------------------------------------
# Saliency map (gradient)
# ---------------------------------------------------------------------------


def saliency_map(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    reduce_bins: str = "sum",
    bins: tuple[int, int] | None = None,
    batch_size: int = 8,
) -> torch.Tensor:
    """Compute hypothetical saliency scores: the gradient of each target w.r.t. the input.

    Multiply by the observed bases (see :func:`observed_scores`) for gradient × input.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~regrex.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    reduce_bins
        How to reduce across output bins before backprop (``"sum"`` or
        ``"mean"``).
    bins
        Optional ``(start, end)`` window of output bins to reduce, end exclusive; ``None``
        uses every bin. Use it to explain one locus of a profile model.
    batch_size
        Number of sequences per forward/backward pass.

    Returns
    -------
    Hypothetical scores on CPU, shape ``(N, C, L, 4)`` where *C* is the number of target
    classes requested; N and padding positions are zero.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    integer_encoded = x.integer_encoded
    content_mask = x.content_mask
    scores = torch.zeros(len(x), len(target_indices), model.input_length, NUM_BASES)  # CPU

    x.assert_compatible_with(model)

    with eval_mode(model):
        for start, end, batch in x.iter_onehot_batches(batch_size, desc="Saliency"):
            grad_input = batch.detach().clone().requires_grad_(True)
            mask = content_mask[start:end].to(grad_input.device)
            outputs = _target_outputs(model, grad_input, target_indices, species, reduce_bins, bins, mask)  # (B, C)
            fixed = ~scored_positions(integer_encoded[start:end], content_mask[start:end])
            for ci in range(len(target_indices)):
                (grad,) = torch.autograd.grad(
                    outputs[:, ci].sum(),
                    grad_input,
                    retain_graph=ci < len(target_indices) - 1,
                )
                # Out of place: autograd may return an expanded gradient whose positions share storage.
                scores[start:end, ci] = grad.detach().masked_fill(fixed[..., None].to(grad.device), 0.0).cpu()

    return scores


# ---------------------------------------------------------------------------
# Integrated gradients (standard & expected)
# ---------------------------------------------------------------------------


def integrated_gradients(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    baseline_type: str = "dinucleotide_shuffle",
    num_baselines: int = 25,
    num_steps: int = 25,
    reduce_bins: str = "sum",
    bins: tuple[int, int] | None = None,
    batch_size: int = 128,
    seed: int = 42,
) -> torch.Tensor:
    """Compute (expected) integrated gradients as hypothetical scores.

    Use ``baseline_type="zeros"`` for standard IG, or a shuffle (default
    ``"dinucleotide_shuffle"``) for expected IG averaged over ``num_baselines``
    baselines. Baselines come from :func:`~regrex.interpretation.utils.make_baselines`
    and hold N and padding fixed.

    For baseline *r* and path-integrated gradient *g*, the hypothetical score of base *c*
    is ``g_c - sum_d r_d * g_d``, averaged over baselines. At each A/C/G/T position the
    observed base's score (see :func:`observed_scores`) equals that position's raw
    ``sum_d (x_d - r_d) * g_d``, so observed scores sum to ``f(x) - mean_r f(r)`` up to
    the integration error. N and padding positions are zero.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~regrex.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    baseline_type
        ``"zeros"``, ``"shuffle"`` or ``"dinucleotide_shuffle"``.
    num_baselines
        Number of shuffled baselines (ignored for ``"zeros"``, which has one).
    num_steps
        Number of trapezoid intervals between baseline and input.
    reduce_bins
        How to reduce across output bins before backprop.
    bins
        Optional ``(start, end)`` window of output bins to reduce, end exclusive; ``None``
        uses every bin. Use it to explain one locus of a profile model.
    batch_size
        Maximum path points per forward/backward pass. Points from all baselines of a
        sequence share batches.
    seed
        Base seed for the shuffles; sequence *i* uses ``seed + i``.

    Returns
    -------
    Hypothetical scores on CPU, shape ``(N, C, L, 4)``.
    """
    scores, _residual = integrated_gradients_with_residual(
        model,
        x,
        target_idx=target_idx,
        species=species,
        baseline_type=baseline_type,
        num_baselines=num_baselines,
        num_steps=num_steps,
        reduce_bins=reduce_bins,
        bins=bins,
        batch_size=batch_size,
        seed=seed,
    )
    return scores


def integrated_gradients_with_residual(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    baseline_type: str = "dinucleotide_shuffle",
    num_baselines: int = 25,
    num_steps: int = 25,
    reduce_bins: str = "sum",
    bins: tuple[int, int] | None = None,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute :func:`integrated_gradients` and its completeness residual.

    Returns
    -------
    ``(scores, residual)`` on CPU. *scores* has shape ``(N, C, L, 4)``; *residual* has
    shape ``(N, C)`` and equals ``sum(observed scores) - (f(x) - mean_r f(r))``, the
    integration error in model-output units. A warning names each track whose median
    magnitude over sequences exceeds ``COMPLETENESS_WARNING_FRACTION`` of
    ``|f(x) - mean_r f(r)|``; increase ``num_steps`` then.
    """
    for name, value in (("num_steps", num_steps), ("num_baselines", num_baselines), ("batch_size", batch_size)):
        if value < 1:
            msg = f"{name} must be positive, got {value}"
            logger.error(msg)
            raise ValueError(msg)
    target_indices = _normalise_target_idx(target_idx, model, species)
    n_targets = len(target_indices)
    integer_encoded = x.integer_encoded
    content_mask = x.content_mask
    device = next(model.parameters()).device
    scores = torch.zeros(len(x), n_targets, model.input_length, NUM_BASES)  # CPU
    residual = torch.zeros(len(x), n_targets)  # CPU
    output_change = torch.zeros(len(x), n_targets)  # CPU, f(x) - mean_r f(r)

    # Trapezoid rule over num_steps intervals: endpoints weigh half.
    alphas = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    weights = torch.full((num_steps + 1,), 1.0 / num_steps, device=device)
    weights[[0, -1]] *= 0.5
    points_per_reference = num_steps + 1

    x.assert_compatible_with(model)

    with eval_mode(model):
        for start, _end, batch in x.iter_onehot_batches(1, desc="IG"):
            seq = batch.detach()  # (1, L, 4)
            mask = content_mask[start : start + 1].to(device)  # (1, L), fixed for every path point
            scored = scored_positions(integer_encoded[start].to(device), mask[0])
            references = make_baselines(
                integer_encoded[start].to(device), baseline_type, num_baselines, seed + start, scored=scored
            )  # (R, L, 4)
            n_points = len(references) * points_per_reference
            hypothetical = torch.zeros(n_targets, *seq.shape[1:], device=device)  # (C, L, 4)
            raw_total = torch.zeros(n_targets, device=device)
            input_output = torch.zeros(n_targets, device=device)
            reference_output = torch.zeros(n_targets, device=device)

            for first in range(0, n_points, batch_size):
                point = torch.arange(first, min(first + batch_size, n_points), device=device)
                reference = references[point // points_per_reference]  # (b, L, 4)
                step = point % points_per_reference
                path = (reference + alphas[step, None, None] * (seq - reference)).requires_grad_(True)
                outputs = _target_outputs(
                    model, path, target_indices, species, reduce_bins, bins, mask.expand(len(point), -1)
                )  # (b, C)
                # The path endpoints are the baselines (step 0) and the input (last step).
                reference_output += outputs[step == 0].detach().sum(dim=0)
                input_output += outputs[step == num_steps].detach().sum(dim=0)
                for ci in range(n_targets):
                    (grad,) = torch.autograd.grad(outputs[:, ci].sum(), path, retain_graph=ci < n_targets - 1)
                    weighted = grad * weights[step, None, None]
                    # The projection is linear in the gradient, so it can be applied per point.
                    hypothetical[ci] += (weighted - (weighted * reference).sum(dim=-1, keepdim=True)).sum(dim=0)
                    raw_total[ci] += (weighted * (seq - reference)).sum()

            n_references = len(references)
            hypothetical /= n_references
            hypothetical[:, ~scored] = 0.0
            scores[start] = hypothetical.cpu()
            delta = input_output / n_references - reference_output / n_references
            residual[start] = (raw_total / n_references - delta).cpu()
            output_change[start] = delta.cpu()

    _warn_if_incomplete(residual, output_change, num_steps, target_indices)
    return scores, residual


def _warn_if_incomplete(
    residual: torch.Tensor, output_change: torch.Tensor, num_steps: int, target_indices: list[int | None]
) -> None:
    """Warn for each track whose median relative completeness residual says ``num_steps`` is too coarse.

    The median is taken over sequences, separately per track, so one complete track cannot
    hide an incomplete one.
    """
    relative = residual.abs() / output_change.abs()  # (N, C)
    incomplete = []
    for ci, track in enumerate(target_indices):
        values = relative[:, ci]
        # 0/0 (no change, no error) carries no information; an error with no change is infinite.
        values = values[~torch.isnan(values)]
        if values.numel() == 0:
            continue
        median = float(values.median())
        if median > COMPLETENESS_WARNING_FRACTION:
            label = "all tracks" if track is None else f"track {track}"
            incomplete.append(f"{label}: {100 * median:.0f}%")
    if incomplete:
        logger.warning(
            "Integrated gradients scores miss part of f(x) - f(baseline) at num_steps=%d "
            "(median per track, threshold %.0f%%): %s; increase num_steps until completeness_residual is small.",
            num_steps,
            100 * COMPLETENESS_WARNING_FRACTION,
            ", ".join(incomplete),
        )


# ---------------------------------------------------------------------------
# In-silico mutagenesis (ISM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def in_silico_mutagenesis(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    reduce_bins: str = "sum",
    bins: tuple[int, int] | None = None,
    batch_size: int = 256,
    positions: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Compute in-silico mutagenesis scores.

    For each A/C/G/T position and each alternative base, measures the change in
    prediction relative to the wild-type sequence.  N and padding positions are never
    mutated.  No gradients are required.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~regrex.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    reduce_bins
        How to reduce across output bins.
    bins
        Optional ``(start, end)`` window of output bins to reduce, end exclusive; ``None``
        uses every bin. Use it to explain one locus of a profile model.
    batch_size
        Number of mutant sequences per forward pass.
    positions
        Optional ``(start, end)`` window of input positions to mutate, end exclusive;
        ``None`` mutates the whole input. Use a window for long-input models.

    Returns
    -------
    Scores on CPU, shape ``(N, C, L, 4)`` where the value at
    ``[b, c, l, d]`` is the prediction change from mutating position
    *l* to base *d*; wild-type bases, N, padding and positions outside the window are zero.
    See :func:`center_ism` for a per-position mean-centred attribution.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    L = model.input_length
    window_start, window_end = (0, L) if positions is None else positions
    if not 0 <= window_start < window_end <= L:
        msg = f"positions must satisfy 0 <= start < end <= {L}, got {positions}"
        logger.error(msg)
        raise ValueError(msg)
    integer_encoded = x.integer_encoded
    content_mask = x.content_mask
    device = next(model.parameters()).device
    scores = torch.zeros(len(x), len(target_indices), L, NUM_BASES)  # CPU
    bases = torch.eye(NUM_BASES, device=device)
    alternatives = torch.arange(1, NUM_BASES, device=device)

    x.assert_compatible_with(model)

    with eval_mode(model):
        for start, _end, batch in x.iter_onehot_batches(1, desc="ISM"):
            seq = batch.detach()  # (1, L, 4)
            wild_type = integer_encoded[start].to(device)  # (L,)
            mask = content_mask[start : start + 1].to(device)  # (1, L), the wild type's, for every mutant
            mutable = scored_positions(wild_type, mask[0])
            mutable[:window_start] = False
            mutable[window_end:] = False
            mutated = mutable.nonzero().squeeze(1)  # (P,)
            # Each mutable position gets the three non-wild-type bases.
            mut_pos = mutated.repeat_interleave(NUM_BASES - 1)  # (P*3,)
            mut_base = ((wild_type[mutated, None] + alternatives) % NUM_BASES).reshape(-1)  # (P*3,)

            wild_type_output = _target_outputs(model, seq, target_indices, species, reduce_bins, bins, mask)  # (1, C)
            deltas = torch.zeros(len(target_indices), L, NUM_BASES, device=device)  # (C, L, 4)
            # Stream mutants in chunks rather than materialising (P*3, L, 4).
            for first in range(0, len(mut_pos), batch_size):
                pos = mut_pos[first : first + batch_size]
                base = mut_base[first : first + batch_size]
                chunk = seq.expand(len(pos), -1, -1).clone()
                chunk[torch.arange(len(pos), device=device), pos] = bases[base]
                outputs = _target_outputs(
                    model, chunk, target_indices, species, reduce_bins, bins, mask.expand(len(pos), -1)
                )  # (b, C)
                deltas[:, pos, base] = (outputs - wild_type_output).T

            scores[start] = deltas.cpu()

    return scores


def center_ism(scores: torch.Tensor) -> torch.Tensor:
    """Mean-centre ISM deltas across the four bases at every position.

    The observed base then scores ``-mean`` of the four deltas (its own delta is zero), and
    differences between bases are unchanged, so ``centred[..., d] - centred[..., wt]`` is
    still the prediction change from mutating to *d*. Positions that were not mutated stay
    zero.

    Parameters
    ----------
    scores
        ISM deltas ``(N, C, L, 4)`` from :func:`in_silico_mutagenesis`.
    """
    return scores - scores.mean(dim=-1, keepdim=True)


def observed_scores(scores: torch.Tensor, integer_encoded: torch.Tensor) -> torch.Tensor:
    """Keep each position's observed-base score and zero the rest, N and padding included.

    Parameters
    ----------
    scores
        Hypothetical scores ``(N, C, L, 4)``.
    integer_encoded
        The scored sequences ``(N, L)``, on any device; the result is on ``scores``' device.
    """
    integer_encoded = integer_encoded.to(scores.device)
    observed = indices_to_onehot(integer_encoded).to(scores.dtype)
    observed[~concrete_base_mask(integer_encoded)] = 0.0
    return scores * observed[:, None]


# ---------------------------------------------------------------------------
# Method dispatch
# ---------------------------------------------------------------------------

#: Attribution methods and the options each accepts besides ``reduce_bins``, ``bins`` and ``batch_size``.
ATTRIBUTION_METHODS: dict[str, frozenset[str]] = {
    "saliency": frozenset(),
    "integrated_gradients": frozenset({"baseline_type", "num_baselines", "num_steps", "seed"}),
    "ism": frozenset({"positions"}),
}


def attribute(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None,
    method: str,
    *,
    species: str | None = None,
    **options: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run one attribution method and return hypothetical scores.

    Parameters
    ----------
    model, x, target_idx, species
        As for :func:`saliency_map`.
    method
        ``"saliency"`` (:func:`saliency_map`), ``"integrated_gradients"``
        (:func:`integrated_gradients`) or ``"ism"`` (:func:`center_ism` of
        :func:`in_silico_mutagenesis`).
    **options
        ``reduce_bins``, ``bins``, ``batch_size`` and the method's own options listed in
        :data:`ATTRIBUTION_METHODS`; any other option raises.

    Returns
    -------
    ``(scores, residual)`` on CPU: hypothetical scores ``(N, C, L, 4)`` and, for
    integrated gradients, the completeness residual ``(N, C)``; ``None`` otherwise.
    """
    if method not in ATTRIBUTION_METHODS:
        msg = f"Unknown attribution method {method!r}; choose from {sorted(ATTRIBUTION_METHODS)}."
        logger.error(msg)
        raise ValueError(msg)
    allowed = ATTRIBUTION_METHODS[method] | {"reduce_bins", "bins", "batch_size"}
    unknown = sorted(set(options) - allowed)
    if unknown:
        msg = f"Method {method!r} does not take {unknown}; its options are {sorted(allowed)}."
        logger.error(msg)
        raise ValueError(msg)
    if method == "saliency":
        return saliency_map(model, x, target_idx=target_idx, species=species, **options), None
    if method == "integrated_gradients":
        return integrated_gradients_with_residual(model, x, target_idx=target_idx, species=species, **options)
    deltas = in_silico_mutagenesis(model, x, target_idx=target_idx, species=species, **options)
    return center_ism(deltas), None


def resolve_tracks(
    model: BaseModel,
    tracks: str | int | Sequence[str | int] | None,
    species: str | None = None,
) -> tuple[list[int], list[str]]:
    """Resolve track names or indices to validated ``(indices, names)`` for *model*.

    ``None`` selects the only track of a single-track model; a model with several
    tracks needs an explicit choice, so attributions never silently sum tracks.
    """
    names = _track_names(model, species)
    if tracks is None:
        if len(names) != 1:
            msg = (
                f"Choose tracks to explain: the model has {len(names)} tracks "
                f"(first: {names[:5]}); pass names or indices as tracks=."
            )
            logger.error(msg)
            raise ValueError(msg)
        return [0], names
    requested = [tracks] if isinstance(tracks, (str, int)) else list(tracks)
    if not requested or len(set(requested)) != len(requested):
        msg = f"tracks must be non-empty and unique, got {requested}"
        logger.error(msg)
        raise ValueError(msg)
    position = {name: i for i, name in enumerate(names)}
    unknown = [track for track in requested if isinstance(track, str) and track not in position]
    if unknown:
        msg = f"Unknown track names {unknown[:5]}; the model's tracks start {names[:5]}."
        logger.error(msg)
        raise KeyError(msg)
    indices = [position[track] if isinstance(track, str) else track for track in requested]
    _normalise_target_idx(indices, model, species)  # validates integer types and ranges
    return indices, [names[index] for index in indices]


def select_tracks(model: BaseModel, query: str, species: str | None = None) -> list[int]:
    """Select track indices of *model* with a string query.

    A track name of the model selects that track, ``"all"`` selects every track, and
    any other string is a case-insensitive regular expression searched in the track
    names, for example ``"K562"`` or ``"DNASE.*K562"``.
    """
    names = _track_names(model, species)
    if query in names:
        return [names.index(query)]
    if query == "all":
        return list(range(len(names)))
    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error as error:
        msg = f"Track query {query!r} is neither a track name, 'all', nor a valid regular expression: {error}"
        logger.error(msg)
        raise ValueError(msg) from error
    indices = [index for index, name in enumerate(names) if pattern.search(name)]
    if not indices:
        msg = (
            f"Track query {query!r} matches none of the model's {len(names)} track names "
            f"(first: {names[:5]}); use 'all', a track name, or a pattern found in the names."
        )
        logger.error(msg)
        raise ValueError(msg)
    return indices


def _track_names(model: BaseModel, species: str | None) -> list[str]:
    """Return *model*'s track names, for *species* when the model has several."""
    target_names = model.target_names
    if isinstance(target_names, dict):
        if species not in target_names:
            msg = f"species must name one of the model's species {sorted(target_names)}, got {species!r}"
            logger.error(msg)
            raise ValueError(msg)
        target_names = target_names[species]
    return list(target_names)


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------


def contribution_scores(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    method: str = "integrated_gradients",
    species: str | None = None,
    output_dir: str | os.PathLike | None = None,
    all_class_names: list[str] | None = None,
    batch_size: int | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate contribution scores using the specified method.

    This is the main entry point for computing attribution scores.  It
    dispatches to the individual method functions and optionally saves
    results to disk.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~regrex.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).  An empty list computes the "combined" score across all
        tracks (equivalent to ``None``).
    method
        A key of :data:`ATTRIBUTION_METHODS`: ``"saliency"``, ``"integrated_gradients"``
        or ``"ism"``; see :func:`attribute`.
    species
        Species head for multi-species models.
    output_dir
        If provided, saves ``.npz`` files per class to this directory.
    all_class_names
        Human-readable class names for file naming when saving.
    batch_size
        Forwarded to the underlying scoring method and used when
        streaming the one-hot tensor back to CPU.  When ``None``
        (default), each scoring method uses its own default and the
        one-hot reconstruction falls back to a small batch of ``8``.
    **kwargs
        Options of *method*, forwarded to :func:`attribute` (e.g. ``num_steps``,
        ``baseline_type``).

    Returns
    -------
    ``(scores, one_hot)`` on CPU, where *scores* has shape
    ``(N, C, L, 4)`` and *one_hot* has shape ``(N, L, 4)``. *scores* are hypothetical
    (``"ism"`` returns :func:`center_ism` deltas); :func:`observed_scores` keeps the
    observed bases.
    """
    if isinstance(target_idx, list) and len(target_idx) == 0:
        target_idx = None

    if batch_size is not None:
        kwargs["batch_size"] = batch_size

    scores, _residual = attribute(model, x, target_idx, method, species=species, **kwargs)

    # Assemble one_hot on CPU by streaming batches (avoids materialising on GPU).
    # Use the caller's batch_size when supplied so memory tuning is consistent
    # between scoring and one-hot reconstruction.
    onehot_batch_size = batch_size if batch_size is not None else 8
    onehot_chunks = [batch.cpu() for _, _, batch in x.iter_onehot_batches(batch_size=onehot_batch_size)]
    one_hot = torch.cat(onehot_chunks, dim=0)

    # Save to disk — pass the already-normalised index list so _save_scores
    # does not need a model reference.
    if output_dir is not None:
        normalised = _normalise_target_idx(target_idx, model, species)
        _save_scores(scores, one_hot, normalised, output_dir, all_class_names, method)

    return scores, one_hot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _target_outputs(
    model: BaseModel,
    onehot: torch.Tensor,
    target_indices: list[int | None],
    species: str | None,
    reduce_bins: str,
    bins: tuple[int, int] | None,
    content_mask: torch.Tensor,
) -> torch.Tensor:
    """Run one forward pass and reduce it to one scalar per sample and target, ``(B, C)``.

    *content_mask* ``(B, L)`` is the explained input's mask; a model that consumes content
    masks gets it, so attribution explains the same calculation as its prediction.
    """
    if model.consumes_content_mask:
        output = model.forward_onehot(onehot, species=species, content_mask=content_mask)  # type: ignore[call-arg]
    else:
        output = model.forward_onehot(onehot, species=species)  # (B, output_bins, num_tracks)
    if bins is not None:
        first, end = bins
        if not 0 <= first < end <= output.shape[1]:
            msg = f"bins must satisfy 0 <= start < end <= {output.shape[1]} output bins, got {bins}"
            logger.error(msg)
            raise ValueError(msg)
        output = output[:, first:end]
    return torch.stack([reduce_output(output, tidx, reduce_bins) for tidx in target_indices], dim=1)


def _normalise_target_idx(
    target_idx: int | list[int] | None,
    model: BaseModel,
    species: str | None = None,
) -> list[int | None]:
    """Normalise ``target_idx`` to a list suitable for iteration.

    Validates that integer indices are within the model's track count
    for the given species.

    Parameters
    ----------
    target_idx
        Raw user-provided target index/indices.
    model
        Model to validate against.
    species
        For multi-species models, which species head is being used.
        Required for bounds checking on multi-species models.

    Raises
    ------
    TypeError
        If ``target_idx`` contains non-integer values.
    IndexError
        If any index is out of range for the model's output tracks.
    ValueError
        If ``species`` is required but not provided for a multi-species model.
    """
    if target_idx is None:
        return [None]

    indices = [target_idx] if isinstance(target_idx, int) else list(target_idx)

    # Resolve track count
    num_tracks = model.num_tracks
    if isinstance(num_tracks, dict):
        if species is None:
            raise ValueError(
                f"species must be specified for multi-species models. Available species: {sorted(num_tracks.keys())}"
            )
        if species not in num_tracks:
            raise ValueError(f"Species {species!r} not found in model. Available: {sorted(num_tracks.keys())}")
        num_tracks = num_tracks[species]

    for idx in indices:
        if not isinstance(idx, int):
            raise TypeError(f"target_idx must contain integers, got {type(idx).__name__}")
        if idx < 0 or idx >= num_tracks:
            raise IndexError(
                f"target_idx {idx} is out of range for model with "
                f"{num_tracks} output tracks (valid: 0..{num_tracks - 1})"
            )

    return indices


def _save_scores(
    scores: torch.Tensor,
    one_hot: torch.Tensor,
    target_indices: list[int | None],
    output_dir: str | os.PathLike,
    all_class_names: list[str] | None,
    method: str,
) -> None:
    """Save contribution scores and one-hot sequences as .npz files.

    Parameters
    ----------
    target_indices
        Already-normalised list of track indices (from ``_normalise_target_idx``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores_np = scores.cpu().numpy()
    onehot_np = one_hot.cpu().numpy()

    # one_hot is identical across classes, so save it once.
    np.savez_compressed(output_dir / "oh.npz", onehot_np)

    for i, tidx in enumerate(target_indices):
        if all_class_names and tidx is not None:
            class_name = all_class_names[tidx]
        elif tidx is not None:
            class_name = f"class_id_{tidx}"
        else:
            class_name = "combined"

        np.savez_compressed(
            output_dir / f"{class_name}_{method}_contrib.npz",
            scores_np[:, i],
        )

    logger.info(f"Saved contribution scores to {output_dir}")
