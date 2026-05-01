"""Attribution / contribution-score methods for sequence-to-function models.

All methods accept any model implementing
:class:`~enhancerdesigner.models.base.BaseModel` and a
:class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
Gradient-based methods use
:meth:`~enhancerdesigner.models.base.BaseModel.forward_onehot` to
preserve gradient flow.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from enhancerdesigner.data.base import BaseSequenceData
from enhancerdesigner.interpretation.utils import (
    _batched_gradients,
    make_baselines,
    reduce_output,
)
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


@contextmanager
def _eval_mode(model: torch.nn.Module):
    """Temporarily switch *model* to ``eval`` mode and restore on exit.

    All attribution methods need ``training=False`` (BatchNorm / Dropout
    behaviour) but should not silently mutate caller state.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Saliency map (gradient × input)
# ---------------------------------------------------------------------------


def saliency_map(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    reduce_bins: str = "sum",
    batch_size: int = 8,
) -> torch.Tensor:
    """Compute saliency maps (gradient × input).

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    reduce_bins
        How to reduce across output bins before backprop (``"sum"`` or
        ``"mean"``).
    batch_size
        Number of sequences per forward/backward pass.

    Returns
    -------
    Scores on CPU, shape ``(B, C, L, 4)`` where *C* is the number of target
    classes requested.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    n_total = len(x)
    L = model.input_length
    D = 4
    C = len(target_indices)
    scores = torch.zeros(n_total, C, L, D)  # CPU

    x.assert_compatible_with(model)

    with _eval_mode(model):
        for start, end, batch in x.iter_onehot_batches(batch_size, desc="Saliency"):
            # batch: (b, L, D) on device, no grad. One forward pass shared
            # across all C target tracks; per-track backward uses
            # retain_graph for all but the last call.
            chunk = batch.detach().clone().requires_grad_(True)
            out = model.forward_onehot(chunk, species=species)
            for ci, tidx in enumerate(target_indices):
                scalar = reduce_output(out, tidx, reduce_bins)
                (grad,) = torch.autograd.grad(
                    scalar.sum(),
                    chunk,
                    retain_graph=(ci < C - 1),
                )
                scores[start:end, ci] = (grad.detach() * batch).cpu()

    return scores


# ---------------------------------------------------------------------------
# Integrated gradients (standard & expected)
# ---------------------------------------------------------------------------


def integrated_gradients(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    species: str | None = None,
    baseline_type: str = "random",
    num_baselines: int = 25,
    num_steps: int = 25,
    reduce_bins: str = "sum",
    batch_size: int = 128,
    seed: int = 42,
) -> torch.Tensor:
    """Compute (expected) integrated gradients.

    Use ``baseline_type="zeros"`` for standard IG or
    ``baseline_type="random"`` (default) for expected IG.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    baseline_type
        ``"zeros"`` for standard IG, ``"random"`` for expected IG.
    num_baselines
        Number of shuffled baselines (only for ``baseline_type="random"``).
    num_steps
        Number of interpolation steps between baseline and input.
    reduce_bins
        How to reduce across output bins before backprop.
    batch_size
        Maximum interpolation samples per forward/backward pass.
    seed
        Random seed for baseline generation.

    Returns
    -------
    Scores on CPU, shape ``(B, C, L, 4)``.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    n_total = len(x)
    L = model.input_length
    D = 4
    C = len(target_indices)
    device = next(model.parameters()).device
    scores = torch.zeros(n_total, C, L, D)  # CPU
    steps = torch.linspace(0.0, 1.0, num_steps + 1, device=device)  # include both endpoints

    x.assert_compatible_with(model)

    # Process one sequence at a time so only a single sequence's onehot,
    # baselines, and interpolated path live on GPU at once.
    with _eval_mode(model):
        for start, _end, batch in x.iter_onehot_batches(1, desc="IG"):
            seq = batch.detach()  # (1, L, D)
            # Use a per-sequence seed so different sequences get different
            # baseline draws (otherwise every sequence shares the same
            # shuffle pattern, which under-samples the baseline distribution).
            seq_seed = seed + start if seed is not None else None
            baselines = make_baselines(seq, baseline_type, num_baselines, seq_seed)
            # baselines: (1, S, L, D)
            S = baselines.shape[1]

            for ci, tidx in enumerate(target_indices):
                grads_per_baseline = []

                for s in range(S):
                    baseline = baselines[0, s : s + 1]  # (1, L, D)
                    delta = seq - baseline  # (1, L, D)
                    # Interpolated samples: (num_steps+1, L, D)
                    interp = baseline + steps[:, None, None] * delta
                    path_grads = _batched_gradients(interp, model, tidx, species, reduce_bins, batch_size)
                    # Trapezoidal integration: approximate ∫₀¹ ∇F(x' + α·Δ) dα
                    integrated = ((path_grads[:-1] + path_grads[1:]) / 2.0).mean(dim=0)  # (L, D)
                    grads_per_baseline.append(integrated * delta.squeeze(0))

                scores[start, ci] = torch.stack(grads_per_baseline).mean(dim=0).cpu()

    return scores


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
    batch_size: int = 256,
) -> torch.Tensor:
    """Compute in-silico mutagenesis scores.

    For each position and each alternative base, measures the change in
    prediction relative to the wild-type sequence.  No gradients are
    required.

    Parameters
    ----------
    model
        Any model implementing :class:`BaseModel`.
    x
        A :class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).
    species
        Species head for multi-species models.
    reduce_bins
        How to reduce across output bins.
    batch_size
        Number of mutant sequences per forward pass.

    Returns
    -------
    Scores on CPU, shape ``(B, C, L, 4)`` where the value at
    ``[b, c, l, d]`` is the prediction change from mutating position
    *l* to base *d*.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    n_total = len(x)
    L = model.input_length
    D = 4
    C = len(target_indices)
    scores = torch.zeros(n_total, C, L, D)  # CPU

    x.assert_compatible_with(model)

    with _eval_mode(model):
        for start, _end, batch in x.iter_onehot_batches(1, desc="ISM"):
            seq = batch.detach()  # (1, L, D)

            # Wild-type prediction per target
            wt_out = model.forward_onehot(seq, species=species)  # (1, bins, tracks)
            wt_scores = {tidx: reduce_output(wt_out, tidx, reduce_bins).item() for tidx in target_indices}

            # Identify the wild-type base index per position so we can skip
            # identity mutants (whose delta from wt is zero by definition).
            # Only skip when the wild-type base is a concrete A/C/G/T:
            # at ambiguous positions (N = all-zero one-hot) or padding
            # (uniform 0.25s), every "mutation" produces a real change in
            # the input encoding and must be evaluated.  A position is
            # concrete iff exactly one channel equals 1.0.
            is_concrete = (seq[0] == 1.0).any(dim=-1)  # (L,) on device
            wt_bases = seq[0].argmax(dim=-1)  # (L,) on device; only meaningful where is_concrete

            # Build the list of non-identity mutant (pos, base) pairs;
            # identity entries stay at zero in the output tensor.
            mut_pos: list[int] = []
            mut_base: list[int] = []
            wt_bases_cpu = wt_bases.tolist()
            is_concrete_cpu = is_concrete.tolist()
            for pos in range(L):
                wt_b = wt_bases_cpu[pos] if is_concrete_cpu[pos] else -1
                for base in range(D):
                    if base == wt_b:
                        continue
                    mut_pos.append(pos)
                    mut_base.append(base)
            n_mut = len(mut_pos)

            # Per-sequence accumulator on CPU; identity positions left at 0.
            seq_scores = {tidx: torch.zeros(L, D) for tidx in target_indices}

            # Stream mutants in chunks of *batch_size* rather than
            # materialising the full ``(L*D, L, D)`` tensor (which is
            # ~600 GB at Enformer scale).
            for chunk_start in range(0, n_mut, batch_size):
                chunk_end = min(chunk_start + batch_size, n_mut)
                n_chunk = chunk_end - chunk_start
                chunk = seq.expand(n_chunk, -1, -1).clone()
                for i in range(n_chunk):
                    pos = mut_pos[chunk_start + i]
                    base = mut_base[chunk_start + i]
                    chunk[i, pos, :] = 0.0
                    chunk[i, pos, base] = 1.0

                out = model.forward_onehot(chunk, species=species)
                for tidx in target_indices:
                    pred = reduce_output(out, tidx, reduce_bins).detach().cpu()
                    delta = pred - wt_scores[tidx]
                    for i in range(n_chunk):
                        pos = mut_pos[chunk_start + i]
                        base = mut_base[chunk_start + i]
                        seq_scores[tidx][pos, base] = delta[i]

            for ci, tidx in enumerate(target_indices):
                scores[start, ci] = seq_scores[tidx]

    return scores


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------


def contribution_scores(
    model: BaseModel,
    x: BaseSequenceData,
    target_idx: int | list[int] | None = None,
    method: str = "expected_integrated_grad",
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
        A :class:`~enhancerdesigner.data.base.BaseSequenceData` instance.
    target_idx
        Track index/indices to explain.  ``None`` explains all tracks
        (summed).  An empty list computes the "combined" score across all
        tracks (equivalent to ``None``).
    method
        One of ``"saliency_map"``, ``"integrated_grad"``,
        ``"expected_integrated_grad"``, ``"mutagenesis"``.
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
        Forwarded to the underlying method function (e.g. ``num_steps``,
        ``seed``).

    Returns
    -------
    ``(scores, one_hot)`` on CPU, where *scores* has shape
    ``(B, C, L, 4)`` and *one_hot* has shape ``(B, L, 4)``.
    """
    if isinstance(target_idx, list) and len(target_idx) == 0:
        target_idx = None

    if batch_size is not None:
        kwargs["batch_size"] = batch_size

    if method == "saliency_map":
        scores = saliency_map(model, x, target_idx=target_idx, species=species, **kwargs)
    elif method == "integrated_grad":
        scores = integrated_gradients(
            model,
            x,
            target_idx=target_idx,
            species=species,
            baseline_type="zeros",
            **kwargs,
        )
    elif method == "expected_integrated_grad":
        scores = integrated_gradients(
            model,
            x,
            target_idx=target_idx,
            species=species,
            baseline_type="random",
            **kwargs,
        )
    elif method == "mutagenesis":
        scores = in_silico_mutagenesis(model, x, target_idx=target_idx, species=species, **kwargs)
    else:
        raise ValueError(
            f"Unsupported method: {method!r}. Choose from: "
            "'saliency_map', 'integrated_grad', 'expected_integrated_grad', 'mutagenesis'."
        )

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
