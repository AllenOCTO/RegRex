"""Attribution / contribution-score methods for sequence-to-function models.

All methods accept any model implementing
:class:`~enhancerdesigner.models.base.BaseModel` and integer-encoded
sequence tensors ``(B, L)``.  Gradient-based methods use
:meth:`~enhancerdesigner.models.base.BaseModel.forward_onehot` to
preserve gradient flow.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from enhancerdesigner.interpretation.utils import (
    make_baselines,
    prepare_onehot,
    reduce_output,
)
from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Saliency map (gradient × input)
# ---------------------------------------------------------------------------


def saliency_map(
    model: BaseModel,
    x: torch.Tensor,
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
        Integer-encoded sequences ``(B, L)``.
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
    Scores of shape ``(B, C, L, 4)`` where *C* is the number of target
    classes requested.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    x_onehot = prepare_onehot(x, model)  # (B, input_length, 4)

    B, L, D = x_onehot.shape
    C = len(target_indices)
    scores = torch.zeros(B, C, L, D, device=x.device)

    for ci, tidx in enumerate(target_indices):
        for start in range(0, B, batch_size):
            end = min(start + batch_size, B)
            batch = x_onehot[start:end].detach().clone().requires_grad_(True)

            out = model.forward_onehot(batch, species=species)
            scalar = reduce_output(out, tidx, reduce_bins)
            (grad,) = torch.autograd.grad(scalar.sum(), batch)

            scores[start:end, ci] = (grad * batch).detach()

    return scores


# ---------------------------------------------------------------------------
# Integrated gradients (standard & expected)
# ---------------------------------------------------------------------------


def integrated_gradients(
    model: BaseModel,
    x: torch.Tensor,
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
        Integer-encoded sequences ``(B, L)``.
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
    Scores of shape ``(B, C, L, 4)``.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    x_onehot = prepare_onehot(x, model)  # (B, input_length, 4)
    baselines = make_baselines(x_onehot.detach(), baseline_type, num_baselines, seed)
    # baselines: (B, S, L, 4)

    B, L, D = x_onehot.shape
    S = baselines.shape[1]
    C = len(target_indices)
    scores = torch.zeros(B, C, L, D, device=x.device)
    steps = torch.linspace(0.0, 1.0, num_steps + 1, device=x.device)  # include both endpoints

    for ci, tidx in enumerate(target_indices):
        for b in range(B):
            seq = x_onehot[b : b + 1]  # (1, L, D)
            grads_per_baseline = []

            for s in range(S):
                baseline = baselines[b, s : s + 1]  # (1, L, D)
                delta = seq - baseline  # (1, L, D)
                # Interpolated samples: (num_steps+1, L, D)
                interp = baseline + steps[:, None, None] * delta

                # Process in batches
                all_grads = []
                for chunk_start in range(0, interp.shape[0], batch_size):
                    chunk_end = min(chunk_start + batch_size, interp.shape[0])
                    chunk = interp[chunk_start:chunk_end].detach().clone().requires_grad_(True)

                    out = model.forward_onehot(chunk, species=species)
                    scalar = reduce_output(out, tidx, reduce_bins)
                    (grad,) = torch.autograd.grad(scalar.sum(), chunk)
                    all_grads.append(grad.detach())

                # (num_steps+1, L, D)
                path_grads = torch.cat(all_grads, dim=0)
                # Trapezoidal integration: approximate ∫₀¹ ∇F(x' + α·Δ) dα
                integrated = ((path_grads[:-1] + path_grads[1:]) / 2.0).mean(dim=0)  # (L, D)
                # IG formula: (x - baseline) * ∫ ∇F dα  — applied per baseline
                grads_per_baseline.append(integrated * delta.squeeze(0))

            # Average across baselines
            scores[b, ci] = torch.stack(grads_per_baseline).mean(dim=0)  # (L, D)

    return scores


# ---------------------------------------------------------------------------
# In-silico mutagenesis (ISM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def in_silico_mutagenesis(
    model: BaseModel,
    x: torch.Tensor,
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
        Integer-encoded sequences ``(B, L)``.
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
    Scores of shape ``(B, C, L, 4)`` where the value at ``[b, c, l, d]``
    is the prediction change from mutating position *l* to base *d*.
    """
    target_indices = _normalise_target_idx(target_idx, model, species)
    x_onehot = prepare_onehot(x, model).detach()  # (B, input_length, 4)

    B, L, D = x_onehot.shape
    C = len(target_indices)
    scores = torch.zeros(B, C, L, D, device=x.device)

    model.eval()

    for b in range(B):
        seq = x_onehot[b : b + 1]  # (1, L, D)

        # Wild-type prediction per target
        wt_out = model.forward_onehot(seq, species=species)  # (1, bins, tracks)
        wt_scores = {tidx: reduce_output(wt_out, tidx, reduce_bins).item() for tidx in target_indices}

        # Generate all L*D mutants (including identity, which we'll handle)
        mutants = seq.expand(L * D, -1, -1).clone()  # (L*D, L, D)
        for pos in range(L):
            for base in range(D):
                idx = pos * D + base
                mutants[idx, pos, :] = 0.0
                mutants[idx, pos, base] = 1.0

        # Predict in batches
        all_preds: dict[int | None, list[torch.Tensor]] = {tidx: [] for tidx in target_indices}
        for chunk_start in range(0, mutants.shape[0], batch_size):
            chunk_end = min(chunk_start + batch_size, mutants.shape[0])
            chunk = mutants[chunk_start:chunk_end]
            out = model.forward_onehot(chunk, species=species)
            for tidx in target_indices:
                pred = reduce_output(out, tidx, reduce_bins)
                all_preds[tidx].append(pred.detach())

        for ci, tidx in enumerate(target_indices):
            preds = torch.cat(all_preds[tidx], dim=0)  # (L*D,)
            preds = preds.reshape(L, D)
            scores[b, ci] = preds - wt_scores[tidx]

    return scores


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------


def contribution_scores(
    model: BaseModel,
    x: torch.Tensor,
    target_idx: int | list[int] | None = None,
    method: str = "expected_integrated_grad",
    species: str | None = None,
    output_dir: str | os.PathLike | None = None,
    all_class_names: list[str] | None = None,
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
        Integer-encoded sequences ``(B, L)``.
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
    **kwargs
        Forwarded to the underlying method function (e.g. ``batch_size``,
        ``num_steps``, ``seed``).

    Returns
    -------
    ``(scores, one_hot)`` where *scores* has shape ``(B, C, L, 4)``
    and *one_hot* has shape ``(B, L, 4)``.
    """
    if isinstance(target_idx, list) and len(target_idx) == 0:
        target_idx = None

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

    one_hot = prepare_onehot(x, model).detach()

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
        np.savez_compressed(
            output_dir / f"{class_name}_oh.npz",
            onehot_np,
        )

    logger.info(f"Saved contribution scores to {output_dir}")
