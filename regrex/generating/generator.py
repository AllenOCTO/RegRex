"""
Sequence generation with interchangeable optimization methods.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

import math
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import wandb
from hydra.utils import instantiate
from ledidi import Ledidi
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.api._contracts import _OMITTED, _Omitted
from regrex.data.inputs.sequences import SequenceDataProvider, SequenceProvider
from regrex.generating._method_config import compose_method
from regrex.generating._randomness import content_fingerprint, execution_randomness, provider_sequences, stream_seed
from regrex.generating._record import (
    FILL_CONTEXT_KEY,
    _sequences_from_one_hot,
    build_candidate_table,
    build_loss_history,
    run_id_for,
    write_run_record,
)
from regrex.generating._settings import SETTINGS_KEY, composed_settings, oracle_track_names
from regrex.generating.edit_policy import EditAccounting, HardEditBudget, validate_edit_fraction
from regrex.generating.evaluation import rank_candidates, reorder, score_candidates
from regrex.generating.loss_composition import NormalizedLossComposition
from regrex.generating.objectives import WeightedCompositeObjective
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX, one_hot_to_indices
from regrex.utils.track_utils import (
    create_target_vector,
    format_fasta_header,
)

logger = setup_logger(__name__)

#: How the returned candidates are ordered. ``"rank"`` means a generation objective
#: scored every candidate and they are sorted best first. ``"sample"`` means nothing
#: scored them, so they keep the order they were produced in — draws from the fitted
#: distribution under ``n_samples``, or one optimized result per ``n_repeats`` restart.
#: Candidate 1 is then simply the first, not the best.
CANDIDATE_ORDER_RANK = "rank"
CANDIDATE_ORDER_SAMPLE = "sample"

_LOSS_DIAGNOSTIC_NAMES = (
    "edit_fraction",
    "normalized_output_loss",
    "normalized_input_loss",
    "weighted_output_contribution",
    "weighted_input_contribution",
)


def _validate_zero_legacy_weight(raw_weight: Any, parameter_name: str) -> None:
    """Require a finite numeric zero for Ledidi legacy input-loss weighting."""
    try:
        legacy_weight = float(raw_weight)
    except (TypeError, ValueError):
        legacy_weight = math.nan
    if not math.isfinite(legacy_weight) or legacy_weight != 0.0:
        msg = f"{parameter_name} must be 0 (a finite numeric value) when loss_balance is configured, got {raw_weight!r}"
        logger.error(msg)
        raise ValueError(msg)


class _PreparedObjectiveLoss(torch.nn.Module):
    """Adapt a prepared generation objective to Ledidi's two-input loss API."""

    def __init__(
        self,
        objective: WeightedCompositeObjective,
        baseline: torch.Tensor,
        on_target_indices: list[int],
    ) -> None:
        super().__init__()
        self.objective = objective
        self.reduction = "mean"
        self.objective.prepare(baseline, on_target_indices)

    def per_sequence_loss(self, predictions: torch.Tensor, _targets: torch.Tensor) -> torch.Tensor:
        """Return composite loss per sequence; Ledidi targets are unused."""
        return self.objective.per_sequence_loss(predictions)

    def component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        _targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return named objective components; Ledidi targets are unused."""
        return self.objective.component_per_sequence_losses(predictions)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return mean composite loss using Ledidi's loss signature."""
        return self.per_sequence_loss(predictions, targets).mean()


class LedidiWithCallback(Ledidi):
    """Extended Ledidi with callback and optional trajectory capture."""

    def __init__(
        self,
        *args: Any,
        callback: Callable | None = None,
        min_improvement: float = 1e-4,
        trajectory_interval: int | None = None,
        loss_balance: NormalizedLossComposition | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Ledidi observability options.

        Args:
            callback: Optional callable invoked after every optimization step.
            min_improvement: Minimum relative total-loss improvement required
                to reset early stopping.
            trajectory_interval: Capture sampled pre-update state at iteration
                1 and every N iterations. ``None`` disables capture.
            loss_balance: Optional normalized output/edit-loss composition.
                Omission preserves Ledidi's canonical ``output_loss + l * input_loss``.
        """
        if not math.isfinite(min_improvement) or min_improvement < 0:
            msg = "min_improvement must be finite and non-negative"
            logger.error(msg)
            raise ValueError(msg)
        if trajectory_interval is not None and (
            isinstance(trajectory_interval, bool)
            or not isinstance(trajectory_interval, int)
            or trajectory_interval <= 0
        ):
            msg = f"trajectory_interval must be a positive integer or null, got {trajectory_interval!r}"
            logger.error(msg)
            raise ValueError(msg)

        if loss_balance is not None and not isinstance(loss_balance, NormalizedLossComposition):
            msg = f"loss_balance must be NormalizedLossComposition or null, got {type(loss_balance).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        self.weights: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        if loss_balance is not None:
            _validate_zero_legacy_weight(self.l, "l")
        if loss_balance is not None and not isinstance(self.output_loss, _PreparedObjectiveLoss):
            msg = "loss_balance requires a prepared generation_objective"
            logger.error(msg)
            raise ValueError(msg)
        self.callback = callback
        self.min_improvement = min_improvement
        self.trajectory_interval = trajectory_interval
        self.loss_balance = loss_balance
        if self.trajectory_interval is not None:
            self._trajectory_output_loss_reduction()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Freeze encoded positions, including N and padding, through every sample.

        Freezing logits only fixes a categorical base. Uniform padding still draws
        a base, and all-zero N has no categorical state to freeze. Restoring the
        actual input here also applies during optimization and trajectory capture.
        """
        sampled = super().forward(X)
        if self.input_mask is None:
            return sampled
        frozen = torch.zeros(X.shape[-1], dtype=torch.bool, device=X.device)
        frozen[self.input_mask] = True
        return torch.where(frozen[None, None, :], X.expand_as(sampled), sampled)

    def _trajectory_output_loss_reduction(self) -> str:
        """Return the explicit scalar aggregation used by the output loss."""
        reduction = getattr(self.output_loss, "reduction", None)
        if reduction in {"sum", "mean"}:
            return reduction
        msg = f"trajectory capture requires output_loss.reduction='sum' or 'mean'; got {reduction!r}"
        logger.error(msg)
        raise ValueError(msg)

    def _per_sequence_output_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return candidate output contributions whose mean is Ledidi's batch loss."""
        per_sequence_fn = getattr(self.output_loss, "per_sequence_loss", None)
        reduction = self._trajectory_output_loss_reduction()
        if callable(per_sequence_fn):
            losses = per_sequence_fn(predictions, targets)
            if losses.shape != (predictions.shape[0],):
                msg = (
                    "output_loss.per_sequence_loss must return shape "
                    f"(B,), got {tuple(losses.shape)} for B={predictions.shape[0]}"
                )
                logger.error(msg)
                raise ValueError(msg)
            return losses * predictions.shape[0] if reduction == "sum" else losses

        losses = torch.stack(
            [
                self.output_loss(predictions[index : index + 1], targets[index : index + 1]).reshape(())
                for index in range(predictions.shape[0])
            ]
        )
        return losses * predictions.shape[0] if reduction == "sum" else losses

    @staticmethod
    def _per_sequence_edit_count(
        sampled_sequences: torch.Tensor,
        references: torch.Tensor,
        inpainting_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return differentiable edit-count proxies shaped ``(B,)``."""
        differences = torch.abs(sampled_sequences[:, :, inpainting_mask] - references[:, :, inpainting_mask])
        per_position_differences = differences.sum(dim=1)
        reference_indices = EditAccounting.discrete_indices(references)[:, inpainting_mask]
        candidate_indices = EditAccounting.discrete_indices(sampled_sequences)[:, inpainting_mask]
        n_positions = (reference_indices == N_INDEX) | (candidate_indices == N_INDEX)
        per_position_scale = torch.where(
            n_positions,
            torch.ones_like(per_position_differences),
            torch.full_like(per_position_differences, 0.5),
        )
        return (per_position_differences * per_position_scale).sum(dim=1)

    def _per_sequence_input_loss(
        self,
        sampled_sequences: torch.Tensor,
        references: torch.Tensor,
        inpainting_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the active input penalty separately for each sample."""
        if self.loss_balance is not None:
            return self._per_sequence_edit_count(sampled_sequences, references, inpainting_mask)
        reduction = getattr(self.input_loss, "reduction", None)
        if reduction not in {"sum", "mean"}:
            msg = f"trajectory capture requires an input_loss with reduction='sum' or 'mean'; got {reduction!r}"
            logger.error(msg)
            raise ValueError(msg)
        selected_samples = sampled_sequences[:, :, inpainting_mask]
        selected_references = references[:, :, inpainting_mask]
        if selected_samples.shape[-1] == 0:
            # Mean reductions on an empty slice are undefined; no content has zero cost.
            return selected_samples.sum(dim=(1, 2))
        batch_size = sampled_sequences.shape[0]
        normalizer = 2 if reduction == "sum" else batch_size * 2
        per_sequence_losses = torch.stack(
            [
                self.input_loss(
                    selected_samples[index : index + 1],
                    selected_references[index : index + 1],
                ).reshape(())
                / normalizer
                for index in range(batch_size)
            ]
        )
        if not isinstance(self.input_loss, torch.nn.L1Loss):
            return per_sequence_losses

        reference_indices = EditAccounting.discrete_indices(references)[:, inpainting_mask]
        candidate_indices = EditAccounting.discrete_indices(sampled_sequences)[:, inpainting_mask]
        n_positions = (reference_indices == N_INDEX) | (candidate_indices == N_INDEX)
        n_differences = torch.abs(selected_samples - selected_references)
        n_differences = (n_differences.sum(dim=1) * n_positions).sum(dim=1)
        if reduction == "mean":
            n_differences = n_differences / (sampled_sequences.shape[1] * inpainting_mask.sum())
        return per_sequence_losses + n_differences / normalizer

    def _compose_losses(
        self,
        output_loss: torch.Tensor,
        input_loss: torch.Tensor,
        edit_fraction: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Apply either normalized composition or Ledidi's canonical equation."""
        if self.loss_balance is None:
            weighted_input = self.l * input_loss
            return {
                "input_loss": input_loss,
                "output_loss": output_loss,
                "edit_fraction": edit_fraction,
                "normalized_output_loss": output_loss,
                "normalized_input_loss": input_loss,
                "weighted_output_contribution": output_loss,
                "weighted_input_contribution": weighted_input,
                "total_loss": output_loss + weighted_input,
            }
        contributions = self.loss_balance.compose(output_loss, edit_fraction)
        return {
            "input_loss": input_loss,
            "output_loss": output_loss,
            "edit_fraction": edit_fraction,
            "normalized_output_loss": contributions.normalized_output_loss,
            "normalized_input_loss": contributions.normalized_input_loss,
            "weighted_output_contribution": contributions.weighted_output_contribution,
            "weighted_input_contribution": contributions.weighted_input_contribution,
            "total_loss": contributions.total_loss,
        }

    @staticmethod
    def _trajectory_loss_diagnostics(
        batch_losses: dict[str, torch.Tensor],
        sampled_losses: dict[str, torch.Tensor],
        best_sample_index: int,
    ) -> dict[str, float | torch.Tensor]:
        """Format normalized loss terms for one trajectory record."""
        diagnostics: dict[str, float | torch.Tensor] = {}
        for name in _LOSS_DIAGNOSTIC_NAMES:
            diagnostics[f"batch_{name}"] = float(batch_losses[name].item())
            diagnostics[name] = float(sampled_losses[name][best_sample_index].item())
            diagnostics[f"sampled_{name}"] = sampled_losses[name].detach().cpu()
        return diagnostics

    def _component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Read optional named component losses exposed by an output loss."""
        component_fn = getattr(self.output_loss, "component_per_sequence_losses", None)
        if not callable(component_fn):
            return {}
        components = component_fn(predictions, targets)
        if not isinstance(components, dict):
            msg = "output_loss.component_per_sequence_losses must return a dict"
            logger.error(msg)
            raise TypeError(msg)
        for name, losses in components.items():
            if not isinstance(name, str) or not isinstance(losses, torch.Tensor):
                msg = "component loss names must be strings and values must be tensors"
                logger.error(msg)
                raise TypeError(msg)
            if losses.shape != (predictions.shape[0],):
                msg = (
                    f"component loss {name!r} must return shape (B,), "
                    f"got {tuple(losses.shape)} for B={predictions.shape[0]}"
                )
                logger.error(msg)
                raise ValueError(msg)
        return components

    def _is_improvement(self, candidate: float, best: float) -> bool:
        """Return whether candidate improves best by the configured relative tolerance."""
        scale = max(abs(best), torch.finfo(torch.float32).eps)
        return candidate < best - self.min_improvement * scale

    def fit_transform(
        self,
        X: torch.Tensor,
        y_bar: torch.Tensor,
        edit_reference: torch.Tensor | None = None,
        *,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Apply Ledidi with optional scalar history and sampled trajectories.

        Args:
            X: One-hot stage initialization ``B`` of shape ``(1, 4, L)``.
            y_bar: Target predictions of shape ``(1, C)``.
            edit_reference: Optional persistent original sequence ``A`` of shape
                ``(1, 4, L)`` used for all edit penalties. Defaults to ``X`` for
                canonical single-stage Ledidi use.
            content_mask: Authoritative biological positions, shape ``(1, L)``.
                This controls edit accounting; ``input_mask`` controls freezing.

        Returns:
            Best designed sequence, or ``(sequence, history)`` when scalar
            history or trajectory capture is enabled.
        """
        has_distinct_edit_reference = edit_reference is not None
        edit_reference = X if edit_reference is None else edit_reference
        edit_accounting = EditAccounting(edit_reference, content_mask=content_mask)
        edit_accounting.diagnostics(X, X)

        optimizer = torch.optim.AdamW((self.weights,), lr=self.lr)
        history = {
            "mean_edits": [],
            "input_loss": [],
            "output_loss": [],
            "total_loss": [],
            "component_losses": {},
            "trajectory": [],
            "batch_size": self.batch_size,
        }
        if self.loss_balance is not None:
            history.update({name: [] for name in _LOSS_DIAGNOSTIC_NAMES})

        if self.input_mask is not None:
            self.weights.requires_grad = False
            # The forward mask enforces freezing; finite logits avoid NaNs for N.
            self.weights[:, :, self.input_mask] = 0
            self.weights[X.type(torch.bool)] = 0
            self.weights.requires_grad = True

        inpainting_mask = edit_accounting.valid_position_mask
        y_hat = self.model(X)
        if hasattr(self, "target") and self.target is not None:
            y_hat = y_hat[:, self.target]

        n_iter_wo_improvement = 0
        initial_output_loss = self.output_loss(y_hat, y_bar)
        if getattr(self.output_loss, "reduction", None) == "sum":
            initial_output_loss = initial_output_loss * self.batch_size
        initial_edit_count = initial_output_loss.new_zeros(())
        initial_edit_fraction = initial_output_loss.new_zeros(())
        initial_input_loss = initial_output_loss.new_zeros(())
        if has_distinct_edit_reference:
            initial_edit_count = self._per_sequence_edit_count(X, edit_reference, inpainting_mask).mean()
            initial_edit_fraction = initial_edit_count / X.shape[-1]
            if self.loss_balance is None:
                initial_input_loss = self._per_sequence_input_loss(X, edit_reference, inpainting_mask).mean()
            else:
                initial_input_loss = initial_edit_count
        initial_losses = self._compose_losses(
            initial_output_loss,
            initial_input_loss,
            initial_edit_fraction,
        )
        output_loss = float(initial_output_loss.item())
        if has_distinct_edit_reference:
            history.update(
                {
                    "initial_input_loss": float(initial_input_loss.item()),
                    "initial_output_loss": output_loss,
                    "initial_edit_fraction": float(initial_edit_fraction.item()),
                    "initial_total_loss": float(initial_losses["total_loss"].item()),
                }
            )

        best_input_loss = float(initial_input_loss.item())
        best_output_loss = output_loss
        best_total_loss = float(initial_losses["total_loss"].item())
        best_sequence = X
        best_weights = torch.clone(self.weights)

        X_ = edit_reference.expand(self.batch_size, *edit_reference.shape[1:])
        y_bar = y_bar.expand(self.batch_size, *y_bar.shape[1:])

        tic = time.time()
        initial_tic = time.time()
        if self.verbose:
            logger.info(
                ("iter=I\tinput_loss={:4.4}\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime=0.0").format(
                    best_input_loss, output_loss, best_total_loss
                )
            )

        for iteration in range(1, self.max_iter + 1):
            X_hat = self(X)
            y_hat = self.model(X_hat)
            if hasattr(self, "target") and self.target is not None:
                y_hat = y_hat[:, self.target]

            per_sequence_edit_count: torch.Tensor | None = None
            if self.loss_balance is None:
                input_loss = self._per_sequence_input_loss(X_hat, X_, inpainting_mask).mean()
                edit_fraction = input_loss.new_zeros(())
            else:
                per_sequence_edit_count = self._per_sequence_edit_count(X_hat, X_, inpainting_mask)
                input_loss = per_sequence_edit_count.mean()
                edit_fraction = input_loss / X_hat.shape[-1]
            output_loss_tensor = self.output_loss(y_hat, y_bar)
            losses = self._compose_losses(output_loss_tensor, input_loss, edit_fraction)
            total_loss = losses["total_loss"]

            should_capture = self.trajectory_interval is not None and (
                iteration == 1 or iteration % self.trajectory_interval == 0
            )
            with torch.no_grad():
                components = (
                    self._component_per_sequence_losses(y_hat, y_bar) if self.return_history or should_capture else {}
                )
                if should_capture:
                    sampled_output_loss = self._per_sequence_output_loss(y_hat, y_bar)
                    sampled_input_loss = self._per_sequence_input_loss(X_hat, X_, inpainting_mask)
                    sampled_edit_fraction = (
                        sampled_input_loss.new_zeros(sampled_input_loss.shape)
                        if per_sequence_edit_count is None
                        else per_sequence_edit_count / X_hat.shape[-1]
                    )
                    sampled_losses = self._compose_losses(
                        sampled_output_loss,
                        sampled_input_loss,
                        sampled_edit_fraction,
                    )
                    sampled_total_loss = sampled_losses["total_loss"]
                    sampled_sequence_indices = torch.as_tensor(one_hot_to_indices(X_hat.permute(0, 2, 1)))
                    sampled_edit_count = edit_accounting.edit_counts(X_hat)
                    best_sample_index = int(sampled_total_loss.argmin().item())
                    probabilities = torch.softmax((torch.log(X + self.eps) + self.weights) / self.tau, dim=1)
                    history["trajectory"].append(
                        {
                            "iteration": iteration,
                            "best_sample_index": best_sample_index,
                            "sequence_indices": sampled_sequence_indices[best_sample_index],
                            "sampled_sequence_indices": sampled_sequence_indices,
                            "nucleotide_probabilities": probabilities[0].cpu(),
                            "weights": self.weights[0].cpu().clone(),
                            "batch_input_loss": float(input_loss.item()),
                            "batch_output_loss": float(output_loss_tensor.item()),
                            "batch_total_loss": float(total_loss.item()),
                            "input_loss": float(sampled_input_loss[best_sample_index].item()),
                            "sampled_input_loss": sampled_input_loss.cpu(),
                            "output_loss": float(sampled_output_loss[best_sample_index].item()),
                            "sampled_output_loss": sampled_output_loss.cpu(),
                            **(
                                self._trajectory_loss_diagnostics(losses, sampled_losses, best_sample_index)
                                if self.loss_balance is not None
                                else {}
                            ),
                            "edit_count": int(sampled_edit_count[best_sample_index].item()),
                            "sampled_edit_count": sampled_edit_count.cpu(),
                            "total_loss": float(sampled_total_loss[best_sample_index].item()),
                            "sampled_total_loss": sampled_total_loss.cpu(),
                            "component_losses": {
                                name: float(component_losses[best_sample_index].item())
                                for name, component_losses in components.items()
                            },
                            "sampled_component_losses": {
                                name: component_losses.cpu() for name, component_losses in components.items()
                            },
                        }
                    )

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            input_loss_val = input_loss.item()
            output_loss_val = output_loss_tensor.item()
            total_loss_val = total_loss.item()
            mean_edits_val = edit_accounting.edit_counts(X_hat).float().mean().item()

            if self.callback is not None:
                callback_args = (
                    iteration,
                    input_loss_val,
                    output_loss_val,
                    total_loss_val,
                    mean_edits_val,
                    n_iter_wo_improvement,
                )
                if self.loss_balance is None:
                    self.callback(*callback_args)
                else:
                    self.callback(
                        *callback_args,
                        loss_diagnostics={name: float(losses[name].item()) for name in _LOSS_DIAGNOSTIC_NAMES},
                    )

            if self.verbose and iteration % self.report_iter == 0:
                logger.info(
                    f"iter={iteration}\tmean_edits={mean_edits_val:4.1f}\tinput_loss={input_loss_val:4.4}\t"
                    f"output_loss={output_loss_val:4.4}\ttotal_loss={total_loss_val:4.4}\t"
                    f"patience={n_iter_wo_improvement}/{self.early_stopping_iter}\ttime={time.time() - tic:4.4}"
                )
                tic = time.time()

            if self.return_history:
                history["mean_edits"].append(mean_edits_val)
                history["input_loss"].append(input_loss_val)
                history["output_loss"].append(output_loss_val)
                if self.loss_balance is not None:
                    for name in _LOSS_DIAGNOSTIC_NAMES:
                        history[name].append(float(losses[name].item()))
                history["total_loss"].append(total_loss_val)
                for name, component_losses in components.items():
                    history["component_losses"].setdefault(name, []).append(float(component_losses.mean().item()))

            if self._is_improvement(total_loss_val, best_total_loss):
                best_input_loss = input_loss_val
                best_output_loss = output_loss_val
                best_total_loss = total_loss_val
                best_sequence = torch.clone(X_hat)
                best_weights = torch.clone(self.weights)
                n_iter_wo_improvement = 0
            else:
                n_iter_wo_improvement += 1
                if n_iter_wo_improvement == self.early_stopping_iter:
                    break

        optimizer.zero_grad()
        self.weights = torch.nn.Parameter(best_weights)

        if self.verbose:
            logger.info(
                ("iter=F\tinput_loss={:4.4}\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime={:4.4}").format(
                    best_input_loss, best_output_loss, best_total_loss, time.time() - initial_tic
                )
            )

        if self.return_history or self.trajectory_interval is not None:
            return best_sequence, history
        return best_sequence


def ledidi_with_callback(
    model: torch.nn.Module,
    X: torch.Tensor,
    y_bar: torch.Tensor | list[torch.Tensor],
    callback: Callable | None = None,
    edit_reference: torch.Tensor | None = None,
    content_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor | list:
    """
    Wrapper around ledidi that uses LedidiWithCallback for real-time logging.

    Two different things can come back, and ``n_samples`` chooses between them:

    - Without ``n_samples`` the result is the whole optimization batch that
      ``fit_transform`` retained: all ``batch_size`` sequences from the iteration
      with the lowest *mean* total loss. The batch is kept or discarded together,
      so no candidate in it is individually selected or marked best. If no
      iteration improved on the starting point, the single input sequence comes
      back instead.
    - With ``n_samples`` the result is ``n_samples`` fresh draws from the fitted
      distribution, taken *after* the best weights are restored. They are samples
      around the optimum, not ranked candidates: only a generation objective can
      order them (see :data:`CANDIDATE_ORDER_RANK`). Drawing consumes
      ``ceil(n_samples / batch_size)`` batches from the global torch RNG, so a run
      reproduces only under the same seed.

    Args:
        model: Oracle model.
        X: One-hot stage initialization ``B`` of shape ``(1, 4, L)``.
        y_bar: Target prediction(s).
        callback: Optional per-iteration logging callable.
        edit_reference: Optional persistent original sequence ``A`` used for
            cumulative edit penalties; defaults to ``X`` for single-stage use.
        content_mask: Authoritative biological positions of shape ``(1, L)``
            used for edit penalties and diagnostics against the persistent reference.
        **kwargs: Passed to ``LedidiWithCallback``.

    Returns:
        Designed sequence(s), optionally with designers and/or histories.

    Raises:
        ValueError: If ``n_repeats`` or ``n_samples`` is not a positive integer.
    """
    return_designer = kwargs.pop("return_designer", False)
    return_history = kwargs.pop("return_history", False)
    n_repeats = kwargs.pop("n_repeats", 1)
    n_samples = kwargs.pop("n_samples", None)
    device = kwargs.pop("device", "cuda")
    capture_history = return_history or kwargs.get("trajectory_interval") is not None

    if not isinstance(n_repeats, int) or n_repeats <= 0:
        msg = f"n_repeats must be a positive integer, not `{n_repeats}`"
        logger.error(msg)
        raise ValueError(msg)

    if n_samples is not None and (not isinstance(n_samples, int) or n_samples <= 0):
        msg = f"n_samples must be a positive integer, not `{n_samples}`"
        logger.error(msg)
        raise ValueError(msg)

    if not isinstance(y_bar, list):
        y_bar = [y_bar]

    ny = len(y_bar)

    X = X.to(device)
    if edit_reference is not None:
        edit_reference = edit_reference.to(device)
    if content_mask is not None:
        content_mask = content_mask.to(device)
    X_bar: list[Any] = [[] for _ in range(ny)]
    designers: list[Any] = [[] for _ in range(ny)]
    histories: list[Any] = [[] for _ in range(ny)]

    for i, y_bar_i in enumerate(y_bar):
        y_bar_i = y_bar_i.to(device)

        for _j in range(n_repeats):
            designer = LedidiWithCallback(
                model, shape=X.shape[-2:], return_history=return_history, callback=callback, **kwargs
            ).to(device)
            X_bar_ = designer.fit_transform(X, y_bar_i, edit_reference=edit_reference, content_mask=content_mask)

            if capture_history:
                X_bar_, history = X_bar_
                histories[i].append(history)

            designers[i].append(designer)

            if n_samples is not None:
                # The designer draws one batch per call from the restored best weights,
                # so ceiling division asks for exactly as many batches as are needed.
                n_iter = math.ceil(n_samples / designer.batch_size)
                X_bar_ = torch.cat([designer(X) for _ in range(n_iter)], dim=0)[:n_samples]

            X_bar[i].append(X_bar_)

        X_bar[i] = torch.stack(X_bar[i])

    X_bar = torch.stack(X_bar)  # type: ignore[assignment]

    if n_repeats == 1:
        X_bar = X_bar[:, 0]  # type: ignore[call-overload]
        designers = [d[0] for d in designers]
        histories = None if not capture_history else [h[0] for h in histories]
    else:
        # Flatten repeat and sample dims: (ny, n_repeats, n_samples, 4, L) -> (ny, n_repeats * n_samples, 4, L).
        # The block below further squeezes ny to 3D when len(y_bar) == 1.
        X_bar_t: torch.Tensor = X_bar  # type: ignore[assignment]
        X_bar = X_bar_t.flatten(1, 2)  # type: ignore[assignment]

    if len(y_bar) == 1:
        X_bar = X_bar[0]
        designers = designers[0]
        histories = None if not capture_history else histories[0]

    ledidi_output = [X_bar]

    if return_designer:
        ledidi_output.append(designers)

    if capture_history:
        ledidi_output.append(histories)

    return ledidi_output[0] if len(ledidi_output) == 1 else ledidi_output


def compute_sequence_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute GC content and nucleotide composition from a one-hot tensor.

    Args:
        x (torch.Tensor): One-hot encoded sequence tensor of shape ``(4, L)`` or ``(B, 4, L)``.
            Channels are ordered A, C, G, T.
            If batched, stats are computed for the first sequence only.

    Returns:
        Dict with keys ``gc_content``, ``frac_A``, ``frac_C``, ``frac_G``, ``frac_T``.
        All values are fractions in [0, 1].
    """
    if x.dim() == 3:
        x = x[0]
    # x: (4, L) — channels are A=0, C=1, G=2, T=3
    indices = x.argmax(dim=0)  # (L,)
    length = indices.shape[0]
    counts_A = (indices == 0).sum().item()
    counts_C = (indices == 1).sum().item()
    counts_G = (indices == 2).sum().item()
    counts_T = (indices == 3).sum().item()
    gc = (counts_G + counts_C) / length if length > 0 else 0.0
    return {
        "gc_content": gc,
        "frac_A": counts_A / length if length > 0 else 0.0,
        "frac_C": counts_C / length if length > 0 else 0.0,
        "frac_G": counts_G / length if length > 0 else 0.0,
        "frac_T": counts_T / length if length > 0 else 0.0,
    }


class LoggingWrapper(torch.nn.Module):
    """Wrapper that logs oracle predictions, edit counts, and GC content to W&B.

    Args:
        oracle: The underlying oracle module.
        original_sequence: Starting sequence for edit-count computation.
        log_every_n: Log every N forward calls.
        log_sequences: Whether to store sequence snapshots.
        content_mask: Authoritative biological positions for edit counts, shape ``(1, L)``.
    """

    def __init__(
        self,
        oracle: torch.nn.Module,
        original_sequence: torch.Tensor,
        log_every_n: int = 10,
        log_sequences: bool = True,
        *,
        content_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        self.oracle = oracle
        self.original_sequence = original_sequence
        self.edit_accounting = EditAccounting(original_sequence, content_mask=content_mask)
        self.log_every_n = log_every_n
        self.log_sequences = log_sequences
        self.call_count = 0
        self.iteration = 0
        self.sequence_snapshots: list[dict[str, Any]] = []  # Store sequences at intervals

        # Check if oracle or its inner model uses DataParallel
        self.is_data_parallel = isinstance(oracle, torch.nn.DataParallel) or (
            hasattr(oracle, "model") and isinstance(oracle.model, torch.nn.DataParallel)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the oracle with periodic W&B logging."""
        self.call_count += 1
        predictions = self.oracle(x)

        # Log periodically during optimization
        if self.call_count % self.log_every_n == 0:
            if wandb.run:
                with torch.no_grad():
                    # Calculate number of edits from original
                    n_edits = self.edit_accounting.edit_counts(x)

                    # Logging observes the same realization used for optimization.
                    y = predictions.detach()  # (B, n_tracks)

                    # Compute sequence composition for first sample in batch
                    stats = compute_sequence_stats(x[0])

                    # Log metrics
                    wandb.log(
                        {
                            "generation_realtime__call_count": self.call_count,
                            "generation_realtime__mean_edits": n_edits.to(torch.float32).mean().item(),
                            "generation_realtime__min_edits": n_edits.min().item(),
                            "generation_realtime__max_edits": n_edits.max().item(),
                            "generation_realtime__mean_prediction": y.mean().item(),
                            "generation_realtime__std_prediction": y.std().item(),
                            "generation_realtime__gc_content": stats["gc_content"],
                            "generation_realtime__frac_A": stats["frac_A"],
                            "generation_realtime__frac_C": stats["frac_C"],
                            "generation_realtime__frac_G": stats["frac_G"],
                            "generation_realtime__frac_T": stats["frac_T"],
                        }
                    )

                    # Store sequence snapshot (just the first in batch)
                    if self.log_sequences:
                        # Handle both single-track (B, 1) and multi-track (B, n_tracks)
                        pred_value = y[0].mean().item() if y[0].numel() > 1 else y[0].item()
                        self.sequence_snapshots.append(
                            {
                                "call_count": self.call_count,
                                "sequence": x[0].detach().cpu().clone(),
                                "prediction": pred_value,  # Mean across tracks for multi-track
                                "n_edits": n_edits[0].item(),
                            }
                        )

        return predictions


def _coerce_fill_config(raw: "Any") -> "FillConfig | None":
    """Build a :class:`FillConfig` from a config value (mapping, FillConfig, or None)."""
    from regrex.utils.fill_strategies import FillConfig

    if raw is None or isinstance(raw, FillConfig):
        return raw
    if isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if isinstance(raw, dict):
        return FillConfig(**{str(k): v for k, v in raw.items()})
    msg = f"`fill` must be a mapping or FillConfig, got {type(raw).__name__}."
    logger.error(msg)
    raise ValueError(msg)


class DesignOracle(torch.nn.Module):
    """
    Model-agnostic oracle for Ledidi sequence optimization.

    Wraps any model that implements ``predict_on_design()`` (i.e. any
    :class:`~regrex.models.base.BaseModel` subclass or
    :class:`~regrex.models.enformer.EnformerWrapper`).

    The model handles its own padding, forward pass, bin extraction,
    and species selection internally.  This wrapper just freezes the
    model and delegates.
    """

    def __init__(
        self,
        model: BaseModel,
        target_tracks: list[int] | None = None,
        reduce: str | None = "mean",
        padding_mode: str = "random",
        species: str = "human",
        fill: "FillConfig | None" = None,
        source_mask: torch.Tensor | None = None,
    ):
        super().__init__()
        self.model = model
        self.target_tracks = target_tracks
        self.reduce = reduce
        self.padding_mode = padding_mode
        self.species = species
        self.fill = fill
        self.source_mask: torch.Tensor | None
        self.register_buffer("source_mask", source_mask, persistent=False)
        self._fill_call_index = 0
        self._fill_seed = fill.seed if fill is not None else None
        if fill is not None and fill.resample_each_call and self._fill_seed is None:
            # Engines resolve this seed before construction. Standalone oracles
            # inherit the caller's Torch state without consuming global randomness.
            self._fill_seed = stream_seed({"initial_state": content_fingerprint(torch.get_rng_state())}, "oracle-fill")
        self._fill_template: torch.Tensor | None
        self.register_buffer("_fill_template", None, persistent=False)

        # Freeze model parameters
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Log configuration
        n_tracks = len(target_tracks) if target_tracks is not None else "all"
        logger.info("DesignOracle configuration:")
        logger.info(f"  Model: {model.__class__.__name__}")
        logger.info(f"  Target tracks: {n_tracks}")
        logger.info(f"  Reduce mode: {reduce}")
        logger.info(f"  Fill: {fill if fill is not None else f'padding_mode={padding_mode}'}")
        logger.info(f"  Species: {species}")
        if fill is not None and fill.resample_each_call:
            logger.warning(
                "FillConfig.resample_each_call=True: context changes may contribute to the "
                "optimization signal alongside insert edits. Prefer separate fixed-context "
                "runs with different seeds or loci for context-sensitivity analysis."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: delegates to model.predict_on_design().

        Args:
            x: ``(B, 4, design_length)`` — channels-first one-hot sequence.

        Returns:
            ``(B, n_tracks)`` if reduce is set, else ``(B, design_bins, n_tracks)``.
        """
        # Preserve the legacy call signature when no fill config is set, so
        # implementations that predate the `fill` parameter keep working.
        # `return_content_mask` is left False here, so the result is a Tensor.
        mask_kwargs: dict[str, Any] = {} if self.source_mask is None else {"source_mask": self.source_mask}
        if self.fill is not None:
            fill = self.fill
            if fill.resample_each_call:
                # Every strategy receives the advancing seed, including shuffles
                # that consume a seed directly rather than the fill's Torch RNG.
                seed = self._fill_seed
                if self._fill_call_index:
                    seed = stream_seed({"initial_state": seed}, f"fill-call-{self._fill_call_index}")
                fill = replace(fill, seed=seed)
                self._fill_call_index += 1
            if isinstance(self.model, BaseModel) and not fill.resample_each_call:
                if self._fill_template is None:
                    from regrex.utils.fill_strategies import fill_design_to_length

                    template, _ = fill_design_to_length(
                        x.permute(0, 2, 1),
                        self.model.input_length,
                        self.model.bin_size,
                        fill,
                    )
                    self._fill_template = template.detach()
                out = self.model.predict_on_design(
                    x,
                    reduce=self.reduce,
                    target_tracks=self.target_tracks,
                    species=self.species,
                    fill=fill,
                    fill_template=self._fill_template,
                    **mask_kwargs,
                )
            else:
                if not isinstance(self.model, BaseModel) and not self.fill.resample_each_call:
                    logger.warning(
                        "Fixed generation context requires BaseModel; this custom model will "
                        "materialize its fill on each predict_on_design call."
                    )
                out = self.model.predict_on_design(
                    x,
                    reduce=self.reduce,
                    target_tracks=self.target_tracks,
                    species=self.species,
                    fill=fill,
                    **mask_kwargs,
                )
        else:
            out = self.model.predict_on_design(
                x,
                padding_mode=self.padding_mode,
                reduce=self.reduce,
                target_tracks=self.target_tracks,
                species=self.species,
                **mask_kwargs,
            )
        return cast(torch.Tensor, out)


class MultiModelDesignOracle(torch.nn.Module):
    """Wraps multiple :class:`DesignOracle` instances, concatenating outputs along the last dim.

    Each oracle retains its own padding, species, and track-reduction config.

    Parameters
    ----------
    oracles:
        One :class:`DesignOracle` per model.
    """

    def __init__(self, oracles: list[DesignOracle]):
        super().__init__()
        self.oracles = torch.nn.ModuleList(oracles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: concatenate oracle outputs along the last dimension.

        Args:
            x: ``(B, 4, design_length)`` — channels-first one-hot sequence.

        Returns:
            ``(B, sum_of_n_tracks)`` — predictions from all oracles concatenated.
        """
        return torch.cat([oracle(x) for oracle in self.oracles], dim=-1)

    def fill_context(self) -> dict[str, torch.Tensor]:
        """The window each oracle filled around the design, keyed by position.

        Only a *fixed* context can be returned, and only a fixed context is worth
        returning: it is the single window the whole optimization ran against, so
        recording it makes a later re-prediction a replay rather than a fresh
        draw. An oracle that redraws its flanks on every forward pass has no such
        window, and reporting one arbitrary draw as "the" context would be a lie,
        so this raises instead.

        Raises:
            ValueError: An oracle holds no fixed context, naming which one and why.
        """
        context: dict[str, torch.Tensor] = {}
        for index, oracle in enumerate(self.oracles):
            template = getattr(oracle, "_fill_template", None)
            if template is None:
                model_name = type(getattr(oracle, "model", oracle)).__name__
                reason = (
                    "it resamples its fill on every call"
                    if getattr(getattr(oracle, "fill", None), "resample_each_call", False)
                    else "it was given no fill strategy, so it fills its window afresh on every call"
                )
                msg = (
                    f"Oracle {index} ({model_name}) filled no fixed window: {reason}. "
                    "Give the target configuration a fill (for example fill=random, which is "
                    "seeded and fixed for the run), or leave record_fill_context off."
                )
                logger.error(msg)
                raise ValueError(msg)
            if template.shape[0] != 1:
                msg = (
                    f"Oracle {index} holds one context per batch row ({template.shape[0]} of them), "
                    "which cannot be recorded: ranking reorders the candidates and the hard edit "
                    "budget drops some, so a row of this window no longer names a candidate. "
                    "A context materialized from the starting sequence is shared by all of them."
                )
                logger.error(msg)
                raise ValueError(msg)
            context[FILL_CONTEXT_KEY.format(index=index)] = template.detach().cpu()
        return context


class SequenceGenerator:
    """Optimizes short sequences using a selected method and one or more oracle models.

    Multiple models are wrapped in a :class:`MultiModelDesignOracle` that
    concatenates their predictions before computing the loss.
    """

    def __init__(
        self,
        models: list[BaseModel],
        sequence_provider,
        target_configs: list[dict],
        method_params: dict | None = None,
        logging_config: dict | None = None,
        output_path: str = "generated_sequences",
        log_all_predictions: bool = False,
        generation_objective: WeightedCompositeObjective | None = None,
        loss_balance: NormalizedLossComposition | None = None,
        initialization_sequence_provider: SequenceProvider | None = None,
        hard_edit_budget_fraction: float | None = None,
        run_config: Mapping[str, Any] | None = None,
        record_fill_context: bool = False,
        *,
        method: str = "ledidi",
        max_iter: int | _Omitted = _OMITTED,
        device: str | torch.device | None | _Omitted = _OMITTED,
        max_edits: int | None = None,
        seed: int | None = None,
    ):
        # Convert Hydra ListConfig/DictConfig to plain Python types
        if isinstance(models, ListConfig):
            models = list(models)
        if isinstance(target_configs, (ListConfig, DictConfig)):
            target_configs = OmegaConf.to_container(target_configs, resolve=True)

        self.models: list[BaseModel] = models
        self.sequence_provider = sequence_provider
        self.initialization_sequence_provider = initialization_sequence_provider

        # Normalise target_configs to list[dict] (one per model).
        if isinstance(target_configs, list):
            self.target_configs: list[dict] = target_configs
        else:
            self.target_configs = [target_configs] * len(self.models)

        # Keep Ledidi parameters in a plain dict. generate() puts live objects in here
        # (the prepared objective loss, the loss composition), and assigning a dataclass
        # such as NormalizedLossComposition into a DictConfig silently turns it back into
        # a config node, which the designer then rejects.
        if isinstance(method_params, DictConfig):
            method_params = dict(method_params)
        configured = compose_method(method, max_iter=max_iter, device=device, parameters=method_params)
        self.max_iter = configured["max_iter"]
        self.device = configured["device"]
        self.method_params = dict(configured["method_params"])
        for name in ("input_loss", "output_loss"):
            value = self.method_params.get(name)
            if isinstance(value, Mapping):
                self.method_params[name] = instantiate(value)
            elif isinstance(value, str):
                from regrex.generating._composition import resolve_loss

                self.method_params[name] = resolve_loss(value)
        self.method = method
        self.max_edits = max_edits
        from regrex.generating.edit_policy import validate_edit_budget

        validate_edit_budget(max_edits=max_edits, max_edit_fraction=hard_edit_budget_fraction)
        if method == "gradabeam" and (generation_objective is None or loss_balance is not None):
            msg = "GrAdaBeam requires generation_objective and currently does not support loss_balance"
            logger.error(msg)
            raise ValueError(msg)
        if initialization_sequence_provider is not None and self.method_params.get("initial_weights") is not None:
            msg = "initialization_sequence_provider and method_params.initial_weights cannot both be configured"
            logger.error(msg)
            raise ValueError(msg)
        self.hard_edit_budget_fraction = (
            None
            if hard_edit_budget_fraction is None
            else validate_edit_fraction(hard_edit_budget_fraction, "hard_edit_budget_fraction")
        )
        self.generation_objective = generation_objective
        if loss_balance is not None and not isinstance(loss_balance, NormalizedLossComposition):
            msg = f"loss_balance must be NormalizedLossComposition or null, got {type(loss_balance).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        if loss_balance is not None and generation_objective is None:
            msg = "loss_balance requires generation_objective"
            logger.error(msg)
            raise ValueError(msg)
        if loss_balance is not None:
            _validate_zero_legacy_weight(self.method_params.get("l", 0.0), "method_params.l")
        self.loss_balance = loss_balance
        self.logging_config = logging_config or {}
        # The replayable configuration belongs to whoever composed the run: the CLI
        # passes its Hydra config, the Python API passes what it composed. Falling
        # back to this generator's own parameters keeps the record honest about what
        # it actually knows, rather than inventing a config that was never composed.
        # Stored as given; the record canonicalises it when writing.
        self.run_config: Mapping[str, Any] | None = run_config
        self.seed = seed
        self.output_path = Path(output_path)
        self.log_all_predictions = log_all_predictions
        # Off by default: the context is the largest thing a run can write, and most
        # designs fill their window deterministically or fill nothing at all.
        self.record_fill_context = record_fill_context

        # Resolve range-based input_mask early so downstream code sees a plain list
        if self.method_params.get("input_mask") is not None:
            self.method_params["input_mask"] = self._resolve_input_mask(self.method_params["input_mask"])

        logger.debug("Initialized SequenceGenerator")
        for m in self.models:
            m.eval()

    @staticmethod
    def _resolve_input_mask(mask_cfg: Any) -> list[int]:
        """Expand an ``input_mask`` config value into a flat sorted list of indices.

        Accepted formats:

        * **Plain list of ints** – returned as-is after validation.
        * **Dict with ``ranges`` key** – each range is ``[start, end]``
          (inclusive on both ends) and all ranges are expanded and merged.

        Examples (YAML)::

            # Plain list
            input_mask: [0, 1, 2, 500, 501]

            # Range-based
            input_mask:
              ranges: [[0, 100], [900, 1023]]

        Args:
            mask_cfg: Raw config value for ``input_mask``.

        Returns:
            Sorted, deduplicated list of integer position indices.

        Raises:
            ValueError: On invalid format or range bounds.
        """
        if mask_cfg is None:
            return []

        # Convert omegaconf containers to plain Python so isinstance checks work
        if isinstance(mask_cfg, (DictConfig, ListConfig)):
            mask_cfg = OmegaConf.to_container(mask_cfg, resolve=True)

        # Dict with "ranges" key
        if isinstance(mask_cfg, dict):
            ranges = mask_cfg.get("ranges")
            if ranges is None:
                msg = f"input_mask dict must contain a 'ranges' key, got keys: {list(mask_cfg.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            indices: set[int] = set()
            for r in ranges:
                if not isinstance(r, (list, tuple)) or len(r) != 2:
                    msg = f"Each range must be [start, end], got: {r}"
                    logger.error(msg)
                    raise ValueError(msg)
                start, end = int(r[0]), int(r[1])
                if start > end:
                    msg = f"Range start ({start}) must be <= end ({end})"
                    logger.error(msg)
                    raise ValueError(msg)
                indices.update(range(start, end + 1))
            resolved = sorted(indices)
            logger.info(f"Resolved input_mask ranges into {len(resolved)} frozen positions")
            return resolved

        # Plain list / tuple of ints
        if isinstance(mask_cfg, (list, tuple)):
            resolved = sorted({int(i) for i in mask_cfg})
            logger.info(f"input_mask: {len(resolved)} frozen positions")
            return resolved

        msg = f"input_mask must be null, a list of indices, or a dict with 'ranges'. Got: {type(mask_cfg).__name__}"
        logger.error(msg)
        raise ValueError(msg)

    def _prepare_target_from_names(
        self,
        device: torch.device,
        model: BaseModel,
        config: dict,
    ) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using track names.

        Args:
            device: Target device for tensors.
            model: Oracle model with ``target_names`` attribute.
            config: Target config dict.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """

        # Get model's track names
        if not hasattr(model, "target_names"):
            msg = (
                "Model does not have 'target_names' attribute. "
                "Track name-based configuration requires models trained with lightning "
                "or manually configured with target names."
            )
            logger.error(msg)
            raise ValueError(msg)

        all_track_names = model.target_names
        if isinstance(all_track_names, dict):
            # Multi-species model - use specified species
            species = config.get("species", "human")
            if species not in all_track_names:
                msg = f"Species '{species}' not found in model. Available: {list(all_track_names.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            all_track_names = all_track_names[species]

        logger.info(f"Model has {len(all_track_names)} tracks")

        track_targets = config.get("track_targets")
        target_names = config.get("target_names")
        if track_targets is not None and target_names is not None:
            msg = "Specify either track_targets or target_names, not both"
            logger.error(msg)
            raise ValueError(msg)

        targets_derived_from_model = target_names is not None
        if targets_derived_from_model:
            if self.generation_objective is None:
                msg = "target_names requires generation_objective because no target values are supplied"
                logger.error(msg)
                raise ValueError(msg)
            if not isinstance(target_names, (list, tuple)) or not target_names:
                msg = "target_names must be a non-empty list of track names"
                logger.error(msg)
                raise ValueError(msg)
            if any(not isinstance(name, str) or not name for name in target_names):
                msg = "target_names entries must be non-empty strings"
                logger.error(msg)
                raise ValueError(msg)
            if len(set(target_names)) != len(target_names):
                msg = "target_names must be unique"
                logger.error(msg)
                raise ValueError(msg)
            track_targets = {str(name): 0.0 for name in target_names}
        elif not track_targets:
            msg = "Specify track_targets or target_names in target_config"
            logger.error(msg)
            raise ValueError(msg)

        sparsity_mode = config.get("sparsity_mode", "ignore")
        default_value = config.get("default_value", 0.0)
        fuzzy_match = config.get("fuzzy_match", True)

        # Explicit competitors select a prediction axis while retaining original
        # model indices separately for records and subsequent oracle queries.
        selected_model_indices = None
        objective_track_names = all_track_names
        if "off_target_names" in config:
            from regrex.generating._composition import _named_competitors

            if not targets_derived_from_model or sparsity_mode != "zero" or fuzzy_match:
                msg = "off_target_names requires target_names, sparsity_mode='zero' and fuzzy_match=False"
                logger.error(msg)
                raise ValueError(msg)
            competitors = _named_competitors(target_names, config["off_target_names"], all_track_names)
            included = set(target_names) | set(competitors)
            selected_model_indices = [index for index, name in enumerate(all_track_names) if name in included]
            objective_track_names = [all_track_names[index] for index in selected_model_indices]

        # Create target vector
        assert isinstance(objective_track_names, list)
        y_bar, metadata = create_target_vector(
            track_spec=track_targets,
            all_track_names=objective_track_names,
            sparsity_mode=sparsity_mode,
            default_value=default_value,
            fuzzy_match=fuzzy_match,
        )

        resolved_indices = metadata["track_indices"]
        if len(set(resolved_indices)) != len(resolved_indices):
            collisions: dict[int, list[tuple[str, str]]] = {}
            requested_names = list(track_targets)
            resolved_names = metadata["track_names_resolved"]
            for requested, resolved, index in zip(requested_names, resolved_names, resolved_indices, strict=True):
                collisions.setdefault(index, []).append((requested, resolved))
            colliding_names = "; ".join(
                f"{requested!r} -> {resolved!r}"
                for matches in collisions.values()
                if len(matches) > 1
                for requested, resolved in matches
            )
            msg = (
                "Track names must resolve to distinct model tracks. "
                f"Colliding requested/resolved names: {colliding_names}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Move to device and add batch dimension
        y_bar = y_bar.to(device).unsqueeze(0)  # (1, n_tracks)

        target_tracks = metadata["selected_tracks"]
        metadata["on_target_prediction_indices"] = (
            list(range(len(resolved_indices))) if sparsity_mode == "ignore" else list(resolved_indices)
        )
        if selected_model_indices is not None:
            target_tracks = selected_model_indices
            metadata["selected_tracks"] = selected_model_indices
            metadata["track_indices"] = [selected_model_indices[index] for index in resolved_indices]
            metadata["n_total_tracks"] = len(all_track_names)
        if self.generation_objective is not None:
            metadata["targets_derived_from_model"] = targets_derived_from_model
            metadata["n_objective_tracks"] = y_bar.shape[1]

        if targets_derived_from_model:
            metadata["track_spec"] = {}
            metadata["signal_values"] = []
            logger.info(f"Selected {metadata['n_specified_tracks']} threshold-free objective tracks")
        else:
            logger.info(f"Configured targets for {metadata['n_specified_tracks']} tracks:")
            for name, value in track_targets.items():
                logger.info(f"  {name}: {value}")

        if sparsity_mode != "ignore":
            logger.info(f"Sparsity mode: {sparsity_mode} (default value: {default_value})")

        return target_tracks, y_bar, metadata

    def _prepare_target_from_indices(
        self, device: torch.device, config: dict, model: BaseModel
    ) -> tuple[list[int], torch.Tensor, dict]:
        """Resolve original-oracle indices, preserving their selected prediction order."""
        target_tracks = config.get("tracks")
        signals = config.get("signals")
        if target_tracks is None or signals is None:
            message = "Index-based targets require both tracks and signals."
            logger.error(message)
            raise ValueError(message)
        names = oracle_track_names(model, config.get("species", "human"))
        if isinstance(target_tracks, int) and not isinstance(target_tracks, bool):
            selected = list(range(target_tracks))
        else:
            selected = target_tracks

        error = None
        if not isinstance(selected, (list, tuple)) or not selected:
            error = "tracks must be a positive count or a nonempty list of oracle indices."
        elif any(isinstance(index, bool) or not isinstance(index, int) for index in selected):
            error = "Track indices must be integers; booleans are not track indices."
        elif any(index < 0 or index >= len(names) for index in selected):
            error = f"Track indices must be within [0, {len(names)})."
        elif len(set(selected)) != len(selected):
            error = "Track indices must be distinct."
        if error is not None:
            logger.error(error)
            raise ValueError(error)
        selected = list(selected)
        if len(signals) != len(selected):
            message = "signals must contain one value per selected oracle track, in the same order."
            logger.error(message)
            raise ValueError(message)
        resolved = [names[index] for index in selected]
        y_bar = torch.tensor(signals, device=device, dtype=torch.float32).unsqueeze(0)
        metadata = {
            "track_spec": dict(zip(resolved, signals, strict=True)),
            "track_indices": selected,
            "signal_values": signals,
            "selected_tracks": selected,
            "sparsity_mode": "ignore",
            "n_specified_tracks": len(selected),
            "n_total_tracks": len(names),
            "track_names_resolved": resolved,
            "on_target_prediction_indices": list(range(len(selected))),
        }
        if self.generation_objective is not None:
            metadata["targets_derived_from_model"] = False
            metadata["n_objective_tracks"] = len(selected)
        return selected, y_bar, metadata

    @staticmethod
    def _objective_on_target_indices(metadata: list[dict]) -> list[int]:
        """Resolve on-target positions in the concatenated oracle output."""
        on_target_indices: list[int] = []
        offset = 0
        for item in metadata:
            num_outputs = int(item["n_objective_tracks"])
            sparsity_mode = item.get("sparsity_mode", "ignore")
            if sparsity_mode == "ignore":
                local_indices = list(range(num_outputs))
            elif sparsity_mode == "zero":
                local_indices = [
                    int(index) for index in item.get("on_target_prediction_indices", item.get("track_indices", []))
                ]
            else:
                msg = f"generation_objective does not support sparsity_mode={sparsity_mode!r}"
                logger.error(msg)
                raise ValueError(msg)
            if any(index < 0 or index >= num_outputs for index in local_indices):
                msg = f"objective track indices must be within [0, {num_outputs - 1}]"
                logger.error(msg)
                raise ValueError(msg)
            on_target_indices.extend(offset + index for index in local_indices)
            offset += num_outputs
        return on_target_indices

    def generate(self, target_indices: int | list | None = None) -> dict[str, Any]:
        """Run the full Ledidi sequence-design workflow.

        Returns:
            Dict with original/designed sequences, predictions, history, etc.
            ``candidate_order`` says how ``designed_sequences`` is ordered:
            :data:`CANDIDATE_ORDER_RANK` when ``generation_objective`` scored every
            candidate and they are sorted best first, otherwise
            :data:`CANDIDATE_ORDER_SAMPLE` for draws in the order they were taken.
            The saved filenames and headers use the same word.
        """
        configured_device = self.device
        device = torch.device(
            configured_device if configured_device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logger.info("Device: %s", device)
        with execution_randomness(self.seed, device) as randomness:
            return self._generate(target_indices, randomness, device)

    def _generate(
        self, target_indices: int | list | None, randomness: dict[str, Any], device: torch.device
    ) -> dict[str, Any]:
        """Execute after the randomness contract has been captured."""
        logger.info("Starting sequence generation workflow...")

        # self.models and self.target_configs are already normalised to lists
        models = self.models
        configs = [dict(config) for config in self.target_configs]

        if len(models) != len(configs):
            msg = (
                f"Number of models ({len(models)}) must match number of target_configs ({len(configs)}). "
                "Pass either a single target_config (shared by all models) or one per model."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Resolve stochastic fill before the first oracle call. BaseModel's implicit
        # fill otherwise seeds from entropy, independently of the experiment streams.
        from regrex.utils.fill_strategies import FillConfig

        for index, (model, config) in enumerate(zip(models, configs, strict=True)):
            fill = _coerce_fill_config(config.get("fill"))
            if fill is None and isinstance(model, BaseModel):
                fill = FillConfig(strategy=config.get("padding_mode", "random"))
                config["padding_mode"] = "random"
            if fill is not None:
                config["fill"] = (
                    replace(fill, seed=stream_seed(randomness, f"oracle-{index}-fill")) if fill.seed is None else fill
                )

        # Move all models to device
        for i, m in enumerate(models):
            models[i] = m.to(device)
            models[i].eval()

        # Log GPU info
        if device.type == "cuda":
            n_gpus = torch.cuda.device_count()
            logger.info(f"Available GPUs: {n_gpus}")
            if n_gpus > 1:
                logger.info("Multi-GPU support will be enabled for oracle")
                # Suggest batch size for multi-GPU
                current_batch_size = self.method_params.get("batch_size", 16)
                if current_batch_size < n_gpus * 8:
                    suggested_batch_size = n_gpus * 16
                    logger.warning(
                        f"Current batch_size ({current_batch_size}) may be too small for {n_gpus} GPUs. "
                        f"Consider increasing to {suggested_batch_size} for better GPU utilization."
                    )

        X = provider_sequences(self.sequence_provider, randomness, "reference").to(device)  # natural sequence A
        source_mask = self.sequence_provider.get_content_mask()
        if source_mask is None:
            encoded_mask = torch.as_tensor(one_hot_to_indices(X.permute(0, 2, 1)) != PADDING_INDEX, device=device)
            if not encoded_mask.all():
                source_mask = encoded_mask
        if source_mask is not None:
            source_mask = source_mask.to(device)
        initialization = (
            X
            if self.initialization_sequence_provider is None
            else provider_sequences(self.initialization_sequence_provider, randomness, "initialization").to(device)
        )
        edit_accounting = EditAccounting(X, content_mask=source_mask)
        content_mask = edit_accounting.valid_position_mask.unsqueeze(0)
        edit_accounting.diagnostics(initialization, initialization)
        initialization.requires_grad = True

        design_length = X.shape[2]
        logger.info(f"Design sequence length: {design_length} bp")

        # Validate input_mask indices against actual sequence length
        input_mask = self.method_params.get("input_mask")
        if input_mask:
            oob = [i for i in input_mask if i < 0 or i >= design_length]
            if oob:
                msg = (
                    f"input_mask contains out-of-range indices for sequence length {design_length}. "
                    f"Out-of-bounds indices: {oob}"
                )
                logger.error(msg)
                raise ValueError(msg)

        # Build per-model oracles and prepare combined target
        per_model_oracles: list[DesignOracle] = []
        all_y_bars: list[torch.Tensor] = []
        all_metadata: list[dict] = []

        for model_i, config_i in zip(models, configs, strict=True):
            if "track_targets" in config_i or "target_names" in config_i:
                tracks_i, y_bar_i, meta_i = self._prepare_target_from_names(device, model=model_i, config=config_i)
            else:
                tracks_i, y_bar_i, meta_i = self._prepare_target_from_indices(device, config=config_i, model=model_i)

            per_model_oracles.append(
                DesignOracle(
                    model=model_i,
                    target_tracks=tracks_i,
                    reduce=config_i.get("reduce", "mean"),
                    padding_mode=config_i.get("padding_mode", "random"),
                    species=config_i.get("species", "human"),
                    fill=_coerce_fill_config(config_i.get("fill")),
                    source_mask=source_mask,
                )
            )
            all_y_bars.append(y_bar_i)
            all_metadata.append(meta_i)

        threshold_free_modes = [bool(metadata.get("targets_derived_from_model", False)) for metadata in all_metadata]
        if any(threshold_free_modes) and not all(threshold_free_modes):
            msg = (
                "generation_objective does not support mixing threshold-free target_names "
                "with valued target configurations across models"
            )
            logger.error(msg)
            raise ValueError(msg)

        sparsity_modes = {metadata.get("sparsity_mode", "ignore") for metadata in all_metadata}
        if self.generation_objective is not None and len(sparsity_modes) > 1:
            msg = "generation_objective does not support mixing sparsity_mode='ignore' and 'zero' across models"
            logger.error(msg)
            raise ValueError(msg)

        # Always wrap in MultiModelDesignOracle for uniform handling
        # (single model is just a list of length 1)
        if len(per_model_oracles) > 1:
            logger.info(f"Using {len(models)} models for multi-model oracle")
        oracle = MultiModelDesignOracle(per_model_oracles)
        if self.method == "gradabeam":
            from regrex.generating._gradabeam import validate_context

            validate_context(oracle)
        y_bar = torch.cat(all_y_bars, dim=1)  # (1, total_n_tracks)
        target_metadata: list[dict] = all_metadata

        # Wrap oracle with logging for real-time tracking
        oracle_wrapped: torch.nn.Module = oracle
        if wandb.run:
            oracle_wrapped = LoggingWrapper(
                oracle=oracle,
                original_sequence=X,
                content_mask=content_mask,
                log_every_n=10,  # Log every 10 forward passes
                log_sequences=True,
            )
            logger.info("Enabled real-time optimization logging")

        # Get original predictions (oracle handles padding)
        with torch.no_grad():
            y_orig = oracle(X).to(device)  # (1, n_tracks)
            y_initial = y_orig if self.initialization_sequence_provider is None else oracle(initialization).to(device)

        logger.info(f"Original predictions: {y_orig.squeeze().cpu().numpy()}")
        if self.initialization_sequence_provider is not None:
            logger.info(f"Initialization predictions: {y_initial.squeeze().cpu().numpy()}")

        # make sure y_bar is same shape as y_orig
        if y_bar.shape[1] != y_orig.shape[1]:
            msg = (
                f"Target shape {y_bar.shape} does not match oracle output shape {y_orig.shape}. "
                f"Check track specification."
            )
            logger.error(msg)
            raise ValueError(msg)

        objective = self.generation_objective
        targets_derived_from_model = False
        prepared_objective_loss = None
        if objective is not None:
            objective = objective.to(device)
            prepared_objective_loss = _PreparedObjectiveLoss(
                objective,
                baseline=y_initial,
                on_target_indices=self._objective_on_target_indices(target_metadata),
            )
            targets_derived_from_model = any(item.get("targets_derived_from_model", False) for item in target_metadata)

        if not targets_derived_from_model:
            logger.info(f"Target predictions: {y_bar.squeeze().cpu().numpy()}")

        # Ensure return_history is enabled for logging and instantiate loss functions
        method_params_with_history = self.method_params.copy()
        method_params_with_history.update(max_iter=self.max_iter, device=device)
        if self.method == "ledidi":
            method_params_with_history["return_history"] = True
            if prepared_objective_loss is not None:
                method_params_with_history["output_loss"] = prepared_objective_loss
            if self.loss_balance is not None:
                method_params_with_history["loss_balance"] = self.loss_balance

        # Keep optimizer iterations separate from W&B's monotonically increasing step.
        if wandb.run:
            wandb.run.define_metric("generation_realtime__*", step_metric="generation_realtime__iteration")

        # Create callback for real-time loss logging
        def loss_callback(
            iteration,
            input_loss,
            output_loss,
            total_loss,
            mean_edits,
            n_iter_wo_improvement,
            loss_diagnostics=None,
        ):
            """Callback to log losses and edit count in real-time during optimization."""
            if wandb.run:
                metrics = {
                    "generation_realtime__iteration": iteration,
                    "generation_realtime__input_loss": input_loss,
                    "generation_realtime__output_loss": output_loss,
                    "generation_realtime__total_loss": total_loss,
                    "generation_realtime__mean_edits": mean_edits,
                    "generation_realtime__patience_used": n_iter_wo_improvement,
                }
                if loss_diagnostics is not None:
                    metrics.update({f"generation_realtime__{name}": value for name, value in loss_diagnostics.items()})
                wandb.log(metrics)

        if self.method == "gradabeam":
            from regrex.generating._gradabeam import optimize_gradabeam

            X_bar, history = optimize_gradabeam(
                oracle,
                initialization,
                y_bar,
                objective=prepared_objective_loss,
                reference=X,
                content_mask=content_mask,
                protected_positions=input_mask or [],
                seed=self.seed,
                max_edits=self.max_edits,
                max_edit_fraction=self.hard_edit_budget_fraction,
                parameters=method_params_with_history,
                callback=loss_callback,
            )
            method_params_with_history = history["parameters"]
        else:
            logger.info(f"Running ledidi optimization on {design_length} bp sequence...")
            result = ledidi_with_callback(
                oracle_wrapped,
                initialization,
                y_bar,
                callback=loss_callback,
                edit_reference=X if self.initialization_sequence_provider is not None else None,
                content_mask=content_mask,
                **method_params_with_history,
            )

            # Handle result - ledidi (history is always returned now)
            if isinstance(result, list):
                # List format: check what's included based on params
                if self.method_params.get("return_designer", False):
                    X_bar, _, history = result  # X_bar, designers, history // not used atm tho
                else:
                    X_bar, history = result
            else:
                # Single tensor returned (shouldn't happen since we force return_history)
                X_bar = result
                history = None
        X_bar = X_bar.to(device)
        hard_budget: HardEditBudget | None
        X_bar, hard_budget = edit_accounting.apply_hard_budget(
            X_bar,
            self.hard_edit_budget_fraction,
            max_edits=self.max_edits,
        )

        # Log how many sequences were generated
        n_sequences = X_bar.shape[0]
        if n_sequences > 1:
            logger.info(f"Generated {n_sequences} sequences (keeping all)")

        logger.info(f"Optimized sequence shape: {X_bar.shape}")

        # Get final predictions in batches to avoid OOM for large models/many sequences
        inference_batch_size = self.method_params.get("batch_size", 16)
        if not isinstance(inference_batch_size, int) or inference_batch_size <= 0:
            msg = f"method_params.batch_size must be a positive int, got {inference_batch_size!r}"
            logger.error(msg)
            raise ValueError(msg)

        with torch.inference_mode():
            y_hat = torch.cat(
                [oracle(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                dim=0,
            )

        # Scoring finished candidates and putting them in an order live in
        # regrex.generating.evaluation. The objective stays here because it is what
        # Ledidi optimized; judging the result of that optimization is a separate job.
        scores = None
        # Without an objective nothing scores the candidates, so they stay in draw order.
        candidate_order = CANDIDATE_ORDER_SAMPLE
        candidate_ranking = None
        if prepared_objective_loss is not None:
            scores = score_candidates(
                prepared_objective_loss,
                y_hat,
                y_bar,
                loss_balance=self.loss_balance,
                edit_fractions=(
                    None
                    if self.loss_balance is None
                    else edit_accounting.edit_counts(X_bar).to(y_hat.dtype) / design_length
                ),
            )
            candidate_order = CANDIDATE_ORDER_RANK
            ranking = rank_candidates(scores)
            # Keep the permutation: sorting otherwise discards which draw each
            # candidate came from, and that is the only order that never changes.
            candidate_ranking = ranking.detach().cpu()
            X_bar, y_hat, scores, hard_budget = reorder(
                ranking,
                sequences=X_bar,
                predictions=y_hat,
                scores=scores,
                budget=hard_budget,
            )

        objective_losses = None if scores is None else scores.objective_losses
        objective_component_losses = None if scores is None else scores.component_losses
        candidate_loss_contributions = None if scores is None else scores.contributions

        leader = "best" if candidate_order == CANDIDATE_ORDER_RANK else f"{CANDIDATE_ORDER_SAMPLE} 1"
        logger.info(f"Final predictions ({leader}): {y_hat[0].squeeze().cpu().numpy()}")
        if y_hat.shape[0] > 1:
            logger.info(f"All {y_hat.shape[0]} final predictions, ordered by {candidate_order}:")
            for i in range(y_hat.shape[0]):
                logger.info(f"  {candidate_order} {i + 1}: {y_hat[i].cpu().numpy()}")

        # Package results
        improvements = y_hat - y_orig

        # Compute all-track predictions if needed
        all_predictions_original = None
        all_predictions_designed = None
        if all(oracle.target_tracks is None for oracle in per_model_oracles):
            # Oracles already return all model tracks
            all_predictions_original = y_orig
            all_predictions_designed = y_hat
        elif self.log_all_predictions and len(models) == 1:
            # Need separate oracle call for all tracks (single-model only)
            per_model_track_names = self._get_all_track_names()
            if any(per_model_track_names):
                oracle_all = DesignOracle(
                    model=models[0],
                    target_tracks=None,
                    reduce=configs[0].get("reduce", "mean"),
                    padding_mode=configs[0].get("padding_mode", "random"),
                    species=configs[0].get("species", "human"),
                    fill=_coerce_fill_config(configs[0].get("fill")),
                    source_mask=source_mask,
                )
                # Reporting all tracks must use the same experimental context,
                # including unseeded fills captured by the optimization oracle.
                oracle_all._fill_template = per_model_oracles[0]._fill_template
                with torch.no_grad():
                    all_predictions_original = oracle_all(X).to(device)
                    all_predictions_designed = torch.cat(
                        [oracle_all(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                        dim=0,
                    )
                logger.info(f"Computed all-track predictions: {all_predictions_designed.shape}")

        # Report cumulative edits from A and stage-local edits from B.
        n_sequences = X_bar.shape[0]
        edit_diagnostics = edit_accounting.diagnostics(initialization, X_bar)
        edit_counts = edit_diagnostics.cumulative_counts.cpu()
        designed_indices = X_bar.argmax(dim=1).cpu()  # (n_seqs, design_length)
        logger.info(f"Edit counts vs original: {edit_counts.numpy()}")

        # Compute sequence composition
        original_stats = compute_sequence_stats(X)
        designed_stats = [compute_sequence_stats(X_bar[i]) for i in range(n_sequences)]
        logger.info(f"Original GC content: {original_stats['gc_content']:.3f}")
        for i, ds in enumerate(designed_stats):
            logger.info(f"  Designed {i + 1} GC content: {ds['gc_content']:.3f}")

        # Compute pairwise edit counts between designed sequences
        pairwise_edit_counts = None
        if n_sequences > 1:
            pairwise_edit_counts = torch.zeros(n_sequences, n_sequences, dtype=torch.long)
            for i in range(n_sequences):
                for j in range(i + 1, n_sequences):
                    edits = (designed_indices[i] != designed_indices[j]).sum().item()
                    pairwise_edit_counts[i, j] = edits
                    pairwise_edit_counts[j, i] = edits

        # Extract sequence snapshots if logging wrapper was used
        sequence_snapshots = None
        if isinstance(oracle_wrapped, LoggingWrapper):
            sequence_snapshots = oracle_wrapped.sequence_snapshots
            logger.info(f"Captured {len(sequence_snapshots)} sequence snapshots during optimization")

        # Read after the optimization, not before: an oracle materializes its window
        # on the first forward pass, and holds that one for the rest of the run.
        fill_context = oracle.fill_context() if self.record_fill_context else None

        results = {
            "prediction_track_names": self._prediction_track_names(per_model_oracles),
            "original_sequences": X,
            "initialization_sequences": initialization,
            "designed_sequences": X_bar,
            "fill_context": fill_context,
            "candidate_order": candidate_order,
            "candidate_ranking": candidate_ranking,
            "original_predictions": y_orig,
            "initialization_predictions": y_initial,
            "designed_predictions": y_hat,
            "target_predictions": None if targets_derived_from_model else y_bar,
            "improvements": improvements,
            "stage_improvements": y_hat - y_initial,
            "all_predictions_original": all_predictions_original,
            "all_predictions_designed": all_predictions_designed,
            "edit_counts": edit_counts,
            "cumulative_edit_counts": edit_counts,
            "cumulative_edit_fractions": edit_diagnostics.cumulative_fractions.cpu(),
            "stage_edit_counts": edit_diagnostics.stage_counts.cpu(),
            "stage_edit_fractions": edit_diagnostics.stage_fractions.cpu(),
            "pairwise_edit_counts": pairwise_edit_counts,
            "original_stats": original_stats,
            "designed_stats": designed_stats,
            "optimization_history": history,
            "sequence_snapshots": sequence_snapshots,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "initialization_sequence_metadata": (
                None
                if self.initialization_sequence_provider is None
                else self.initialization_sequence_provider.get_metadata()
            ),
            "target_metadata": target_metadata,
            "model_info": {
                "design_length": design_length,
                "model_class": [m.__class__.__name__ for m in self.models],
            },
            "method": self.method,
            "content_mask": content_mask,
            "method_stop_reason": history.get("stop_reason") if isinstance(history, dict) else None,
            "generation_params": {
                "method": self.method,
                "max_iter": self.max_iter,
                "device": str(device),
                "max_edits": self.max_edits,
                "seed": self.seed,
                "target_configs": configs,
                "randomness": randomness,
                "method_params": {
                    key: value for key, value in method_params_with_history.items() if key not in {"max_iter", "device"}
                },
                "hard_edit_budget_fraction": self.hard_edit_budget_fraction,
            },
        }

        if hard_budget is not None:
            results["hard_edit_budget"] = {
                "fraction": hard_budget.fraction,
                "max_edits": hard_budget.max_edits,
                "allowance": hard_budget.allowance,
                "candidate_counts": hard_budget.candidate_counts.cpu(),
                "feasible": hard_budget.feasible.cpu(),
                "retained_indices": hard_budget.retained_indices.cpu(),
            }
        else:
            results["hard_edit_budget"] = None

        if objective_losses is not None:
            results["targets_derived_from_model"] = targets_derived_from_model
            results["objective_losses"] = objective_losses
            results["objective_component_losses"] = objective_component_losses
            # The number the candidates were actually ordered by. It equals the
            # objective loss only when no composition priced edits in, so it is
            # reported rather than left to be re-derived from the other two.
            results["candidate_ranking_loss"] = scores.ranking_loss
        if candidate_loss_contributions is not None:
            results["candidate_loss_contributions"] = candidate_loss_contributions
        if self.loss_balance is not None:
            results["generation_params"]["loss_balance"] = {
                "output_weight": self.loss_balance.output_weight,
                "edit_budget_fraction": self.loss_balance.edit_budget_fraction,
            }

        logger.info("Generation complete!")
        logger.info(f"  Per-track improvements: {improvements.squeeze().cpu().numpy()}")
        for i in range(n_sequences):
            edit_pct = 100.0 * edit_counts[i].item() / design_length
            logger.info(f"  Seq {i + 1}: {edit_counts[i].item()} edits ({edit_pct:.1f}% of {design_length} bp)")

        # The entry-state digest identifies stochastic execution; the realized values
        # also distinguish providers/models with independently owned random generators.
        results["generation_params"]["realization"] = content_fingerprint(
            {
                "sequences": results["designed_sequences"],
                "predictions": results["designed_predictions"],
            }
        )
        # Save sequences to disk
        save_paths = self._save_sequences(results)
        save_paths.update(self._save_run_record(results, produced=save_paths))
        results["save_paths"] = save_paths
        for run_index, run_history in enumerate(self._history_runs(history)):
            self._log_optimization_history(run_history, run_index=run_index)
        if wandb.run:
            self.log_results(results)

        return results

    def _compute_target(
        self, y_orig: torch.Tensor, target_improvement: torch.Tensor, target_indices=None
    ) -> torch.Tensor:
        return y_orig + target_improvement

    def _one_hot_to_sequences(self, one_hot_tensor: torch.Tensor) -> list[str]:
        """Convert batch of one-hot tensors to list of nucleotide strings.

        Decoded through indices, so a column the design never set stays what it is:
        an all-zero column is ``N`` and a uniform column is padding, and taking the
        argmax reads both as ``A``. A run that protected every position would
        otherwise be reported as a sequence of adenines it never produced.

        Args:
            one_hot_tensor: (B, 4, L) tensor

        Returns:
            List of nucleotide sequence strings
        """
        return _sequences_from_one_hot(one_hot_tensor)

    def _get_all_track_names(self, *, qualify_duplicates: bool = False) -> list[list[str]]:
        """Get track names from every model for the configured species.

        Returns one inner list per model so that per-model namespaces stay
        separate.  Callers that need a flat list can use
        ``[n for names in result for n in names]``.

        Returns:
            List of per-model track-name lists.

        Raises:
            ValueError: If any model does not expose ``target_names``.
        """
        per_model_names: list[list[str]] = []
        for model, config in zip(self.models, self.target_configs, strict=True):
            if not hasattr(model, "target_names"):
                msg = (
                    f"Model {model.__class__.__name__} does not have 'target_names' attribute. "
                    "All models must expose target_names for track-name resolution."
                )
                logger.error(msg)
                raise ValueError(msg)
            names = model.target_names
            if isinstance(names, dict):
                species = config.get("species", "human")
                names = names.get(species, [])
            per_model_names.append(list(names))
        if qualify_duplicates and any(
            count > 1 for count in Counter(name for names in per_model_names for name in names).values()
        ):
            return [[f"model_{index + 1}/{name}" for name in names] for index, names in enumerate(per_model_names)]
        return per_model_names

    def _prediction_track_names(self, oracles: Sequence[DesignOracle]) -> list[str] | None:
        """Name the prediction axis the way the oracles actually produce it.

        Each oracle contributes the tracks it was *asked* for, in that order —
        not every track its model predicts. A run designing for ``cellC`` alone
        records a one-column prediction, so handing the writer the model's whole
        track list made the count disagree and the column reopen as ``track0``,
        losing the biological label the run was about.

        A name two oracles both predict is qualified with the oracle it came
        from: those are different numbers from different models, and one column
        cannot stand for both.

        Returns ``None`` when a model names no tracks at all, so positional
        labels stay the honest answer rather than a half-invented one.
        """
        per_oracle: list[list[str]] = []
        for oracle, names in zip(oracles, self._get_all_track_names(qualify_duplicates=True), strict=True):
            if not names:
                return None
            selected = names if oracle.target_tracks is None else [names[index] for index in oracle.target_tracks]
            per_oracle.append([str(name) for name in selected])

        return [name for names in per_oracle for name in names]

    @staticmethod
    def _aggregate_metadata(target_metadata: list[dict]) -> dict:
        """Aggregate per-model metadata dicts into a combined view.

        Concatenates biological names, prediction positions and signal values
        across models. Original oracle indices remain in each model's metadata;
        differing policies are reported as ``mixed``.

        Returns:
            Combined reporting metadata with prediction_indices in the concatenated
            prediction axis; per-oracle track_indices remain original-oracle indices.
        """
        track_names_resolved: list[str] = []
        prediction_indices: list[int] = []
        signal_values: list[float] = []
        track_spec: dict = {}
        modes = {meta["sparsity_mode"] for meta in target_metadata}
        sparsity_mode = next(iter(modes)) if len(modes) == 1 else "mixed" if modes else "ignore"
        offset = 0

        for meta in target_metadata:
            names = meta.get("track_names_resolved")
            if names:
                track_names_resolved.extend(names)
            indices = meta["on_target_prediction_indices"]
            # Offset indices so they refer to the concatenated prediction vector
            prediction_indices.extend(idx + offset for idx in indices)
            sigs = meta.get("signal_values", [])
            signal_values.extend(sigs)
            spec = meta.get("track_spec", {})
            track_spec.update(spec)
            selected = meta["selected_tracks"]
            offset += len(selected) if selected is not None else meta["n_total_tracks"]

        return {
            "track_names_resolved": track_names_resolved or None,
            "prediction_indices": prediction_indices,
            "signal_values": signal_values,
            "track_spec": track_spec,
            "sparsity_mode": sparsity_mode,
            "n_specified_tracks": sum(m.get("n_specified_tracks", 0) for m in target_metadata),
            "n_total_tracks": sum(meta["n_total_tracks"] for meta in target_metadata),
            "n_prediction_tracks": offset,
        }

    @classmethod
    def _history_runs(cls, history: object) -> list[dict[str, Any]]:
        """Flatten histories produced by targets and repeated Ledidi runs."""
        if isinstance(history, dict):
            return [history]
        if isinstance(history, list):
            return [run for item in history for run in cls._history_runs(item)]
        return []

    def _save_optimization_trajectories(self, history: object) -> list[Path]:
        """Persist sampled Ledidi trajectories as compressed NumPy archives."""
        runs = [run for run in self._history_runs(history) if run.get("trajectory")]
        paths: list[Path] = []
        for run_index, run in enumerate(runs):
            trajectory = run["trajectory"]
            component_names = sorted(trajectory[0].get("component_losses", {}))
            arrays: dict[str, np.ndarray] = {
                "iterations": np.asarray([entry["iteration"] for entry in trajectory], dtype=np.int64),
                "best_sample_index": np.asarray([entry["best_sample_index"] for entry in trajectory], dtype=np.int64),
                "sequence_indices": np.stack([entry["sequence_indices"].numpy() for entry in trajectory]).astype(
                    np.int8
                ),
                "sampled_sequence_indices": np.stack(
                    [entry["sampled_sequence_indices"].numpy() for entry in trajectory]
                ).astype(np.int8),
                "nucleotide_probabilities": np.stack(
                    [entry["nucleotide_probabilities"].numpy() for entry in trajectory]
                ).astype(np.float32),
                "weights": np.stack([entry["weights"].numpy() for entry in trajectory]).astype(np.float32),
                "batch_input_loss": np.asarray([entry["batch_input_loss"] for entry in trajectory], dtype=np.float32),
                "batch_output_loss": np.asarray([entry["batch_output_loss"] for entry in trajectory], dtype=np.float32),
                "batch_total_loss": np.asarray([entry["batch_total_loss"] for entry in trajectory], dtype=np.float32),
                "input_loss": np.asarray([entry["input_loss"] for entry in trajectory], dtype=np.float32),
                "sampled_input_loss": np.stack([entry["sampled_input_loss"].numpy() for entry in trajectory]).astype(
                    np.float32
                ),
                "output_loss": np.asarray([entry["output_loss"] for entry in trajectory], dtype=np.float32),
                "sampled_output_loss": np.stack([entry["sampled_output_loss"].numpy() for entry in trajectory]).astype(
                    np.float32
                ),
                "edit_count": np.asarray([entry["edit_count"] for entry in trajectory], dtype=np.int64),
                "sampled_edit_count": np.stack([entry["sampled_edit_count"].numpy() for entry in trajectory]).astype(
                    np.int64
                ),
                "total_loss": np.asarray([entry["total_loss"] for entry in trajectory], dtype=np.float32),
                "sampled_total_loss": np.stack([entry["sampled_total_loss"].numpy() for entry in trajectory]).astype(
                    np.float32
                ),
            }
            scalar_loss_fields = tuple(f"batch_{name}" for name in _LOSS_DIAGNOSTIC_NAMES) + _LOSS_DIAGNOSTIC_NAMES
            sampled_loss_fields = tuple(f"sampled_{name}" for name in _LOSS_DIAGNOSTIC_NAMES)
            for field in scalar_loss_fields:
                if field in trajectory[0]:
                    arrays[field] = np.asarray([entry[field] for entry in trajectory], dtype=np.float32)
            for field in sampled_loss_fields:
                if field in trajectory[0]:
                    arrays[field] = np.stack([entry[field].numpy() for entry in trajectory]).astype(np.float32)
            for name in component_names:
                arrays[f"component__{name}"] = np.asarray(
                    [entry["component_losses"][name] for entry in trajectory],
                    dtype=np.float32,
                )
                arrays[f"sampled_component__{name}"] = np.stack(
                    [entry["sampled_component_losses"][name].numpy() for entry in trajectory]
                ).astype(np.float32)

            suffix = "" if len(runs) == 1 else f"_run{run_index + 1}"
            output_path = self.output_path / f"optimization_trajectory{suffix}.npz"
            np.savez_compressed(output_path, **cast(dict[str, Any], arrays))
            paths.append(output_path)
            logger.info(f"Saved optimization trajectory to {output_path}")
        return paths

    def _record_config(self, results: dict[str, Any]) -> dict[str, Any]:
        """Return the configuration to record for this run.

        A run composed by the CLI records the configuration Hydra composed. A run
        constructed directly has no such document, so what is recorded has to be
        assembled from what decided the design: the generation parameters, the
        objective that ranked the candidates, the sequences the run started from
        and the weights its oracles carried. Descriptive metadata alone is not
        enough — two runs starting from different sequences, or scored by different
        objectives, would otherwise share one identity and merge in a collection.

        ``replay`` states what this record cannot reconstruct, rather than leaving
        a reader to infer that from what is missing.

        Whichever document is recorded, it carries the canonical settings block
        under :data:`SETTINGS_KEY`. That block is what a reader reads: the two
        paths spell their own documents differently, so describing a run from
        either one means describing it from something neither of them invented.
        """
        if self.run_config is not None:
            config = dict(self.run_config)
            if SETTINGS_KEY in config:
                config["generation_provenance"] = config[SETTINGS_KEY]
            config[SETTINGS_KEY] = self._composed_settings(results)
            return config
        config = dict(results["generation_params"])
        config[SETTINGS_KEY] = self._composed_settings(results)
        config["model_info"] = results["model_info"]
        config["sequence_metadata"] = results["sequence_metadata"]
        config["generation_objective"] = self.generation_objective
        config["initialization_sequence_metadata"] = results["initialization_sequence_metadata"]
        config["replay"] = {
            "source": "direct",
            "unavailable": [
                "models: borrowed live modules, identified here by a digest of their weights, not by a "
                "configuration that could rebuild them",
                "sequence_provider: identified by the sequences it served, not by a configuration",
            ],
        }
        return config

    def _composed_settings(self, results: dict[str, Any]) -> dict[str, Any]:
        """The canonical settings block for this run; see :func:`composed_settings`."""
        supplied = (self.run_config or {}).get(SETTINGS_KEY, {})
        declared_oracles = supplied.get("oracles", []) if isinstance(supplied, Mapping) else []
        declarations = [entry.get("checkpoint") for entry in declared_oracles]
        source_index = 0
        content_mask = None
        if isinstance(self.sequence_provider, SequenceDataProvider):
            source_index = self.sequence_provider.index
            content_mask = self.sequence_provider.seq_data[source_index].content_mask[0]
        settings = composed_settings(
            method=self.method,
            models=self.models,
            target_configs=results["generation_params"]["target_configs"],
            target_metadata=results["target_metadata"],
            declarations=declarations,
            objective=self.generation_objective,
            sequences=getattr(self.sequence_provider, "seq_data", results.get("original_sequences")),
            initialization=results.get("initialization_sequences"),
            index=source_index,
            content_mask=content_mask,
        )
        # Persist values, including large track vectors, rather than tensor digests.
        settings["prediction_track_names"] = results["prediction_track_names"]
        settings["original_predictions"] = results["original_predictions"].detach().cpu().tolist()
        settings["initialization_predictions"] = results["initialization_predictions"].detach().cpu().tolist()
        # Reference and initialization digests can use different encodings, so
        # unequal digests alone cannot tell a reader whether this run was staged.
        settings["input"]["separate_initialization"] = self.initialization_sequence_provider is not None
        parameters = results["generation_params"]
        settings["max_iter"] = parameters["max_iter"]
        settings["device"] = parameters["device"]
        settings["method_params"] = parameters["method_params"]
        settings["max_edits"] = parameters["max_edits"]
        settings["hard_edit_budget_fraction"] = parameters["hard_edit_budget_fraction"]
        settings["loss_balance"] = parameters.get("loss_balance")
        settings["randomness"] = parameters["randomness"]
        settings["realization"] = results["generation_params"]["realization"]

        source_selection = getattr(self.sequence_provider, "source_selection", None)
        if source_selection is not None:
            settings["input"]["source_selection"] = source_selection
        return settings

    @staticmethod
    def _wandb_pointer() -> dict[str, Any] | None:
        """Identify the active W&B run, if any, as ids rather than a live object."""
        run = wandb.run
        if run is None:
            return None
        pointer = {"run_id": run.id, "project": run.project, "entity": run.entity}
        url = getattr(run, "url", None)
        if url:
            pointer["url"] = url
        return pointer

    def _save_run_record(self, results: dict[str, Any], *, produced: Mapping[str, Any]) -> dict[str, str]:
        """Write the durable record of this run beside the FASTA report.

        Runs after the sequences are saved, so a failure here cannot cost a
        completed design: the FASTA and candidate files are already on disk. It
        is deliberately not guarded — a reproducibility record that goes missing
        without saying so is worse than a visible failure.
        """
        config = self._record_config(results)
        run_id = run_id_for(config)
        # The names of the axis the run predicted on, which is the tracks each
        # oracle was asked for — not every track the models can predict.
        track_names = results.get("prediction_track_names")

        written = write_run_record(
            self.output_path,
            config=config,
            run_id=run_id,
            candidates=build_candidate_table(results, run_id=run_id, track_names=track_names),
            loss_history=build_loss_history(results),
            wandb_info=self._wandb_pointer(),
            fill_context=results.get("fill_context"),
            also_produced=[str(path) for path in _flat_paths(produced)],
        )
        results["run_id"] = run_id
        return {f"record_{name}": str(path) for name, path in written.items()}

    def _save_sequences(
        self,
        results: dict[str, Any],
    ):
        """Save designed sequences to simple text files.

        Candidate files are named for how they are ordered: ``designed_sequence_rank{i}.txt``
        only when ``results["candidate_order"]`` is :data:`CANDIDATE_ORDER_RANK`, and
        ``designed_sequence_sample{i}.txt`` otherwise. A single candidate keeps the plain
        ``designed_sequence.txt`` name.

        Args:
            results: Results dictionary from generate()
        """

        self.output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving sequences to {self.output_path}...")

        # Convert sequences to strings
        original_seq = self._one_hot_to_sequences(results["original_sequences"])[0]
        designed_seqs = self._one_hot_to_sequences(results["designed_sequences"])
        n_designed = len(designed_seqs)
        targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
        # Unranked is the honest default: only a generation objective can order candidates.
        candidate_order = results.get("candidate_order", CANDIDATE_ORDER_SAMPLE)
        order_label = candidate_order.capitalize()

        # Save original sequence
        original_path = self.output_path / "original_sequence.txt"
        with open(original_path, "w") as f:
            orig_pred = results["original_predictions"].squeeze().cpu().numpy()
            f.write(f"# Original Sequence (prediction: {orig_pred})\n")
            f.write(original_seq + "\n")

        logger.info(f"Saved original sequence to {original_path}")

        # Save designed sequences (one file per sequence if multiple)
        designed_paths = []
        for i, designed_seq in enumerate(designed_seqs):
            suffix = "" if n_designed == 1 else f"_{candidate_order}{i + 1}"
            designed_path = self.output_path / f"designed_sequence{suffix}.txt"

            with open(designed_path, "w") as f:
                des_pred = (
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )
                improvements = (
                    results["improvements"][i].cpu().numpy()
                    if n_designed > 1
                    else results["improvements"].squeeze().cpu().numpy()
                )

                f.write(f"# Designed Sequence ({order_label} {i + 1}/{n_designed})\n")
                f.write(f"# Prediction: {des_pred}\n")
                if not targets_derived_from_model:
                    target_pred = results["target_predictions"].squeeze().cpu().numpy()
                    f.write(f"# Target: {target_pred}\n")
                f.write(f"# Improvement: {improvements}\n")
                f.write(designed_seq + "\n")

            designed_paths.append(designed_path)
            logger.info(f"Saved designed sequence ({order_label} {i + 1}/{n_designed}) to {designed_path}")

        # Save sequence evolution if snapshots available
        if results.get("sequence_snapshots"):
            evolution_path = self.output_path / "sequence_evolution.txt"
            with open(evolution_path, "w") as f:
                f.write("# Sequence Evolution Throughout Optimization\n")
                f.write("# Format: [call_count] [n_edits] [prediction] sequence\n\n")

                for snapshot in results["sequence_snapshots"]:
                    seq = self._one_hot_to_sequences(snapshot["sequence"])[0]
                    f.write(f"[{snapshot['call_count']}] ")
                    f.write(f"[edits: {int(snapshot['n_edits'])}] ")
                    f.write(f"[pred: {snapshot['prediction']:.4f}] ")
                    f.write(seq + "\n")

            logger.info(f"Saved {len(results['sequence_snapshots'])} sequence snapshots to {evolution_path}")

        # Also save as FASTA for convenience
        target_metadata = results.get("target_metadata", [])
        agg_meta = self._aggregate_metadata(target_metadata)
        track_spec = agg_meta["track_spec"]
        track_names_resolved = agg_meta["track_names_resolved"]
        track_indices = agg_meta["prediction_indices"]
        sparsity_mode = agg_meta["sparsity_mode"]
        per_model_track_names = self._get_all_track_names()
        all_track_names_flat = [name for names in per_model_track_names for name in names]
        qualified_track_names = self._get_all_track_names(qualify_duplicates=True)
        if qualified_track_names != per_model_track_names:
            all_track_names_flat = [name for names in qualified_track_names for name in names]
            track_names_resolved = [
                qualified_track_names[model_index][track_index]
                for model_index, metadata in enumerate(target_metadata)
                for track_index in metadata["track_indices"]
            ]
            track_spec = {
                qualified_track_names[model_index][track_index]: signal
                for model_index, metadata in enumerate(target_metadata)
                if metadata["signal_values"]
                for track_index, signal in zip(metadata["track_indices"], metadata["signal_values"], strict=True)
            }

        fasta_path = self.output_path / "sequences.fasta"
        with open(fasta_path, "w") as f:
            # Header: all track names from the oracle model
            if all_track_names_flat:
                label = "track names" if targets_derived_from_model else "target names"
                f.write(f">{label}: {', '.join(all_track_names_flat)}\n")

            # What "designed seq i" means for this file: a ranking or a draw order.
            f.write(f">candidate order: {candidate_order}\n")

            # Original sequence
            f.write(">original sequence\n")
            f.write(original_seq + "\n")

            # Write all designed sequences with predictions
            for i, designed_seq in enumerate(designed_seqs):
                des_pred = np.atleast_1d(
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )

                # Use track-aware header formatting if metadata available
                if track_names_resolved and (track_spec or targets_derived_from_model):
                    # Main header with targeted tracks
                    if targets_derived_from_model:
                        suffix = " & suppress competing tracks" if sparsity_mode == "zero" else ""
                        names = ", ".join(track_names_resolved)
                        header = f"designed seq {i + 1} | selected tracks: {names}{suffix}"
                    else:
                        header = format_fasta_header(
                            seq_id=i + 1,
                            track_spec=track_spec,
                            track_names_resolved=track_names_resolved,
                            sparsity_mode=sparsity_mode,
                        )
                    f.write(f">{header}\n")

                    # Optimized predictions: actual predictions for targeted tracks
                    opt_preds_parts = []
                    for j, name in enumerate(track_names_resolved):
                        if track_indices:
                            pred_val = float(des_pred[track_indices[j]])
                        else:
                            pred_val = float(des_pred[j])
                        opt_preds_parts.append(f"{name}: {pred_val:.2f}")
                    f.write(f">optimized_predictions: {', '.join(opt_preds_parts)}\n")

                    # All predictions (optional, controlled by log_all_predictions)
                    if self.log_all_predictions and results.get("all_predictions_designed") is not None:
                        all_preds = results["all_predictions_designed"]
                        all_preds_vec = (
                            all_preds[i].cpu().numpy() if all_preds.shape[0] > 1 else all_preds.squeeze().cpu().numpy()
                        )
                        all_preds_str = ", ".join(f"{v:.2f}" for v in all_preds_vec)
                        f.write(f">all_predictions: {all_preds_str}\n")

                    # Edit count
                    if results.get("edit_counts") is not None:
                        edit_count = results["edit_counts"][i].item()
                        seq_len = len(designed_seq)
                        edit_pct = 100.0 * edit_count / seq_len
                        f.write(f">edits: {int(edit_count)} ({edit_pct:.1f}% of {seq_len} bp)\n")

                else:
                    # Legacy format
                    improvements_vec = (
                        results["improvements"][i].cpu() if n_designed > 1 else results["improvements"].squeeze().cpu()
                    )
                    order_suffix = f" | {candidate_order}={i + 1}/{n_designed}" if n_designed > 1 else ""
                    header = f"designed{order_suffix} | prediction={des_pred} | improvement={improvements_vec.numpy()}"
                    f.write(f">{header}\n")

                f.write(designed_seq + "\n")

        logger.info(f"Saved FASTA to {fasta_path}")
        trajectory_paths = self._save_optimization_trajectories(results.get("optimization_history"))
        logger.info("Sequence saving complete!")

        return {
            "original": str(original_path),
            "designed": [str(p) for p in designed_paths],
            "fasta": str(fasta_path),
            "trajectory": [str(path) for path in trajectory_paths],
            "evolution": str(self.output_path / "sequence_evolution.txt")
            if results.get("sequence_snapshots")
            else None,
        }

    def _log_summary_stats(self, results: dict[str, Any]):
        improvements = results["improvements"].squeeze().cpu().numpy()
        logger.info("Generation Summary:")
        logger.info(f"  Improvement: {improvements}")

    def _log_optimization_history(self, history: dict[str, Any], *, run_index: int = 0):
        """Log the complete optimization trajectory to wandb."""

        if not wandb.run or not history:
            return

        logger.info("Logging optimization history to W&B...")

        wandb.run.define_metric("generation__*", step_metric="generation__iteration")

        # Log each iteration's metrics
        mean_edits_list = history.get("mean_edits", [])
        for i, (input_loss, output_loss, total_loss) in enumerate(
            zip(history["input_loss"], history["output_loss"], history["total_loss"], strict=False)
        ):
            entry = {
                "generation__iteration": i + 1,
                "generation__optimization_run": run_index,
                "generation__input_loss": input_loss,
                "generation__output_loss": output_loss,
                "generation__total_loss": total_loss,
            }
            for field in _LOSS_DIAGNOSTIC_NAMES:
                values = history.get(field, [])
                if i < len(values):
                    entry[f"generation__{field}"] = values[i]
            if i < len(mean_edits_list):
                entry["generation__mean_edits"] = mean_edits_list[i]
            for name, values in history.get("component_losses", {}).items():
                if i < len(values):
                    entry[f"generation__component_loss__{name}"] = values[i]
            wandb.log(entry)

        logger.info(f"Logged {len(history['input_loss'])} optimization steps")

    def _analyze_sequence_changes(self, original_seq, designed_seq, sequence_snapshots=None):
        """Analyze which positions changed during optimization."""

        original_seq = original_seq.detach().cpu()
        designed_seq = designed_seq.detach().cpu()
        edit_accounting = EditAccounting(original_seq)
        orig_indices = edit_accounting.discrete_indices(original_seq)[0]
        designed_indices = edit_accounting.discrete_indices(designed_seq)[0]
        changed_mask = (orig_indices != designed_indices) & edit_accounting.valid_position_mask
        changed_positions = torch.nonzero(changed_mask, as_tuple=False).flatten()

        changes = {
            "n_changes": int(edit_accounting.edit_counts(designed_seq)[0].item()),
            "positions": changed_positions.cpu().tolist(),
            "changes_per_position": changed_mask.to(torch.int).cpu().tolist(),
        }

        if sequence_snapshots:
            mutation_frequency = torch.zeros_like(orig_indices)
            for snapshot in sequence_snapshots:
                snapshot_sequence = snapshot["sequence"].detach().cpu()
                if snapshot_sequence.ndim == 2:
                    snapshot_sequence = snapshot_sequence.unsqueeze(0)
                snap_indices = edit_accounting.discrete_indices(snapshot_sequence)[0]
                mutation_frequency += ((snap_indices != orig_indices) & edit_accounting.valid_position_mask).to(
                    mutation_frequency.dtype
                )

            mutation_frequency_array = mutation_frequency.cpu().numpy()
            changes["mutation_frequency"] = mutation_frequency_array.tolist()
            changes["most_mutated_positions"] = np.argsort(mutation_frequency_array)[-10:].tolist()

        return changes

    def _display_track_names(self, target_metadata: list[dict], sparsity_mode: str, n_tracks: int) -> list[str]:
        """Name the ``n_tracks`` prediction columns model by model, in output order.

        Sparse (``"ignore"``) outputs hold only each model's selected tracks, named by
        ``track_names_resolved`` or, for index-based targets, by looking each model's
        ``selected_tracks`` up in that model's own track names. Zero-mode outputs hold every track
        of every model. When the metadata cannot account for every column, the columns are
        numbered rather than given a plausible name.
        """
        per_model_names = self._get_all_track_names()
        names: list[str] = []
        if sparsity_mode != "ignore":
            names = [name for model_names in per_model_names for name in model_names]
        elif len(target_metadata) != len(per_model_names):
            logger.warning(
                "Cannot name prediction columns: %d metadata entries for %d models",
                len(target_metadata),
                len(per_model_names),
            )
        else:
            for meta, model_names in zip(target_metadata, per_model_names, strict=True):
                resolved = meta.get("track_names_resolved")
                if resolved:
                    names.extend(resolved)
                    continue
                for selected in meta.get("selected_tracks", []):
                    in_range = isinstance(selected, int) and 0 <= selected < len(model_names)
                    names.append(model_names[selected] if in_range else str(selected))
        if len(names) != n_tracks:
            logger.warning(
                "Metadata names %d tracks but predictions have %d columns; numbering them", len(names), n_tracks
            )
            return [f"track {i}" for i in range(n_tracks)]
        return names

    @staticmethod
    def _log_signal_heatmap(
        data: np.ndarray,
        *,
        columns: list[str],
        rows: list[str],
        key: str,
        title: str,
        xlabel: str,
        colorbar_label: str,
        kind: str,
        vmin: float | None = None,
        vmax: float | None = None,
        center: float = 0.0,
    ) -> None:
        """Log a sequences x tracks heatmap to W&B; diverging maps are centred on ``center``."""
        import matplotlib.pyplot as plt

        from regrex.plotting import plot_heatmap

        if kind == "diverging" and vmin is None and vmax is None:
            half_range = float(np.max(np.abs(np.asarray(data, dtype=float) - center))) or 1.0
            vmin, vmax = center - half_range, center + half_range
        fig = plot_heatmap(
            np.asarray(data, dtype=float),
            row_labels=rows,
            col_labels=columns,
            kind=kind,  # type: ignore[arg-type]
            vmin=vmin,
            vmax=vmax,
            colorbar_label=colorbar_label,
            xlabel=xlabel,
            ylabel="Sequence",
            title=title,
            max_tick_labels=max(len(columns), len(rows)),  # the figure grows with the track count
            figsize=(max(6.0, len(columns) * 0.18), len(rows) * 0.45 + 1.4),
        )
        wandb.log({key: wandb.Image(fig)})
        plt.close(fig)

    def _log_sequence_analysis(self, results: dict[str, Any], sequence_snapshots=None):
        """Log signal heatmaps comparing original, target, and designed sequences."""

        if not wandb.run:
            return

        logger.info("Creating signal heatmaps for W&B...")

        # Get predictions — ensure at least 1-D after squeeze for single-track cases
        original_pred = np.atleast_1d(results["original_predictions"].squeeze().cpu().numpy())  # (n_tracks,)
        targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
        target_pred = (
            None if targets_derived_from_model else np.atleast_1d(results["target_predictions"].squeeze().cpu().numpy())
        )
        designed_preds = results["designed_predictions"].cpu().numpy()  # (n_seqs, n_tracks) or (n_tracks,)

        # Handle single vs multiple sequences
        if designed_preds.ndim == 1:
            designed_preds = designed_preds[np.newaxis, :]  # (1, n_tracks)

        # Get track names if available
        target_metadata = results.get("target_metadata", [])
        agg_meta = self._aggregate_metadata(target_metadata)
        track_names_resolved = agg_meta["track_names_resolved"]
        sparsity_mode = agg_meta["sparsity_mode"]

        n_tracks = len(original_pred)
        n_seqs = designed_preds.shape[0]
        # The run records the names its oracles produce; fall back to the targets' metadata
        # when that record is missing or does not cover every prediction column.
        display_track_names = results["prediction_track_names"]
        if display_track_names is None or len(display_track_names) != n_tracks:
            display_track_names = self._display_track_names(target_metadata, sparsity_mode, n_tracks)

        comparison_rows = [original_pred[np.newaxis, :]]
        row_labels = ["Original"]
        if target_pred is not None:
            comparison_rows.append(target_pred[np.newaxis, :])
            row_labels.append("Target")
        n_shown = min(5, n_seqs)
        comparison_rows.append(designed_preds[:n_shown])
        row_labels.extend(f"Designed_{i + 1}" for i in range(n_shown))
        data_matrix = np.vstack(comparison_rows)

        # Create heatmap
        heatmap_title = (
            "Signal Comparison: Objective Tracks"
            if sparsity_mode == "zero"
            else f"Signal Comparison: Selected Tracks ({len(display_track_names)})"
        )
        self._log_signal_heatmap(
            data_matrix,
            columns=display_track_names,
            rows=row_labels,
            key="signals/heatmap_all_tracks",
            title=heatmap_title,
            xlabel="Tracks",
            colorbar_label="Signal Value",
            kind="diverging",
        )

        # Create normalized version (per-sequence scaling)
        data_matrix_norm = data_matrix.copy()
        for i in range(data_matrix_norm.shape[0]):
            row = data_matrix_norm[i]
            row_min, row_max = row.min(), row.max()
            if row_max - row_min > 1e-10:  # Avoid division by zero
                data_matrix_norm[i] = (row - row_min) / (row_max - row_min)

        normalized_title = (
            "Normalized Signal: Objective Tracks (Per-Sequence Scaling)"
            if sparsity_mode == "zero"
            else "Normalized Signal: Selected Tracks (Per-Sequence Scaling)"
        )
        self._log_signal_heatmap(
            data_matrix_norm,
            columns=display_track_names,
            rows=row_labels,
            key="signals/heatmap_all_tracks_normalized",
            title=normalized_title,
            xlabel="Tracks",
            colorbar_label="Normalized Signal (0-1 per sequence)",
            kind="sequential",
            vmin=0.0,
            vmax=1.0,
        )

        # If sparsity_mode="zero", create focused heatmaps for just the targeted tracks
        # (Main heatmaps above already show only selected tracks when sparsity_mode="ignore")
        if sparsity_mode == "zero" and track_names_resolved and len(track_names_resolved) < n_tracks:
            # Extract only the targeted track columns from the full data matrix
            track_indices = agg_meta["prediction_indices"]
            if track_indices:
                data_matrix_focused = data_matrix[:, track_indices]
            else:
                data_matrix_focused = data_matrix
            targeted_track_names = track_names_resolved
            signal_values = agg_meta["signal_values"]
            center_val = 0.0 if targets_derived_from_model else float(np.mean(signal_values)) if signal_values else 0.0

            self._log_signal_heatmap(
                data_matrix_focused,
                columns=targeted_track_names,
                rows=row_labels,
                key="signals/heatmap_targeted_tracks",
                title="Signal Comparison: Targeted Tracks",
                xlabel="Targeted Tracks",
                colorbar_label="Signal Value",
                kind="diverging",
                center=center_val,
            )

            # Create normalized version for targeted tracks
            data_matrix_focused_norm = data_matrix_focused.copy()
            for i in range(data_matrix_focused_norm.shape[0]):
                row = data_matrix_focused_norm[i]
                row_min, row_max = row.min(), row.max()
                if row_max - row_min > 1e-10:
                    data_matrix_focused_norm[i] = (row - row_min) / (row_max - row_min)

            self._log_signal_heatmap(
                data_matrix_focused_norm,
                columns=targeted_track_names,
                rows=row_labels,
                key="signals/heatmap_targeted_tracks_normalized",
                title="Normalized Signal: Targeted Tracks (Per-Sequence Scaling)",
                xlabel="Targeted Tracks",
                colorbar_label="Normalized Signal (0-1 per sequence)",
                kind="sequential",
                vmin=0.0,
                vmax=1.0,
            )

            # Log per-track comparison as table for targeted tracks
            comparison_data = []
            for j, track_name in enumerate(targeted_track_names):
                idx = track_indices[j] if track_indices else j
                orig_val = original_pred[idx]
                best_designed_val = designed_preds[0, idx]
                improvement = best_designed_val - orig_val
                row = [track_name, f"{orig_val:.4f}"]
                if target_pred is not None:
                    row.append(f"{target_pred[idx]:.4f}")
                row.extend([f"{best_designed_val:.4f}", f"{improvement:+.4f}"])
                comparison_data.append(row)

            wandb.log(
                {
                    "signals/track_comparison_table": wandb.Table(
                        columns=(
                            ["Track", "Original", "Designed (Best)", "Improvement"]
                            if targets_derived_from_model
                            else ["Track", "Original", "Target", "Designed (Best)", "Improvement"]
                        ),
                        data=comparison_data,
                    )
                }
            )

        logger.info("Signal heatmaps logged to W&B")

    def log_results(self, results: dict[str, Any]):
        """Log results to wandb as tables and summary metrics."""

        if not wandb.run:  # Check if wandb is initialized
            logger.info("W&B not initialized, skipping logging")
            return

        logger.info("Logging results to W&B...")

        # Log sequence analysis and changes
        self._log_sequence_analysis(results, results.get("sequence_snapshots"))

        # --- Design summary table ---
        history = results["optimization_history"]
        improvements = results["improvements"]
        orig_pred = results["original_predictions"]
        des_pred = results["designed_predictions"]
        targets_derived_from_model = bool(results.get("targets_derived_from_model", False))
        target_pred = None if targets_derived_from_model else results["target_predictions"]

        target_metadata = results.get("target_metadata", [])
        agg_meta = self._aggregate_metadata(target_metadata)
        track_names_resolved = agg_meta["track_names_resolved"] or []
        track_indices = agg_meta["prediction_indices"]

        # Per-track design table
        design_per_track_rows = []
        if track_names_resolved:
            for j, name in enumerate(track_names_resolved):
                if track_indices:
                    idx = track_indices[j]
                else:
                    idx = j
                o_val = orig_pred[0, idx].item()
                d_val = des_pred[0, idx].item()
                imp_val = d_val - o_val
                row = [name, f"{o_val:.4f}"]
                if target_pred is not None:
                    row.append(f"{target_pred[0, idx].item():.4f}")
                row.extend([f"{d_val:.4f}", f"{imp_val:+.4f}"])
                design_per_track_rows.append(row)

        # Design aggregate summary
        mean_improvement = improvements.mean().item()
        design_summary_rows = [
            ["improvement (mean)", f"{mean_improvement:.4f}"],
            ["original_prediction (mean)", f"{orig_pred.mean().item():.4f}"],
            ["designed_prediction (mean)", f"{des_pred.mean().item():.4f}"],
            ["design_length", str(results["model_info"]["design_length"])],
        ]
        if target_pred is not None:
            design_summary_rows.insert(3, ["target_prediction (mean)", f"{target_pred.mean().item():.4f}"])

        # Add sequence composition to summary
        orig_stats = results.get("original_stats", {})
        des_stats_list = results.get("designed_stats", [])
        if orig_stats:
            design_summary_rows.append(["original_gc_content", f"{orig_stats['gc_content']:.4f}"])
            design_summary_rows.append(
                [
                    "original_composition",
                    f"A={orig_stats['frac_A']:.3f} C={orig_stats['frac_C']:.3f} "
                    f"G={orig_stats['frac_G']:.3f} T={orig_stats['frac_T']:.3f}",
                ]
            )
        if des_stats_list:
            best_stats = des_stats_list[0]
            design_summary_rows.append(["designed_gc_content", f"{best_stats['gc_content']:.4f}"])
            design_summary_rows.append(
                [
                    "designed_composition",
                    f"A={best_stats['frac_A']:.3f} C={best_stats['frac_C']:.3f} "
                    f"G={best_stats['frac_G']:.3f} T={best_stats['frac_T']:.3f}",
                ]
            )
            design_summary_rows.append(
                ["gc_content_delta", f"{best_stats['gc_content'] - orig_stats['gc_content']:+.4f}"]
            )

        # --- Optimization summary table ---
        optimization_rows = []
        if history and "input_loss" in history:
            optimization_rows.append(["num_iterations", str(len(history["input_loss"]))])
            if history["input_loss"]:
                optimization_rows.extend(
                    [
                        ["initial_input_loss", f"{history['input_loss'][0]:.6f}"],
                        ["initial_output_loss", f"{history['output_loss'][0]:.6f}"],
                        ["initial_total_loss", f"{history['total_loss'][0]:.6f}"],
                        ["final_input_loss", f"{history['input_loss'][-1]:.6f}"],
                        ["final_output_loss", f"{history['output_loss'][-1]:.6f}"],
                        ["final_total_loss", f"{history['total_loss'][-1]:.6f}"],
                    ]
                )
        if history and "mean_edits" in history and history["mean_edits"]:
            optimization_rows.extend(
                [
                    ["final_mean_edits", f"{history['mean_edits'][-1]:.1f}"],
                    ["max_mean_edits", f"{max(history['mean_edits']):.1f}"],
                ]
            )

        # --- Edit count table ---
        edit_count_rows = []
        seq_len = results["model_info"]["design_length"]
        if results.get("edit_counts") is not None:
            edit_counts = results["edit_counts"]
            for i in range(edit_counts.shape[0]):
                n_edits = int(edit_counts[i].item())
                edit_pct = 100.0 * n_edits / seq_len
                edit_count_rows.append([f"Original vs Designed_{i + 1}", n_edits, f"{edit_pct:.1f}%"])

        if results.get("pairwise_edit_counts") is not None:
            pairwise = results["pairwise_edit_counts"]
            n_seqs = pairwise.shape[0]
            for i in range(n_seqs):
                for j in range(i + 1, n_seqs):
                    n_edits = int(pairwise[i, j].item())
                    edit_pct = 100.0 * n_edits / seq_len
                    edit_count_rows.append([f"Designed_{i + 1} vs Designed_{j + 1}", n_edits, f"{edit_pct:.1f}%"])

        # Log all tables
        tables_to_log = {
            "design/summary": wandb.Table(columns=["Metric", "Value"], data=design_summary_rows),
            "generation__summary": wandb.Table(columns=["Metric", "Value"], data=optimization_rows),
        }
        if design_per_track_rows:
            tables_to_log["design/per_track"] = wandb.Table(
                columns=(
                    ["Track", "Original", "Designed (Best)", "Improvement"]
                    if targets_derived_from_model
                    else ["Track", "Original", "Target", "Designed (Best)", "Improvement"]
                ),
                data=design_per_track_rows,
            )
        if edit_count_rows:
            tables_to_log["design/edit_counts"] = wandb.Table(
                columns=["Comparison", "Edit Count", "Edit %"], data=edit_count_rows
            )

        wandb.log(tables_to_log)

        # Set key metrics as run summary for cross-run comparison
        wandb.run.summary["design/improvement"] = mean_improvement
        wandb.run.summary["design/design_length"] = results["model_info"]["design_length"]
        if history and "input_loss" in history:
            wandb.run.summary["generation__num_iterations"] = len(history["input_loss"])
            if history["total_loss"]:
                wandb.run.summary["generation__final_total_loss"] = history["total_loss"][-1]
            elif "generation__final_total_loss" in wandb.run.summary.keys():
                del wandb.run.summary["generation__final_total_loss"]
        if results.get("edit_counts") is not None:
            wandb.run.summary["design/total_edits"] = int(results["edit_counts"][0].item())
            wandb.run.summary["design/edit_fraction"] = results["edit_counts"][0].item() / seq_len
        if orig_stats:
            wandb.run.summary["design/original_gc_content"] = orig_stats["gc_content"]
        if des_stats_list:
            wandb.run.summary["design/designed_gc_content"] = des_stats_list[0]["gc_content"]

        # Log saved files as artifacts if available
        if results.get("save_paths"):
            try:
                artifact = wandb.Artifact("designed_sequences", type="sequences")
                save_paths = results["save_paths"]

                # Add original sequence
                if save_paths.get("original") and os.path.exists(save_paths["original"]):
                    artifact.add_file(save_paths["original"])

                # Add designed sequences (handle list)
                if save_paths.get("designed"):
                    designed_paths = save_paths["designed"]
                    if isinstance(designed_paths, list):
                        for path in designed_paths:
                            if path and os.path.exists(path):
                                artifact.add_file(path)
                    elif os.path.exists(designed_paths):
                        artifact.add_file(designed_paths)

                # Add FASTA
                if save_paths.get("fasta") and os.path.exists(save_paths["fasta"]):
                    artifact.add_file(save_paths["fasta"])

                # Add evolution if exists
                if save_paths.get("evolution") and save_paths["evolution"] and os.path.exists(save_paths["evolution"]):
                    artifact.add_file(save_paths["evolution"])

                for trajectory_path in save_paths.get("trajectory", []):
                    if trajectory_path and os.path.exists(trajectory_path):
                        artifact.add_file(trajectory_path)

                wandb.log_artifact(artifact)
                logger.info("Uploaded sequence files as W&B artifacts")
            except Exception as e:
                logger.warning(f"Could not upload artifacts to W&B: {e}")

        logger.info("W&B logging complete")


def _flat_paths(produced: Mapping[str, Any]) -> list[Any]:
    """Every path in a save-paths mapping, whether it holds one or a list."""
    paths: list[Any] = []
    for value in produced.values():
        paths.extend(value if isinstance(value, list | tuple) else [value])
    return [path for path in paths if path]
