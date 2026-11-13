"""Ledidi as a generation method: the extended designer and its adapter.

:class:`LedidiWithCallback` adds per-iteration callbacks, relative-improvement
early stopping, optional trajectory capture and normalized loss composition to
upstream Ledidi. :class:`LedidiAdapter` is what the generator selects: it composes
Ledidi's parameters from the common design arguments, checks the configurations
Ledidi refuses, runs the designer and reads recorded parameters back for replay.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import torch
from ledidi import Ledidi

from regrex.generating._composition import executed_module_recipe, replayable_setting
from regrex.generating._methods import OWNED_METHOD_KEYS, GeneratorResult, GeneratorSetup
from regrex.generating.edit_policy import EditAccounting, frozen_positions, resolve_edit_allowance
from regrex.generating.loss_composition import LOSS_DIAGNOSTIC_NAMES, NormalizedLossComposition
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, one_hot_to_indices

logger = setup_logger(__name__)


@dataclass(frozen=True)
class _SampledEditBudget:
    """The hard cap every sampled batch is projected onto during a Ledidi run.

    Ledidi optimizes a continuous weight matrix and samples one-hot sequences from
    it, so a cap binds only where that sampling happens. Projecting every sampled
    batch onto the allowance makes the candidates the oracle scores feasible at
    every step, including the draws taken after fitting, which is what lets a
    capped run search for a useful design instead of filtering one afterwards.
    """

    accounting: EditAccounting
    #: A snapshot, as :class:`EditAccounting` keeps one: what the run counts against
    #: and what the preference below compares to must not be two different sequences.
    reference: torch.Tensor
    allowance: int
    #: Positions the projection may revert: everything the run does not freeze.
    revertible: torch.Tensor | None

    def project(self, sampled: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Keep the edits the current distribution prefers and revert the rest.

        An edit's preference is how much probability the sampled base holds over
        the reference base at that position, so the allowance goes to the edits
        the optimizer learned to want rather than to the earliest positions.
        """
        with torch.no_grad():
            chosen = (probabilities * sampled).sum(dim=1)
            original = (probabilities * self.reference).sum(dim=1)
            priority = chosen - original
        return self.accounting.project_within_budget(
            sampled,
            self.allowance,
            priority=priority,
            revertible=self.revertible,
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


class LedidiWithCallback(Ledidi):
    """Extended Ledidi with callback and optional trajectory capture."""

    def __init__(
        self,
        *args: Any,
        callback: Callable | None = None,
        min_improvement: float = 1e-4,
        trajectory_interval: int | None = None,
        loss_balance: NormalizedLossComposition | None = None,
        edit_allowance: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Ledidi observability options and its hard edit cap.

        Args:
            callback: Optional callable invoked after every optimization step.
            min_improvement: Minimum relative total-loss improvement required
                to reset early stopping.
            trajectory_interval: Capture sampled pre-update state at iteration
                1 and every N iterations. ``None`` disables capture.
            loss_balance: Optional normalized output/edit-loss composition.
                Omission preserves Ledidi's canonical ``output_loss + l * input_loss``.
            edit_allowance: Counted edits every sampled sequence may make against
                the persistent reference, or ``None`` for an unbounded search.
                The public arguments ``max_edits`` and ``max_edit_fraction`` own
                this value; :meth:`fit_transform` binds it to the reference.
        """
        if edit_allowance is not None and (
            isinstance(edit_allowance, bool) or not isinstance(edit_allowance, Integral) or edit_allowance < 0
        ):
            msg = f"edit_allowance must be a nonnegative integer or null, got {edit_allowance!r}"
            logger.error(msg)
            raise ValueError(msg)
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
        # Imported here: the prepared loss lives beside the generator because its import
        # path is recorded in run settings, and the generator selects this module.
        from regrex.generating.generator import _PreparedObjectiveLoss

        if loss_balance is not None and not isinstance(self.output_loss, _PreparedObjectiveLoss):
            msg = "loss_balance requires a prepared generation_objective"
            logger.error(msg)
            raise ValueError(msg)
        self.callback = callback
        self.min_improvement = min_improvement
        self.trajectory_interval = trajectory_interval
        self.loss_balance = loss_balance
        self.edit_allowance = None if edit_allowance is None else int(edit_allowance)
        self._edit_budget: _SampledEditBudget | None = None
        if self.trajectory_interval is not None:
            self._trajectory_output_loss_reduction()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Freeze encoded positions, including N and padding, through every sample.

        Freezing logits only fixes a categorical base. Uniform padding still draws
        a base, and all-zero N has no categorical state to freeze. Restoring the
        actual input here also applies during optimization and trajectory capture.

        A configured edit allowance is applied to the same sampled batch, so every
        sequence this designer hands out respects the cap.
        """
        sampled = super().forward(X)
        if self.input_mask is not None:
            frozen = torch.zeros(X.shape[-1], dtype=torch.bool, device=X.device)
            frozen[self.input_mask] = True
            sampled = torch.where(frozen[None, None, :], X.expand_as(sampled), sampled)
        if self.edit_allowance is None:
            return sampled
        if self._edit_budget is None:
            msg = "fit_transform binds the edit allowance to its reference; call it before sampling"
            logger.error(msg)
            raise RuntimeError(msg)
        with torch.no_grad():
            probabilities = self._sampling_probabilities(X)
        return self._edit_budget.project(sampled, probabilities)

    def _sampling_probabilities(self, X: torch.Tensor) -> torch.Tensor:
        """Return the per-base sampling distribution of shape ``(1, 4, L)``."""
        # Positive tau changes the Gumbel-softmax relaxation, not the hard draw.
        return torch.softmax(torch.log(X + self.eps) + self.weights, dim=1)

    def _bind_edit_budget(
        self,
        X: torch.Tensor,
        edit_reference: torch.Tensor,
        edit_accounting: EditAccounting,
    ) -> None:
        """Bind a configured allowance to this run's reference and frozen positions.

        Raises:
            ValueError: The initialization already exceeds the allowance. Its
                edits are the run's starting point, so no projection can undo
                them without discarding the stage the caller asked to continue.
        """
        self._edit_budget = None
        if self.edit_allowance is None:
            return
        initial_edits = int(edit_accounting.edit_counts(X).item())
        if initial_edits > self.edit_allowance:
            msg = (
                f"Ledidi initialization makes {initial_edits} edits against the persistent reference, "
                f"above the edit allowance {self.edit_allowance}; start from a feasible sequence or raise the budget"
            )
            logger.error(msg)
            raise ValueError(msg)
        revertible: torch.Tensor | None = None
        if self.input_mask is not None:
            revertible = torch.ones(X.shape[-1], dtype=torch.bool, device=X.device)
            revertible[self.input_mask] = False
        if self.edit_allowance == 0:
            logger.warning(
                "Ledidi runs with an edit allowance of 0: every candidate keeps the reference base at every "
                "counted position, so the run reports the reference rather than a design."
            )
        self._edit_budget = _SampledEditBudget(
            accounting=edit_accounting,
            reference=edit_reference.detach().clone(),
            allowance=self.edit_allowance,
            revertible=revertible,
        )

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
        for name in LOSS_DIAGNOSTIC_NAMES:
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
        self._bind_edit_budget(X, edit_reference, edit_accounting)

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
            history.update({name: [] for name in LOSS_DIAGNOSTIC_NAMES})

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
                    probabilities = self._sampling_probabilities(X)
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
                        loss_diagnostics={name: float(losses[name].item()) for name in LOSS_DIAGNOSTIC_NAMES},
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
                    for name in LOSS_DIAGNOSTIC_NAMES:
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
    edit_allowance: int | None = None,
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
        edit_allowance: Counted edits every sampled sequence may make against the
            persistent reference, or ``None`` for an unbounded search. Each draw,
            during and after fitting, is projected onto this cap.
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
                model,
                shape=X.shape[-2:],
                return_history=return_history,
                callback=callback,
                edit_allowance=edit_allowance,
                **kwargs,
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


_NAMED_LOSSES = ("input_loss", "output_loss")


class LedidiAdapter:
    """Ledidi's parameters, restrictions, execution and replay."""

    name = "ledidi"
    display_name = "Ledidi"
    #: The CLI's ``l1`` input-loss preset, so Python and CLI designs diagnose edits alike.
    default_input_loss: str | None = "l1"

    def compose_parameters(
        self,
        *,
        design_window: tuple[int, int] | None,
        design_length: int,
        n_candidates: int | None,
        trajectory: int | None,
        input_loss: Any,
        output_loss: Any,
        extra: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Build Ledidi's parameters from the common design arguments.

        Ledidi's own ``l`` defaults to a nonzero edit penalty, and RegRex does not
        use it: the generation configs ship ``l: 0`` and bound edits with
        ``hard_edit_budget_fraction`` and ``loss_balance`` instead. Inheriting
        Ledidi's default here would make the same settings design differently from
        Python than from the command line (in practice, make no edits at all), so
        the shipped value is the default and a caller may still set it.
        """
        params: dict[str, Any] = {"l": 0}
        params.update(extra or {})
        params["input_loss"] = input_loss
        params["output_loss"] = output_loss
        params["n_samples"] = n_candidates
        params["return_history"] = True
        if trajectory is not None:
            params["trajectory_interval"] = trajectory
        if design_window is not None:
            params["input_mask"] = frozen_positions(design_window, design_length)
        return params

    def check_configuration(
        self,
        *,
        method_params: Mapping[str, Any],
        generation_objective: Any,
        loss_balance: NormalizedLossComposition | None,
    ) -> None:
        """Normalized composition replaces Ledidi's ``l`` weighting, so ``l`` must be zero."""
        if isinstance(loss_balance, NormalizedLossComposition) and generation_objective is not None:
            _validate_zero_legacy_weight(method_params.get("l", 0.0), "method_params.l")

    def check_oracle(self, oracle: torch.nn.Module) -> None:
        """Ledidi optimizes against any differentiable oracle."""

    def run(self, setup: GeneratorSetup) -> GeneratorResult:
        """Fit the designer and return its candidates, history and the parameters it ran with.

        A hard cap is resolved here and enforced while the designer samples, so
        the run searches inside the budget instead of filtering candidates once
        the optimization has already been paid for. The allowance is derived from
        the run's own ``max_edits``/``max_edit_fraction`` and is therefore not a
        method parameter; the record keeps it with the rest of the budget.
        """
        parameters = dict(setup.parameters)
        parameters["return_history"] = True
        if setup.objective is not None:
            parameters["output_loss"] = setup.objective
        if setup.loss_balance is not None:
            parameters["loss_balance"] = setup.loss_balance
        allowance = resolve_edit_allowance(
            setup.reference.shape[-1],
            max_edits=setup.max_edits,
            max_edit_fraction=setup.max_edit_fraction,
        )
        budget = "no edit cap" if allowance is None else f"at most {allowance} edits"
        logger.info(f"Running ledidi optimization on {setup.reference.shape[-1]} bp sequence ({budget})...")
        result = ledidi_with_callback(
            setup.logged_oracle,
            setup.initialization,
            setup.targets,
            callback=setup.callback,
            edit_reference=setup.reference if setup.staged else None,
            content_mask=setup.content_mask,
            edit_allowance=allowance,
            **parameters,
        )
        history: Any
        if isinstance(result, list):
            if parameters.get("return_designer", False):
                candidates, _, history = result
            else:
                candidates, history = result
        else:
            # A bare tensor cannot happen with return_history forced on; kept so a
            # changed upstream return shape fails loudly downstream, not silently here.
            candidates, history = result, None
        return GeneratorResult(candidates=candidates, history=history, effective_parameters=parameters)

    def replay_parameters(
        self,
        recorded: Mapping[str, Any],
        *,
        stated: Mapping[str, Any],
        chosen: Mapping[str, str],
        executed: bool,
        prepared_objective: bool,
        path: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read Ledidi's recorded parameters back for the public constructor.

        Composed values that cannot be read back come from what the caller said:
        the losses became live modules the record stores as descriptors, so an
        executed record supplies them as recipes, an unrun job as the preset names
        it chose. A run that optimized a prepared generation objective recorded that
        derived loss as ``output_loss``; the replay prepares its own against the
        replay's baseline, and a record carrying only weight digests says so.
        """
        method_params = {key: value for key, value in recorded.items() if key not in OWNED_METHOD_KEYS}
        for name in _NAMED_LOSSES:
            written = method_params.pop(name, None)
            named = chosen.get(f"loss@generator.method_params.{name}")
            if executed:
                if written is not None:
                    method_params[name] = written
            elif name in stated:
                method_params[name] = stated[name]
            elif named is not None:
                method_params[name] = named
            elif written is not None:
                method_params[name] = written
        if prepared_objective:
            # The engine prepares this derived loss against the replay's baseline.
            prepared_loss = method_params.pop("output_loss", None)
            if isinstance(prepared_loss, Mapping) and prepared_loss.get("state"):
                message = f"{path} records objective weights as digests; supply the original objective explicitly."
                logger.error(message)
                raise ValueError(message)
        if executed:
            for name in _NAMED_LOSSES:
                if isinstance(method_params.get(name), Mapping):
                    method_params[name] = executed_module_recipe(method_params[name], path)
        recipes = {
            name: deepcopy(value)
            for name, value in method_params.items()
            if name in _NAMED_LOSSES and isinstance(value, Mapping) and "_target_" in value
        }
        method_params = {
            name: replayable_setting(f"method_params[{name!r}]", value, path) for name, value in method_params.items()
        }
        return method_params, recipes
