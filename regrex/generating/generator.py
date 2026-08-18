"""
Sequence generator using ledidi optimization.

This module contains the main generator class that orchestrates the sequence
design workflow using any model as an oracle and various sequence providers.
"""

import csv
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import wandb
from ledidi import Ledidi
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.generating.objectives import AbsoluteBoundsObjective, CompositeTargetObjective, TargetObjective
from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import one_hot_to_seq_torch
from regrex.utils.track_utils import (
    create_target_vector,
    format_fasta_header,
)

logger = setup_logger(__name__)


@dataclass(frozen=True)
class FixedScaleLossBalance:
    """Fixed units and scalar weights for output/edit loss composition.

    Attributes:
        output_scale: Fixed denominator for the raw output objective loss.
        edit_scale: Fixed denominator in the units named by ``edit_units``.
        output_weight: Weight applied to normalized output loss.
        edit_weight: Weight applied to normalized edit loss.
        edit_units: ``count``, ``fraction``, or ``budget_fraction_excess``.
        mode: Configuration discriminator; always ``fixed_scales``.
    """

    output_scale: float
    edit_scale: float
    output_weight: float
    edit_weight: float
    edit_units: str
    mode: str = "fixed_scales"

    @classmethod
    def from_config(
        cls,
        raw: object,
        edit_penalty_mode: str | None = None,
    ) -> "FixedScaleLossBalance | None":
        """Validate and build an optional fixed-scale loss balance.

        Args:
            raw: Mapping with mode, scales, and weights, or ``None`` for the
                legacy ``output_loss + l * input_loss`` equation.
            edit_penalty_mode: Optional edit mode whose units must match the
                configured ``edit_units`` label.

        Returns:
            Validated fixed-scale configuration, or ``None``.

        Raises:
            ValueError: If fixed-scale configuration is incomplete or invalid.
        """
        if raw is None:
            return None
        if isinstance(raw, DictConfig):
            raw = OmegaConf.to_container(raw, resolve=True)
        if not isinstance(raw, Mapping):
            msg = f"loss_balance must be a mapping or null, got {type(raw).__name__}"
            logger.error(msg)
            raise ValueError(msg)

        required = {"mode", "output_scale", "edit_scale", "output_weight", "edit_weight", "edit_units"}
        missing = sorted(required - set(raw))
        if missing:
            msg = f"loss_balance is incomplete; missing fields: {missing}"
            logger.error(msg)
            raise ValueError(msg)
        if raw["mode"] != "fixed_scales":
            msg = f"loss_balance.mode must be 'fixed_scales', got {raw['mode']!r}"
            logger.error(msg)
            raise ValueError(msg)

        expected_units = {
            "count": "count",
            "fraction": "fraction",
            "budget_fraction": "budget_fraction_excess",
        }
        edit_units = str(raw["edit_units"])
        if edit_penalty_mode is not None and edit_units != expected_units.get(edit_penalty_mode):
            msg = (
                f"loss_balance.edit_units must be {expected_units.get(edit_penalty_mode)!r} "
                f"when edit_penalty_mode={edit_penalty_mode!r}, got {edit_units!r}"
            )
            logger.error(msg)
            raise ValueError(msg)

        values: dict[str, float] = {}
        for name in ("output_scale", "edit_scale", "output_weight", "edit_weight"):
            try:
                value = float(raw[name])
            except (TypeError, ValueError) as error:
                msg = f"loss_balance.{name} must be a positive finite number, got {raw[name]!r}"
                logger.error(msg)
                raise ValueError(msg) from error
            if not np.isfinite(value) or value <= 0:
                msg = f"loss_balance.{name} must be a positive finite number, got {raw[name]!r}"
                logger.error(msg)
                raise ValueError(msg)
            values[name] = value
        return cls(
            output_scale=values["output_scale"],
            edit_scale=values["edit_scale"],
            output_weight=values["output_weight"],
            edit_weight=values["edit_weight"],
            edit_units=edit_units,
        )

    def compose(self, raw_output_loss: torch.Tensor, raw_edit_loss: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compose scalar or per-sequence losses without breaking gradients.

        Args:
            raw_output_loss: Scalar or per-sequence objective losses.
            raw_edit_loss: Shape-compatible edit penalties in ``edit_units``.

        Returns:
            Raw, normalized, weighted, scale, and final loss tensors.
        """
        normalized_output_loss = raw_output_loss / self.output_scale
        normalized_edit_loss = raw_edit_loss / self.edit_scale
        weighted_output_contribution = self.output_weight * normalized_output_loss
        weighted_edit_contribution = self.edit_weight * normalized_edit_loss
        final_total_loss = weighted_output_contribution + weighted_edit_contribution
        return {
            "raw_output_loss": raw_output_loss,
            "raw_edit_loss": raw_edit_loss,
            "output_scale": raw_output_loss.new_full(raw_output_loss.shape, self.output_scale),
            "edit_scale": raw_edit_loss.new_full(raw_edit_loss.shape, self.edit_scale),
            "normalized_output_loss": normalized_output_loss,
            "normalized_edit_loss": normalized_edit_loss,
            "weighted_output_contribution": weighted_output_contribution,
            "weighted_edit_contribution": weighted_edit_contribution,
            "final_total_loss": final_total_loss,
        }


class LedidiWithCallback(Ledidi):
    """Extended Ledidi with a per-iteration callback for real-time logging."""

    _EDIT_PENALTY_MODES = {"count", "fraction", "budget_fraction"}

    def __init__(
        self,
        *args: Any,
        callback: Callable | None = None,
        min_improvement: float = 1e-4,
        edit_penalty_mode: str = "count",
        edit_budget_fraction: float | None = None,
        trajectory_interval: int | None = None,
        loss_balance: Mapping[str, object] | DictConfig | FixedScaleLossBalance | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize Ledidi with logging and configurable edit penalties.

        Args:
            callback: Optional callable invoked after every optimization step.
            min_improvement: Minimum relative total-loss improvement required
                to reset early stopping.
            edit_penalty_mode: Edit penalty represented as expected edit
                count, edit fraction, or excess above a fractional budget.
            edit_budget_fraction: Maximum fraction of changed positions for
                budget-fraction mode.
            trajectory_interval: Save the best sampled sequence and nucleotide
                probability matrix every N iterations. ``None`` disables capture.
            loss_balance: Optional fixed scales and weights for output/edit loss
                composition. Omission preserves the upstream ``l`` equation.
        """
        if min_improvement < 0:
            msg = "min_improvement must be non-negative"
            logger.error(msg)
            raise ValueError(msg)
        if edit_penalty_mode not in self._EDIT_PENALTY_MODES:
            msg = f"edit_penalty_mode must be one of {sorted(self._EDIT_PENALTY_MODES)}, got {edit_penalty_mode!r}"
            logger.error(msg)
            raise ValueError(msg)
        if edit_penalty_mode == "budget_fraction" and edit_budget_fraction is None:
            msg = "edit_budget_fraction is required when edit_penalty_mode='budget_fraction'"
            logger.error(msg)
            raise ValueError(msg)
        if edit_budget_fraction is not None and not 0 <= edit_budget_fraction <= 1:
            msg = f"edit_budget_fraction must be in [0, 1], got {edit_budget_fraction}"
            logger.error(msg)
            raise ValueError(msg)
        if trajectory_interval is not None and (not isinstance(trajectory_interval, int) or trajectory_interval <= 0):
            msg = f"trajectory_interval must be a positive integer or null, got {trajectory_interval!r}"
            logger.error(msg)
            raise ValueError(msg)

        parsed_loss_balance = (
            loss_balance
            if isinstance(loss_balance, FixedScaleLossBalance)
            else FixedScaleLossBalance.from_config(loss_balance, edit_penalty_mode)
        )
        configured_l = kwargs.get("l")
        if parsed_loss_balance is not None and configured_l is not None and float(configured_l) != 0:
            msg = "ledidi_params.l must be 0 when loss_balance is configured; fixed weights replace the legacy l term"
            logger.error(msg)
            raise ValueError(msg)

        self.weights: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        self.callback = callback
        self.min_improvement = min_improvement
        self.edit_penalty_mode = edit_penalty_mode
        self.edit_budget_fraction = edit_budget_fraction
        self.trajectory_interval = trajectory_interval
        self.loss_balance = parsed_loss_balance

    def _edit_penalty(self, expected_edits: torch.Tensor, design_length: int) -> torch.Tensor:
        edit_fraction = expected_edits / design_length
        if self.edit_penalty_mode == "count":
            return expected_edits
        if self.edit_penalty_mode == "fraction":
            return edit_fraction
        assert self.edit_budget_fraction is not None
        return torch.relu(edit_fraction - self.edit_budget_fraction)

    def _is_improvement(self, candidate: float, best: float) -> bool:
        required_change = self.min_improvement * max(abs(best), torch.finfo(torch.float32).eps)
        return candidate < best - required_change

    def _compose_losses(
        self,
        raw_output_loss: torch.Tensor,
        raw_edit_loss: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.loss_balance is not None:
            return self.loss_balance.compose(raw_output_loss, raw_edit_loss)

        weighted_edit = self.l * raw_edit_loss
        final_total = raw_output_loss + weighted_edit
        return {
            "raw_output_loss": raw_output_loss,
            "raw_edit_loss": raw_edit_loss,
            "output_scale": raw_output_loss.new_ones(raw_output_loss.shape),
            "edit_scale": raw_edit_loss.new_ones(raw_edit_loss.shape),
            "normalized_output_loss": raw_output_loss,
            "normalized_edit_loss": raw_edit_loss,
            "weighted_output_contribution": raw_output_loss,
            "weighted_edit_contribution": weighted_edit,
            "final_total_loss": final_total,
        }

    def fit_transform(self, X: torch.Tensor, y_bar: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Apply the Ledidi procedure with callback support.

        Args:
            X: One-hot input sequence ``(1, 4, L)``.
            y_bar: Target predictions ``(1, n_tracks)``.

        Returns:
            Best designed sequence, or tuple of ``(sequence, history)``
            when ``return_history=True``.
        """
        optimizer = torch.optim.AdamW((self.weights,), lr=self.lr)
        history = {
            "mean_edits": [],
            "edit_fraction": [],
            "input_loss": [],
            "output_loss": [],
            "total_loss": [],
            "raw_output_loss": [],
            "raw_edit_loss": [],
            "output_scale": [],
            "edit_scale": [],
            "normalized_output_loss": [],
            "normalized_edit_loss": [],
            "weighted_output_contribution": [],
            "weighted_edit_contribution": [],
            "final_total_loss": [],
            "component_losses": {},
            "trajectory": [],
            "batch_size": self.batch_size,
        }

        reset_state = getattr(self.output_loss, "reset_optimization_state", None)
        if callable(reset_state):
            reset_state()

        if self.input_mask is not None:
            self.weights.requires_grad = False
            self.weights[:, :, self.input_mask] = float("-inf")
            self.weights[X.type(torch.bool)] = 0
            self.weights.requires_grad = True

        inpainting_mask = X[0].sum(dim=0) == 1
        y_hat = self.model(X)
        if hasattr(self, "target") and self.target is not None:
            y_hat = y_hat[:, self.target]

        n_iter_wo_improvement = 0
        output_loss_tensor = self.output_loss(y_hat, y_bar)
        selection_fn = getattr(self.output_loss, "per_sequence_selection_loss", None)
        if callable(selection_fn):
            selection_loss_tensor = selection_fn(y_hat, y_bar).mean()
            history["selection_loss"] = []
            history["selection_total_loss"] = []
        else:
            selection_loss_tensor = output_loss_tensor

        output_loss = output_loss_tensor.item()
        selection_loss = selection_loss_tensor.item()
        initial_edit_loss = output_loss_tensor.new_zeros(())
        initial_losses = self._compose_losses(output_loss_tensor, initial_edit_loss)
        initial_selection_losses = self._compose_losses(selection_loss_tensor, initial_edit_loss)

        best_input_loss = 0.0
        best_output_loss = output_loss
        best_total_loss = initial_losses["final_total_loss"].item()
        best_selection_loss = selection_loss
        best_selection_total_loss = initial_selection_losses["final_total_loss"].item()
        best_sequence = X
        best_weights = torch.clone(self.weights)

        X_ = X.expand(self.batch_size, *X.shape[1:])
        y_bar = y_bar.expand(self.batch_size, *y_bar.shape[1:])

        tic = time.time()
        initial_tic = time.time()
        if self.verbose:
            logger.info(
                ("iter=I\tinput_loss=0.0\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime=0.0").format(
                    output_loss, best_total_loss
                )
            )

        for i in range(1, self.max_iter + 1):
            X_hat = self(X)
            y_hat = self.model(X_hat)
            if hasattr(self, "target") and self.target is not None:
                y_hat = y_hat[:, self.target]

            # Summed one-hot L1 contributes two units per expected substitution.
            expected_edits = self.input_loss(
                X_hat[:, :, inpainting_mask],
                X_[:, :, inpainting_mask],
            ) / (X_hat.shape[0] * 2)
            input_loss = self._edit_penalty(expected_edits, X_hat.shape[-1])
            output_loss = self.output_loss(y_hat, y_bar)
            if callable(selection_fn):
                selection_loss_tensor = selection_fn(y_hat, y_bar).mean()
            else:
                selection_loss_tensor = output_loss

            losses = self._compose_losses(output_loss, input_loss)
            selection_losses = self._compose_losses(selection_loss_tensor, input_loss)
            total_loss = losses["final_total_loss"]
            selection_total_loss = selection_losses["final_total_loss"]

            component_values: dict[str, float] = {}
            component_tensors: dict[str, torch.Tensor] = {}
            component_fn = getattr(self.output_loss, "component_per_sequence_losses", None)
            if callable(component_fn):
                component_tensors = component_fn(y_hat, y_bar)
                component_values = {name: values.mean().item() for name, values in component_tensors.items()}

            trajectory_entry: dict[str, Any] | None = None
            should_capture = (
                self.return_history
                and self.trajectory_interval is not None
                and (i == 1 or i % self.trajectory_interval == 0)
            )
            if should_capture:
                per_sequence_fn = getattr(self.output_loss, "per_sequence_loss", None)
                if callable(per_sequence_fn):
                    per_sequence_output = per_sequence_fn(y_hat, y_bar)
                else:
                    per_sequence_output = torch.stack(
                        [
                            self.output_loss(y_hat[j : j + 1], y_bar[j : j + 1]).reshape(())
                            for j in range(y_hat.shape[0])
                        ]
                    )
                discrete_edits = (X_hat.argmax(dim=1) != X_.argmax(dim=1)).sum(dim=1)
                if callable(selection_fn):
                    per_sequence_selection = selection_fn(y_hat, y_bar)
                else:
                    per_sequence_selection = per_sequence_output
                discrete_penalty = self._edit_penalty(discrete_edits.to(per_sequence_output.dtype), X_hat.shape[-1])
                per_sequence_losses = self._compose_losses(per_sequence_output, discrete_penalty)
                per_sequence_selection_losses = self._compose_losses(per_sequence_selection, discrete_penalty)
                per_sequence_total = per_sequence_losses["final_total_loss"]
                per_sequence_selection_total = per_sequence_selection_losses["final_total_loss"]
                best_index = int(per_sequence_selection_total.argmin().item())
                logits = torch.log(X + self.eps) + self.weights
                probabilities = torch.softmax(logits / self.tau, dim=1)
                sampled_sequence_indices = X_hat.argmax(dim=1).detach().cpu()
                trajectory_entry = {
                    "iteration": i,
                    "best_sample_index": best_index,
                    "sequence_indices": sampled_sequence_indices[best_index],
                    "sampled_sequence_indices": sampled_sequence_indices,
                    "nucleotide_probabilities": probabilities[0].detach().cpu(),
                    "weights": self.weights[0].detach().cpu().clone(),
                    "output_loss": float(per_sequence_output[best_index].item()),
                    "sampled_output_loss": per_sequence_output.detach().cpu(),
                    "edit_count": int(discrete_edits[best_index].item()),
                    "sampled_edit_count": discrete_edits.detach().cpu(),
                    "total_loss": float(per_sequence_total[best_index].item()),
                    "sampled_total_loss": per_sequence_total.detach().cpu(),
                    "component_losses": {
                        name: float(values[best_index].item()) for name, values in component_tensors.items()
                    },
                    "sampled_component_losses": {
                        name: values.detach().cpu() for name, values in component_tensors.items()
                    },
                }
                for name, value in per_sequence_losses.items():
                    trajectory_entry[name] = float(value[best_index].item())
                    trajectory_entry[f"sampled_{name}"] = value.detach().cpu()
                if callable(selection_fn):
                    trajectory_entry.update(
                        {
                            "selection_loss": float(per_sequence_selection[best_index].item()),
                            "sampled_selection_loss": per_sequence_selection.detach().cpu(),
                            "selection_total_loss": float(per_sequence_selection_total[best_index].item()),
                            "sampled_selection_total_loss": per_sequence_selection_total.detach().cpu(),
                        }
                    )

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            update_state = getattr(self.output_loss, "after_optimizer_step", None)
            if callable(update_state):
                update_state(y_hat.detach(), y_bar.detach(), i)
            if trajectory_entry is not None:
                snapshot_state = getattr(self.output_loss, "optimization_state_snapshot", None)
                if callable(snapshot_state):
                    trajectory_entry["objective_state"] = snapshot_state()

            input_loss_val = input_loss.item()
            output_loss_val = output_loss.item()
            total_loss_val = total_loss.item()
            selection_loss_val = selection_loss_tensor.item()
            selection_total_loss_val = selection_total_loss.item()
            mean_edits_val = (X_hat.argmax(dim=1) != X_.argmax(dim=1)).float().sum(dim=1).mean().item()
            edit_fraction_val = mean_edits_val / X_hat.shape[-1]

            # Call callback for real-time logging
            if self.callback is not None:
                self.callback(i, input_loss_val, output_loss_val, total_loss_val, mean_edits_val, n_iter_wo_improvement)

            if self.verbose and i % self.report_iter == 0:
                logger.info(
                    f"iter={i}\tmean_edits={mean_edits_val:4.1f}\tinput_loss={input_loss_val:4.4}\toutput_loss={output_loss_val:4.4}\t"
                    f"total_loss={total_loss_val:4.4}\tpatience={n_iter_wo_improvement}/{self.early_stopping_iter}\ttime={time.time() - tic:4.4}"
                )

                tic = time.time()

            if self.return_history:
                history["mean_edits"].append(mean_edits_val)
                history["edit_fraction"].append(edit_fraction_val)
                history["input_loss"].append(input_loss_val)
                history["output_loss"].append(output_loss_val)
                history["total_loss"].append(total_loss_val)
                for name, loss_tensor in losses.items():
                    history[name].append(loss_tensor.item())
                if callable(selection_fn):
                    history["selection_loss"].append(selection_loss_val)
                    history["selection_total_loss"].append(selection_total_loss_val)
                for name, component_value in component_values.items():
                    history["component_losses"].setdefault(name, []).append(component_value)
                if trajectory_entry is not None:
                    history["trajectory"].append(trajectory_entry)

            if self._is_improvement(selection_total_loss_val, best_selection_total_loss):
                best_input_loss = input_loss_val
                best_output_loss = output_loss_val
                best_total_loss = total_loss_val
                best_selection_loss = selection_loss_val
                best_selection_total_loss = selection_total_loss_val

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
            if callable(selection_fn):
                logger.info(
                    (
                        "iter=F\tinput_loss={:4.4}\toutput_loss={:4.4}\t"
                        + "total_loss={:4.4}\tselection_loss={:4.4}\t"
                        + "selection_total_loss={:4.4}\ttime={:4.4}"
                    ).format(
                        best_input_loss,
                        best_output_loss,
                        best_total_loss,
                        best_selection_loss,
                        best_selection_total_loss,
                        time.time() - initial_tic,
                    )
                )
            else:
                logger.info(
                    ("iter=F\tinput_loss={:4.4}\toutput_loss={:4.4}\t" + "total_loss={:4.4}\ttime={:4.4}").format(
                        best_input_loss, best_output_loss, best_total_loss, time.time() - initial_tic
                    )
                )

        if self.return_history:
            return best_sequence, history
        return best_sequence


def ledidi_with_callback(
    model: torch.nn.Module,
    X: torch.Tensor,
    y_bar: torch.Tensor | list[torch.Tensor],
    callback: Callable | None = None,
    **kwargs: Any,
) -> torch.Tensor | list:
    """
    Wrapper around ledidi that uses LedidiWithCallback for real-time logging.

    Args:
        model: Oracle model.
        X: One-hot input sequence ``(1, 4, L)``.
        y_bar: Target prediction(s).
        callback: Optional per-iteration logging callable.
        **kwargs: Passed to ``LedidiWithCallback``.

    Returns:
        Designed sequence(s), optionally with designers and/or histories.
    """
    return_designer = kwargs.pop("return_designer", False)
    return_history = kwargs.pop("return_history", False)
    n_repeats = kwargs.pop("n_repeats", 1)
    n_samples = kwargs.pop("n_samples", None)
    device = kwargs.pop("device", "cuda")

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
    X_bar: list[Any] = [[] for _ in range(ny)]
    designers: list[Any] = [[] for _ in range(ny)]
    histories: list[Any] = [[] for _ in range(ny)]

    for i, y_bar_i in enumerate(y_bar):
        y_bar_i = y_bar_i.to(device)

        for _j in range(n_repeats):
            designer = LedidiWithCallback(
                model, shape=X.shape[-2:], return_history=return_history, callback=callback, **kwargs
            ).to(device)
            X_bar_ = designer.fit_transform(X, y_bar_i)

            if return_history:
                X_bar_, history = X_bar_
                histories[i].append(history)

            designers[i].append(designer)

            if n_samples is not None:
                n_iter = n_samples // designer.batch_size + 1
                X_bar_ = torch.cat([designer(X) for _ in range(n_iter)], dim=0)[:n_samples]

            X_bar[i].append(X_bar_)

        X_bar[i] = torch.stack(X_bar[i])

    X_bar = torch.stack(X_bar)  # type: ignore[assignment]

    if n_repeats == 1:
        X_bar = X_bar[:, 0]  # type: ignore[call-overload]
        designers = [d[0] for d in designers]
        histories = None if not return_history else [h[0] for h in histories]
    else:
        # Flatten repeat and sample dims: (ny, n_repeats, n_samples, 4, L) -> (ny, n_repeats * n_samples, 4, L).
        # The block below further squeezes ny to 3D when len(y_bar) == 1.
        X_bar_t: torch.Tensor = X_bar  # type: ignore[assignment]
        X_bar = X_bar_t.flatten(1, 2)  # type: ignore[assignment]

    if len(y_bar) == 1:
        X_bar = X_bar[0]
        designers = designers[0]
        histories = None if not return_history else histories[0]

    ledidi_output = [X_bar]

    if return_designer:
        ledidi_output.append(designers)

    if return_history:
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
    """

    def __init__(
        self,
        oracle: torch.nn.Module,
        original_sequence: torch.Tensor,
        log_every_n: int = 10,
        log_sequences: bool = True,
    ):
        super().__init__()
        self.oracle = oracle
        self.original_sequence = original_sequence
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

        # Log periodically during optimization
        if self.call_count % self.log_every_n == 0:
            if wandb.run:
                with torch.no_grad():
                    # Calculate number of edits from original
                    batch_size = x.shape[0]
                    seq_len = self.original_sequence.shape[1]
                    num_channels = self.original_sequence.shape[2]
                    orig_expanded = self.original_sequence.expand(batch_size, seq_len, num_channels)
                    n_edits = (x.argmax(dim=1) != orig_expanded.argmax(dim=1)).float().sum(dim=1)

                    # Get predictions
                    y = self.oracle(x)  # (B, n_tracks)

                    # Compute sequence composition for first sample in batch
                    stats = compute_sequence_stats(x[0])

                    # Log metrics
                    wandb.log(
                        {
                            "ledidi_realtime/call_count": self.call_count,
                            "ledidi_realtime/mean_edits": n_edits.mean().item(),
                            "ledidi_realtime/min_edits": n_edits.min().item(),
                            "ledidi_realtime/max_edits": n_edits.max().item(),
                            "ledidi_realtime/mean_prediction": y.mean().item(),
                            "ledidi_realtime/std_prediction": y.std().item(),
                            "ledidi_realtime/gc_content": stats["gc_content"],
                            "ledidi_realtime/frac_A": stats["frac_A"],
                            "ledidi_realtime/frac_C": stats["frac_C"],
                            "ledidi_realtime/frac_G": stats["frac_G"],
                            "ledidi_realtime/frac_T": stats["frac_T"],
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

        # Always call oracle
        return self.oracle(x)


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
    ):
        super().__init__()
        self.model = model
        self.target_tracks = target_tracks
        self.reduce = reduce
        self.padding_mode = padding_mode
        self.species = species
        self.fill = fill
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
        if self.fill is not None:
            if isinstance(self.model, BaseModel) and not self.fill.resample_each_call:
                if self._fill_template is None:
                    from regrex.utils.fill_strategies import fill_design_to_length

                    template, _ = fill_design_to_length(
                        x.permute(0, 2, 1),
                        self.model.input_length,
                        self.model.bin_size,
                        self.fill,
                    )
                    self._fill_template = template.detach()
                out = self.model.predict_on_design(
                    x,
                    reduce=self.reduce,
                    target_tracks=self.target_tracks,
                    species=self.species,
                    fill=self.fill,
                    fill_template=self._fill_template,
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
                    fill=self.fill,
                )
        else:
            out = self.model.predict_on_design(
                x,
                padding_mode=self.padding_mode,
                reduce=self.reduce,
                target_tracks=self.target_tracks,
                species=self.species,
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


class LedidiGenerator:
    """Optimizes short sequences using one or more oracle models via Ledidi.

    Multiple models are wrapped in a :class:`MultiModelDesignOracle` that
    concatenates their predictions before computing the loss.
    """

    def __init__(
        self,
        models: list[BaseModel],
        sequence_provider,
        target_configs: list[dict],
        ledidi_params: dict | None = None,
        logging_config: dict | None = None,
        output_path: str = "generated_sequences",
        log_all_predictions: bool = False,
    ):
        # Convert Hydra ListConfig/DictConfig to plain Python types
        if isinstance(models, ListConfig):
            models = list(models)
        if isinstance(target_configs, ListConfig | DictConfig):
            target_configs = OmegaConf.to_container(target_configs, resolve=True)

        self.models: list[BaseModel] = models
        self.sequence_provider = sequence_provider

        # Normalise target_configs to list[dict] (one per model).
        if isinstance(target_configs, list):
            self.target_configs: list[dict] = target_configs
        else:
            self.target_configs = [target_configs] * len(self.models)

        self.ledidi_params = ledidi_params or {}
        self.loss_balance = FixedScaleLossBalance.from_config(
            self.ledidi_params.get("loss_balance"),
            self.ledidi_params.get("edit_penalty_mode", "count"),
        )
        if self.loss_balance is not None and float(self.ledidi_params.get("l", 0.0)) != 0:
            msg = "ledidi_params.l must be 0 when loss_balance is configured; fixed weights replace the legacy l term"
            logger.error(msg)
            raise ValueError(msg)
        self.logging_config = logging_config or {}
        self.output_path = Path(output_path)
        self.log_all_predictions = log_all_predictions

        # Resolve range-based input_mask early so downstream code sees a plain list
        if self.ledidi_params.get("input_mask") is not None:
            self.ledidi_params["input_mask"] = self._resolve_input_mask(self.ledidi_params["input_mask"])

        logger.debug("Initialized LedidiGenerator")
        for m in self.models:
            m.eval()

    def _resolve_input_mask(self, mask_cfg: Any) -> list[int]:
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
        if isinstance(mask_cfg, DictConfig | ListConfig):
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
                if not isinstance(r, list | tuple) or len(r) != 2:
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
        if isinstance(mask_cfg, list | tuple):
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

        sparsity_mode = config.get("sparsity_mode", "ignore")
        default_value = config.get("default_value", 0.0)
        fuzzy_match = config.get("fuzzy_match", True)
        targets_derived_from_model = target_names is not None

        if targets_derived_from_model:
            if not isinstance(target_names, list | tuple) or not target_names:
                msg = "target_names must be a non-empty list of track names"
                logger.error(msg)
                raise ValueError(msg)
            track_targets = {str(name): 0.0 for name in target_names}
        elif not track_targets:
            msg = "Specify track_targets or target_names in target_config"
            logger.error(msg)
            raise ValueError(msg)

        assert isinstance(all_track_names, list)
        y_bar, metadata = create_target_vector(
            track_spec=track_targets,
            all_track_names=all_track_names,
            sparsity_mode=sparsity_mode,
            default_value=default_value,
            fuzzy_match=fuzzy_match,
        )
        y_bar = y_bar.to(device).unsqueeze(0)  # (1, C)
        target_tracks = metadata["selected_tracks"]
        metadata["targets_derived_from_model"] = targets_derived_from_model
        metadata["n_objective_tracks"] = y_bar.shape[1]

        if targets_derived_from_model:
            logger.info(f"Configured {metadata['n_specified_tracks']} model-derived targets")
        else:
            logger.info(f"Configured targets for {metadata['n_specified_tracks']} tracks:")
            for name, value in track_targets.items():
                logger.info(f"  {name}: {value}")

        if sparsity_mode != "ignore":
            logger.info(f"Sparsity mode: {sparsity_mode} (default value: {default_value})")

        return target_tracks, y_bar, metadata

    def _prepare_target_from_indices(
        self,
        device: torch.device,
        config: dict,
    ) -> tuple[list[int], torch.Tensor, dict]:
        """
        Prepare target configuration using legacy track indices.

        Args:
            device: Target device for tensors.
            config: Target config dict.

        Returns:
            Tuple of (target_tracks, y_bar, metadata)
        """

        target_tracks = config.get("tracks")
        if target_tracks is None:
            msg = "'tracks' not specified in target_config"
            logger.error(msg)
            raise ValueError(msg)

        signals = config.get("signals")
        if signals is None:
            msg = "'signals' not specified in target_config"
            logger.error(msg)
            raise ValueError(msg)

        # Convert to tensor
        y_bar = torch.tensor(signals, device=device, dtype=torch.float32).unsqueeze(0)  # (1, n_tracks)

        # Create minimal metadata for compatibility
        metadata = {
            "track_spec": {f"track_{i}": v for i, v in enumerate(signals)},
            "track_indices": list(range(len(signals))),
            "signal_values": signals,
            "selected_tracks": list(target_tracks)
            if not isinstance(target_tracks, int)
            else list(range(target_tracks)),
            "sparsity_mode": "ignore",
            "n_specified_tracks": len(signals),
            "n_total_tracks": len(signals),
            "track_names_resolved": None,
        }

        logger.info(f"Using legacy index-based configuration with {len(signals)} tracks")

        return target_tracks, y_bar, metadata

    @staticmethod
    def _prepare_objective_targets(
        output_loss: torch.nn.Module | None,
        baseline: torch.Tensor,
        configured_targets: torch.Tensor,
        metadata: list[dict],
        track_names: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Prepare model-derived goals for a generation-specific objective."""
        has_derived_targets = any(item.get("targets_derived_from_model", False) for item in metadata)
        if isinstance(output_loss, AbsoluteBoundsObjective):
            if has_derived_targets:
                msg = "AbsoluteBoundsObjective requires absolute lower bounds in target_config.track_targets"
                logger.error(msg)
                raise ValueError(msg)
            if any(item.get("sparsity_mode") != "zero" for item in metadata):
                msg = "AbsoluteBoundsObjective requires sparsity_mode='zero' to expose all oracle outputs"
                logger.error(msg)
                raise ValueError(msg)

            absolute_on_target_indices: list[int] = []
            offset = 0
            for item in metadata:
                n_tracks = item.get("n_objective_tracks", len(item.get("selected_tracks", [])))
                absolute_on_target_indices.extend(offset + int(index) for index in item.get("track_indices", []))
                item["goal_mode"] = "absolute_bounds"
                offset += n_tracks

            prepared_targets = output_loss.prepare_targets(
                baseline,
                configured_targets,
                on_target_indices=absolute_on_target_indices,
                track_names=track_names,
            )
            offset = 0
            for item in metadata:
                local_indices = [int(index) for index in item.get("track_indices", [])]
                values = prepared_targets[0, [offset + index for index in local_indices]].detach().cpu().tolist()
                item["signal_values"] = values
                names = item.get("track_names_resolved")
                if names and len(names) == len(values):
                    item["track_spec"] = dict(zip(names, values, strict=True))
                offset += item.get("n_objective_tracks", len(item.get("selected_tracks", [])))
            return prepared_targets

        if isinstance(output_loss, CompositeTargetObjective):
            if not has_derived_targets:
                msg = "CompositeTargetObjective requires target_names in target_config"
                logger.error(msg)
                raise ValueError(msg)

            on_target_indices: list[int] = []
            offset = 0
            for item in metadata:
                n_tracks = item.get("n_objective_tracks", len(item.get("selected_tracks", [])))
                if item.get("sparsity_mode") == "zero":
                    on_target_indices.extend(offset + int(index) for index in item.get("track_indices", []))
                else:
                    on_target_indices.extend(range(offset, offset + n_tracks))
                item["goal_mode"] = "composite"
                offset += n_tracks

            prepared_targets = output_loss.prepare_targets(baseline, on_target_indices=on_target_indices)
            objective_thresholds = output_loss.objective_thresholds()
            offset = 0
            for item in metadata:
                n_tracks = item.get("n_objective_tracks", len(item.get("selected_tracks", [])))
                local_indices = (
                    [int(index) for index in item.get("track_indices", [])]
                    if item.get("sparsity_mode") == "zero"
                    else list(range(n_tracks))
                )
                values = objective_thresholds[0, [offset + index for index in local_indices]].detach().cpu().tolist()
                item["signal_values"] = values
                names = item.get("track_names_resolved")
                if names and len(names) == len(values):
                    item["track_spec"] = dict(zip(names, values, strict=True))
                offset += n_tracks

            return prepared_targets

        if not isinstance(output_loss, TargetObjective):
            if has_derived_targets:
                msg = "target_names requires TargetObjective or CompositeTargetObjective as ledidi_params.output_loss"
                logger.error(msg)
                raise ValueError(msg)
            return configured_targets

        if output_loss.goal_mode != "fixed" and any(item.get("sparsity_mode") != "ignore" for item in metadata):
            msg = "Model-derived TargetObjective modes require sparsity_mode='ignore'"
            logger.error(msg)
            raise ValueError(msg)
        if has_derived_targets and output_loss.goal_mode == "fixed":
            msg = "target_names cannot be used with TargetObjective goal_mode='fixed'"
            logger.error(msg)
            raise ValueError(msg)

        fixed_targets = configured_targets if output_loss.goal_mode == "fixed" else None
        prepared_targets = output_loss.prepare_targets(baseline, fixed_targets)

        offset = 0
        for item in metadata:
            n_tracks = item.get("n_objective_tracks", len(item.get("selected_tracks", [])))
            values = prepared_targets[0, offset : offset + n_tracks].detach().cpu().tolist()
            item["signal_values"] = values
            item["goal_mode"] = output_loss.goal_mode
            names = item.get("track_names_resolved")
            if names and len(names) == len(values):
                item["track_spec"] = dict(zip(names, values, strict=True))
            offset += n_tracks

        return prepared_targets

    def _objective_reporting_values(
        self,
        results: dict[str, Any],
    ) -> tuple[torch.Tensor, str, str, bool, bool]:
        """Return display values, labels, grouping, and baseline semantics."""
        output_loss = self.ledidi_params.get("output_loss")
        if isinstance(output_loss, AbsoluteBoundsObjective | CompositeTargetObjective):
            thresholds = output_loss.objective_thresholds()
            if thresholds.shape != results["target_predictions"].shape:
                msg = (
                    "Objective thresholds and prepared target metadata must have matching shapes, "
                    f"got {tuple(thresholds.shape)} and {tuple(results['target_predictions'].shape)}"
                )
                logger.error(msg)
                raise ValueError(msg)
            return (
                thresholds,
                "Objective threshold (on >=, off <=)",
                "Required on-target minimum",
                True,
                isinstance(output_loss, CompositeTargetObjective),
            )
        return results["target_predictions"], "Target", "Target", False, False

    def _rank_candidates(
        self,
        original: torch.Tensor,
        candidates: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        output_loss: torch.nn.Module | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        """Rank discrete candidates by budget feasibility and objective loss."""
        if output_loss is None:
            return candidates, predictions, None

        with torch.inference_mode():
            component_losses: dict[str, torch.Tensor] = {}
            if isinstance(output_loss, AbsoluteBoundsObjective | CompositeTargetObjective | TargetObjective):
                output_scores = output_loss.per_sequence_loss(predictions, targets)
                target_attainment = output_loss.per_target_attainment(predictions, targets)
                target_losses = output_loss.per_target_loss(predictions, targets)
                if isinstance(output_loss, AbsoluteBoundsObjective | CompositeTargetObjective):
                    component_losses = output_loss.component_per_sequence_losses(predictions, targets)
            else:
                output_scores = torch.stack(
                    [output_loss(predictions[i : i + 1], targets).reshape(()) for i in range(predictions.shape[0])]
                )
                target_attainment = torch.empty(
                    predictions.shape[0],
                    0,
                    device=predictions.device,
                )
                target_losses = torch.empty_like(target_attainment)

            selection_score_fn = getattr(output_loss, "per_sequence_selection_loss", None)
            has_selection_score = callable(selection_score_fn)
            selection_scores = selection_score_fn(predictions, targets) if has_selection_score else output_scores

        original_indices = original.argmax(dim=1)
        candidate_indices = candidates.argmax(dim=1)
        edit_counts = (candidate_indices != original_indices.expand_as(candidate_indices)).sum(dim=1)
        edit_fractions = edit_counts / candidates.shape[-1]

        edit_mode = self.ledidi_params.get("edit_penalty_mode", "count")
        edit_budget = self.ledidi_params.get("edit_budget_fraction")
        if edit_mode == "count":
            edit_penalties = edit_counts.to(output_scores.dtype)
        elif edit_mode == "fraction":
            edit_penalties = edit_fractions
        else:
            if edit_budget is None:
                msg = "edit_budget_fraction is required when edit_penalty_mode='budget_fraction'"
                logger.error(msg)
                raise ValueError(msg)
            edit_penalties = torch.relu(edit_fractions - float(edit_budget))

        feasible = (
            edit_fractions <= float(edit_budget)
            if edit_mode == "budget_fraction" and edit_budget is not None
            else torch.ones_like(edit_fractions, dtype=torch.bool)
        )
        if self.loss_balance is None:
            weighted_edit = float(self.ledidi_params.get("l", 0.0)) * edit_penalties
            total_scores = output_scores + weighted_edit
            selection_total_scores = selection_scores + weighted_edit
            output_diagnostics = {
                "raw_output_loss": output_scores,
                "raw_edit_loss": edit_penalties,
                "output_scale": torch.ones_like(output_scores),
                "edit_scale": torch.ones_like(edit_penalties),
                "normalized_output_loss": output_scores,
                "normalized_edit_loss": edit_penalties,
                "weighted_output_contribution": output_scores,
                "weighted_edit_contribution": weighted_edit,
                "final_total_loss": total_scores,
            }
            selection_diagnostics = {
                "normalized_selection_loss": selection_scores,
                "weighted_selection_contribution": selection_scores,
                "selection_final_total_loss": selection_total_scores,
            }
        else:
            output_diagnostics = self.loss_balance.compose(output_scores, edit_penalties)
            selection_composite = self.loss_balance.compose(selection_scores, edit_penalties)
            total_scores = output_diagnostics["final_total_loss"]
            selection_total_scores = selection_composite["final_total_loss"]
            selection_diagnostics = {
                "normalized_selection_loss": selection_composite["normalized_output_loss"],
                "weighted_selection_contribution": selection_composite["weighted_output_contribution"],
                "selection_final_total_loss": selection_total_scores,
            }

        order = sorted(
            range(candidates.shape[0]),
            key=lambda i: (
                not bool(feasible[i].item()),
                float(selection_total_scores[i].item()),
                int(edit_counts[i].item()),
            ),
        )
        order_tensor = torch.tensor(order, device=candidates.device)
        candidates = candidates.index_select(0, order_tensor)
        predictions = predictions.index_select(0, order_tensor)

        scores = {
            "original_index": torch.tensor(order, dtype=torch.long),
            "output_loss": output_scores.index_select(0, order_tensor).detach().cpu(),
            "edit_count": edit_counts.index_select(0, order_tensor).detach().cpu(),
            "edit_fraction": edit_fractions.index_select(0, order_tensor).detach().cpu(),
            "edit_penalty": edit_penalties.index_select(0, order_tensor).detach().cpu(),
            "total_score": total_scores.index_select(0, order_tensor).detach().cpu(),
            "feasible": feasible.index_select(0, order_tensor).detach().cpu(),
            "target_attainment": target_attainment.index_select(0, order_tensor).detach().cpu(),
            "target_loss": target_losses.index_select(0, order_tensor).detach().cpu(),
        }
        for name, values in output_diagnostics.items():
            scores[name] = values.index_select(0, order_tensor).detach().cpu()
        if has_selection_score:
            scores["selection_loss"] = selection_scores.index_select(0, order_tensor).detach().cpu()
            scores["selection_total_score"] = selection_total_scores.index_select(0, order_tensor).detach().cpu()
            for name, values in selection_diagnostics.items():
                scores[name] = values.index_select(0, order_tensor).detach().cpu()
        for name, values in component_losses.items():
            scores[f"component__{name}"] = values.index_select(0, order_tensor).detach().cpu()
        if isinstance(output_loss, AbsoluteBoundsObjective):
            sorted_violations = target_losses.index_select(0, order_tensor).detach().cpu()
            scores["predictions"] = predictions.detach().cpu()
            scores["bounds"] = output_loss.objective_thresholds().expand(predictions.shape[0], -1).detach().cpu()
            scores["bound_violations"] = sorted_violations
            scores["exact_min_gap"] = output_loss.exact_min_gap(predictions).detach().cpu()
            normalized_loss_fn = getattr(output_loss, "normalized_per_target_loss", None)
            normalization_scales_fn = getattr(output_loss, "normalization_scales", None)
            adaptive_multipliers_fn = getattr(output_loss, "adaptive_multipliers", None)
            if callable(normalized_loss_fn) and callable(normalization_scales_fn):
                scores["normalized_bound_violations"] = normalized_loss_fn(predictions, targets).detach().cpu()
                scores["normalization_scales"] = (
                    normalization_scales_fn().expand(predictions.shape[0], -1).detach().cpu()
                )
            if callable(adaptive_multipliers_fn):
                scores["adaptive_multipliers"] = (
                    adaptive_multipliers_fn().expand(predictions.shape[0], -1).detach().cpu()
                )
        return candidates, predictions, scores

    def generate(self, target_indices: int | list | None = None) -> dict[str, Any]:
        """Run the full Ledidi sequence-design workflow.

        Returns:
            Dict with original/designed sequences, predictions, history, etc.
        """
        logger.info("Starting sequence generation workflow...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # self.models and self.target_configs are already normalised to lists
        models = self.models
        configs = self.target_configs

        if len(models) != len(configs):
            msg = (
                f"Number of models ({len(models)}) must match number of target_configs ({len(configs)}). "
                "Pass either a single target_config (shared by all models) or one per model."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Move all models to device
        for i, m in enumerate(models):
            models[i] = m.to(device)
            models[i].eval()

        # Log GPU info
        if torch.cuda.is_available():
            n_gpus = torch.cuda.device_count()
            logger.info(f"Available GPUs: {n_gpus}")
            if n_gpus > 1:
                logger.info("Multi-GPU support will be enabled for oracle")
                # Suggest batch size for multi-GPU
                current_batch_size = self.ledidi_params.get("batch_size", 16)
                if current_batch_size < n_gpus * 8:
                    suggested_batch_size = n_gpus * 16
                    logger.warning(
                        f"Current batch_size ({current_batch_size}) may be too small for {n_gpus} GPUs. "
                        f"Consider increasing to {suggested_batch_size} for better GPU utilization."
                    )

        X = self.sequence_provider.get_sequences(1)  # (1, 4, design_length)
        X = X.to(device)
        X.requires_grad = True

        design_length = X.shape[2]
        logger.info(f"Design sequence length: {design_length} bp")

        # Validate input_mask indices against actual sequence length
        input_mask = self.ledidi_params.get("input_mask")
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
                tracks_i, y_bar_i, meta_i = self._prepare_target_from_indices(device, config=config_i)

            per_model_oracles.append(
                DesignOracle(
                    model=model_i,
                    target_tracks=tracks_i,
                    reduce=config_i.get("reduce", "mean"),
                    padding_mode=config_i.get("padding_mode", "random"),
                    species=config_i.get("species", "human"),
                    fill=_coerce_fill_config(config_i.get("fill")),
                )
            )
            all_y_bars.append(y_bar_i)
            all_metadata.append(meta_i)

        # Always wrap in MultiModelDesignOracle for uniform handling
        # (single model is just a list of length 1)
        if len(per_model_oracles) > 1:
            logger.info(f"Using {len(models)} models for multi-model oracle")
        oracle: torch.nn.Module = MultiModelDesignOracle(per_model_oracles)
        y_bar = torch.cat(all_y_bars, dim=1)  # (1, total_n_tracks)
        target_metadata: list[dict] = all_metadata

        # Wrap oracle with logging for real-time tracking
        oracle_wrapped: torch.nn.Module = oracle
        if wandb.run:
            oracle_wrapped = LoggingWrapper(
                oracle=oracle,
                original_sequence=X,
                log_every_n=10,  # Log every 10 forward passes
                log_sequences=True,
            )
            logger.info("Enabled real-time optimization logging")

        # Get original predictions (oracle handles padding)
        with torch.no_grad():
            y_orig = oracle(X).to(device)  # (1, n_tracks)

        logger.info(f"Original predictions: {y_orig.squeeze().cpu().numpy()}")

        # make sure y_bar is same shape as y_orig
        if y_bar.shape[1] != y_orig.shape[1]:
            msg = (
                f"Target shape {y_bar.shape} does not match oracle output shape {y_orig.shape}. "
                f"Check track specification."
            )
            logger.error(msg)
            raise ValueError(msg)

        output_loss = self.ledidi_params.get("output_loss")
        all_track_names = (
            [name for names in self._get_all_track_names() for name in names]
            if isinstance(output_loss, AbsoluteBoundsObjective)
            else None
        )
        y_bar = self._prepare_objective_targets(
            output_loss,
            y_orig,
            y_bar,
            target_metadata,
            track_names=all_track_names,
        )
        if isinstance(output_loss, AbsoluteBoundsObjective):
            logger.info(f"Objective threshold (on >=, off <=): {y_bar.squeeze().cpu().numpy()}")
        elif isinstance(output_loss, CompositeTargetObjective):
            logger.info(f"Baseline metadata (relative objective): {y_bar.squeeze().cpu().numpy()}")
            logger.info(
                f"Objective threshold (on >=, off <=): {output_loss.objective_thresholds().squeeze().cpu().numpy()}"
            )
        else:
            logger.info(f"Target predictions: {y_bar.squeeze().cpu().numpy()}")

        # Ensure return_history is enabled for logging and instantiate loss functions
        ledidi_params_with_history = self.ledidi_params.copy()
        ledidi_params_with_history["return_history"] = True

        # Create callback for real-time loss logging
        def loss_callback(iteration, input_loss, output_loss, total_loss, mean_edits, n_iter_wo_improvement):
            """Callback to log losses and edit count in real-time during optimization."""
            if wandb.run:
                wandb.log(
                    {
                        "ledidi_realtime/iteration": iteration,
                        "ledidi_realtime/input_loss": input_loss,
                        "ledidi_realtime/output_loss": output_loss,
                        "ledidi_realtime/total_loss": total_loss,
                        "ledidi_realtime/mean_edits": mean_edits,
                        "ledidi_realtime/edit_fraction": mean_edits / design_length,
                        "ledidi_realtime/patience_used": n_iter_wo_improvement,
                    },
                    step=iteration,
                )

        logger.info(f"Running ledidi optimization on {design_length} bp sequence...")
        result = ledidi_with_callback(oracle_wrapped, X, y_bar, callback=loss_callback, **ledidi_params_with_history)

        # Handle result - ledidi (history is always returned now)
        if isinstance(result, list):
            # List format: check what's included based on params
            if self.ledidi_params.get("return_designer", False):
                X_bar, _, history = result  # X_bar, designers, history // not used atm tho
            else:
                X_bar, history = result
        else:
            # Single tensor returned (shouldn't happen since we force return_history)
            X_bar = result
            history = None

        X_bar = X_bar.to(device)

        # Log how many sequences were generated
        n_sequences = X_bar.shape[0]
        if n_sequences > 1:
            logger.info(f"Generated {n_sequences} sequences (keeping all)")

        logger.info(f"Optimized sequence shape: {X_bar.shape}")

        # Get final predictions in batches to avoid OOM for large models/many sequences
        inference_batch_size = self.ledidi_params.get("batch_size", 16)
        if not isinstance(inference_batch_size, int) or inference_batch_size <= 0:
            msg = f"ledidi_params.batch_size must be a positive int, got {inference_batch_size!r}"
            logger.error(msg)
            raise ValueError(msg)

        with torch.inference_mode():
            y_hat = torch.cat(
                [oracle(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                dim=0,
            )

        X_bar, y_hat, candidate_scores = self._rank_candidates(
            X,
            X_bar,
            y_hat,
            y_bar,
            output_loss,
        )

        logger.info(f"Final predictions (best): {y_hat[0].squeeze().cpu().numpy()}")
        if y_hat.shape[0] > 1:
            logger.info(f"All {y_hat.shape[0]} final predictions:")
            for i in range(y_hat.shape[0]):
                logger.info(f"  Seq {i + 1}: {y_hat[i].cpu().numpy()}")

        # Package results
        improvements = y_hat - y_orig

        # Compute all-track predictions if needed
        all_predictions_original = None
        all_predictions_designed = None
        # Check sparsity mode across all per-model metadata
        sparsity_modes = [m.get("sparsity_mode", "ignore") for m in target_metadata]

        if all(s == "zero" for s in sparsity_modes):
            # Oracle already returns all tracks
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
                )
                with torch.no_grad():
                    all_predictions_original = oracle_all(X).to(device)
                    all_predictions_designed = torch.cat(
                        [oracle_all(chunk).to(device) for chunk in torch.split(X_bar, inference_batch_size)],
                        dim=0,
                    )
                logger.info(f"Computed all-track predictions: {all_predictions_designed.shape}")

        # Compute edit counts vs original
        n_sequences = X_bar.shape[0]
        orig_indices = X.argmax(dim=1).cpu()  # (1, design_length)
        designed_indices = X_bar.argmax(dim=1).cpu()  # (n_seqs, design_length)
        edit_counts = (designed_indices != orig_indices.expand_as(designed_indices)).sum(dim=1)  # (n_seqs,)
        logger.info(f"Edit counts vs original: {edit_counts.cpu().numpy()}")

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

        results = {
            "original_sequences": X,
            "designed_sequences": X_bar,
            "original_predictions": y_orig,
            "designed_predictions": y_hat,
            "target_predictions": y_bar,
            "improvements": improvements,
            "all_predictions_original": all_predictions_original,
            "all_predictions_designed": all_predictions_designed,
            "edit_counts": edit_counts,
            "pairwise_edit_counts": pairwise_edit_counts,
            "original_stats": original_stats,
            "designed_stats": designed_stats,
            "optimization_history": history,
            "candidate_scores": candidate_scores,
            "sequence_snapshots": sequence_snapshots,
            "sequence_metadata": self.sequence_provider.get_metadata(),
            "target_metadata": target_metadata,
            "model_info": {
                "design_length": design_length,
                "model_class": [m.__class__.__name__ for m in self.models],
            },
            "generation_params": {
                "target_configs": self.target_configs,
                "ledidi_params": self.ledidi_params,
            },
        }

        logger.info("Generation complete!")
        logger.info(f"  Per-track improvements: {improvements.squeeze().cpu().numpy()}")
        for i in range(n_sequences):
            edit_pct = 100.0 * edit_counts[i].item() / design_length
            logger.info(f"  Seq {i + 1}: {edit_counts[i].item()} edits ({edit_pct:.1f}% of {design_length} bp)")

        # Save sequences to disk
        save_paths = self._save_sequences(results)
        results["save_paths"] = save_paths

        return results

    def _compute_target(
        self, y_orig: torch.Tensor, target_improvement: torch.Tensor, target_indices=None
    ) -> torch.Tensor:
        return y_orig + target_improvement

    def _one_hot_to_sequences(self, one_hot_tensor: torch.Tensor) -> list[str]:
        """Convert batch of one-hot tensors to list of nucleotide strings.

        Args:
            one_hot_tensor: (B, 4, L) tensor

        Returns:
            List of nucleotide sequence strings
        """
        if one_hot_tensor.dim() == 2:
            return [one_hot_to_seq_torch(one_hot_tensor, channels_first=True)]
        return [one_hot_to_seq_torch(one_hot_tensor[i], channels_first=True) for i in range(one_hot_tensor.shape[0])]

    def _get_all_track_names(self) -> list[list[str]]:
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
        return per_model_names

    @staticmethod
    def _aggregate_metadata(target_metadata: list[dict]) -> dict:
        """Aggregate per-model metadata dicts into a combined view.

        Concatenates ``track_names_resolved``, ``track_indices``,
        ``signal_values``, and ``track_spec`` across all models.  For scalar
        fields the first model's value is used.

        Returns:
            Combined metadata dict with the same keys as a single-model
            metadata dict, suitable for downstream FASTA / W&B helpers.
        """
        track_names_resolved: list[str] = []
        track_indices: list[int] = []
        signal_values: list[float] = []
        track_spec: dict = {}
        sparsity_mode = "ignore"
        offset = 0

        for meta in target_metadata:
            names = meta.get("track_names_resolved")
            if names:
                track_names_resolved.extend(names)
            indices = meta.get("track_indices", [])
            # Offset indices so they refer to the concatenated prediction vector
            track_indices.extend(idx + offset for idx in indices)
            sigs = meta.get("signal_values", [])
            signal_values.extend(sigs)
            spec = meta.get("track_spec", {})
            track_spec.update(spec)
            sm = meta.get("sparsity_mode", "ignore")
            if sm != "ignore":
                sparsity_mode = sm
            offset += meta.get("n_total_tracks", len(indices))

        return {
            "track_names_resolved": track_names_resolved or None,
            "track_indices": track_indices,
            "signal_values": signal_values,
            "track_spec": track_spec,
            "sparsity_mode": sparsity_mode,
            "n_specified_tracks": sum(m.get("n_specified_tracks", 0) for m in target_metadata),
            "n_total_tracks": offset,
        }

    def _save_candidate_scores(self, results: dict[str, Any]) -> Path | None:
        """Save ranked candidate metrics as a tab-separated table."""
        scores = results.get("candidate_scores")
        if not scores:
            return None

        metadata = self._aggregate_metadata(results.get("target_metadata", []))
        names = metadata.get("track_names_resolved") or []
        n_targets = scores["target_attainment"].shape[1]
        if len(names) != n_targets:
            all_names = [name for model_names in self._get_all_track_names() for name in model_names]
            names = all_names if len(all_names) == n_targets else [f"target_{i}" for i in range(n_targets)]

        score_path = self.output_path / "candidate_scores.tsv"
        base_columns = [
            "rank",
            "original_index",
            "feasible",
            "output_loss",
            "edit_count",
            "edit_fraction",
            "edit_penalty",
            "total_score",
            "raw_output_loss",
            "raw_edit_loss",
            "output_scale",
            "edit_scale",
            "normalized_output_loss",
            "normalized_edit_loss",
            "weighted_output_contribution",
            "weighted_edit_contribution",
            "final_total_loss",
        ]
        if "selection_loss" in scores:
            base_columns.extend(
                [
                    "selection_loss",
                    "selection_total_score",
                    "normalized_selection_loss",
                    "weighted_selection_contribution",
                    "selection_final_total_loss",
                ]
            )
        component_columns = sorted(key for key in scores if key.startswith("component__"))
        output_loss = self.ledidi_params.get("output_loss")
        attainment_label = "bound_margin" if isinstance(output_loss, AbsoluteBoundsObjective) else "attainment"
        attainment_columns = [f"{attainment_label}__{i}__{name}" for i, name in enumerate(names)]
        prediction_columns: list[str] = []
        bound_columns: list[str] = []
        violation_columns: list[str] = []
        normalization_scale_columns: list[str] = []
        normalized_violation_columns: list[str] = []
        adaptive_multiplier_columns: list[str] = []
        if isinstance(output_loss, AbsoluteBoundsObjective):
            on_target_indices = set(output_loss.on_target_indices.detach().cpu().tolist())
            prediction_columns = [f"prediction__{i}__{name}" for i, name in enumerate(names)]
            bound_columns = [
                f"{'lower' if i in on_target_indices else 'upper'}_bound__{i}__{name}" for i, name in enumerate(names)
            ]
            violation_columns = [f"bound_violation__{i}__{name}" for i, name in enumerate(names)]
            if "normalization_scales" in scores:
                normalization_scale_columns = [f"normalization_scale__{i}__{name}" for i, name in enumerate(names)]
                normalized_violation_columns = [
                    f"normalized_bound_violation__{i}__{name}" for i, name in enumerate(names)
                ]
            if "adaptive_multipliers" in scores:
                adaptive_multiplier_columns = [f"adaptive_multiplier__{i}__{name}" for i, name in enumerate(names)]
            base_columns.append("exact_min_gap")

        with open(score_path, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    base_columns
                    + component_columns
                    + attainment_columns
                    + prediction_columns
                    + bound_columns
                    + violation_columns
                    + normalization_scale_columns
                    + normalized_violation_columns
                    + adaptive_multiplier_columns
                ),
                delimiter="\t",
            )
            writer.writeheader()
            for i in range(scores["total_score"].shape[0]):
                row = {
                    "rank": i + 1,
                    "original_index": int(scores["original_index"][i].item()),
                    "feasible": bool(scores["feasible"][i].item()),
                    "output_loss": float(scores["output_loss"][i].item()),
                    "edit_count": int(scores["edit_count"][i].item()),
                    "edit_fraction": float(scores["edit_fraction"][i].item()),
                    "edit_penalty": float(scores["edit_penalty"][i].item()),
                    "total_score": float(scores["total_score"][i].item()),
                }
                for name in (
                    "raw_output_loss",
                    "raw_edit_loss",
                    "output_scale",
                    "edit_scale",
                    "normalized_output_loss",
                    "normalized_edit_loss",
                    "weighted_output_contribution",
                    "weighted_edit_contribution",
                    "final_total_loss",
                ):
                    row[name] = float(scores[name][i].item())
                if "selection_loss" in scores:
                    row["selection_loss"] = float(scores["selection_loss"][i].item())
                    row["selection_total_score"] = float(scores["selection_total_score"][i].item())
                    row["normalized_selection_loss"] = float(scores["normalized_selection_loss"][i].item())
                    row["weighted_selection_contribution"] = float(scores["weighted_selection_contribution"][i].item())
                    row["selection_final_total_loss"] = float(scores["selection_final_total_loss"][i].item())
                if isinstance(output_loss, AbsoluteBoundsObjective):
                    row["exact_min_gap"] = float(scores["exact_min_gap"][i].item())
                for column in component_columns:
                    row[column] = float(scores[column][i].item())
                for j, column in enumerate(attainment_columns):
                    row[column] = float(scores["target_attainment"][i, j].item())
                for j, column in enumerate(prediction_columns):
                    row[column] = float(scores["predictions"][i, j].item())
                for j, column in enumerate(bound_columns):
                    row[column] = float(scores["bounds"][i, j].item())
                for j, column in enumerate(violation_columns):
                    row[column] = float(scores["bound_violations"][i, j].item())
                for j, column in enumerate(normalization_scale_columns):
                    row[column] = float(scores["normalization_scales"][i, j].item())
                for j, column in enumerate(normalized_violation_columns):
                    row[column] = float(scores["normalized_bound_violations"][i, j].item())
                for j, column in enumerate(adaptive_multiplier_columns):
                    row[column] = float(scores["adaptive_multipliers"][i, j].item())
                writer.writerow(row)

        logger.info(f"Saved ranked candidate scores to {score_path}")
        return score_path

    @staticmethod
    def _history_runs(history: object) -> list[dict[str, Any]]:
        """Normalize single- and multi-repeat histories to a list."""
        if isinstance(history, dict):
            return [history]
        if isinstance(history, list) and all(isinstance(item, dict) for item in history):
            return history
        return []

    def _save_optimization_histories(self, history: object) -> list[Path]:
        """Save scalar optimization and component-loss histories as TSV files."""
        runs = self._history_runs(history)
        paths: list[Path] = []
        for repeat_index, run in enumerate(runs):
            input_losses = run.get("input_loss", [])
            if not input_losses:
                continue
            component_losses = run.get("component_losses", {})
            component_names = sorted(component_losses) if isinstance(component_losses, dict) else []
            selection_names = [name for name in ("selection_loss", "selection_total_loss") if run.get(name)]
            balance_names = [
                name
                for name in (
                    "raw_output_loss",
                    "raw_edit_loss",
                    "output_scale",
                    "edit_scale",
                    "normalized_output_loss",
                    "normalized_edit_loss",
                    "weighted_output_contribution",
                    "weighted_edit_contribution",
                    "final_total_loss",
                )
                if run.get(name)
            ]
            columns = [
                "iteration",
                "mean_edits",
                "edit_fraction",
                "input_loss",
                "output_loss",
                "total_loss",
                *balance_names,
                *selection_names,
                *[f"component__{name}" for name in component_names],
            ]
            suffix = "" if len(runs) == 1 else f"_repeat{repeat_index + 1}"
            output_path = self.output_path / f"optimization_history{suffix}.tsv"
            with open(output_path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
                writer.writeheader()
                for iteration in range(len(input_losses)):
                    row: dict[str, int | float] = {"iteration": iteration + 1}
                    for name in (
                        "mean_edits",
                        "edit_fraction",
                        "input_loss",
                        "output_loss",
                        "total_loss",
                        *balance_names,
                        *selection_names,
                    ):
                        values = run.get(name, [])
                        if iteration < len(values):
                            row[name] = values[iteration]
                    for name in component_names:
                        values = component_losses.get(name, [])
                        if iteration < len(values):
                            row[f"component__{name}"] = values[iteration]
                    writer.writerow(row)
            paths.append(output_path)
            logger.info(f"Saved optimization history to {output_path}")
        return paths

    def _save_optimization_trajectories(self, history: object) -> list[Path]:
        """Save analysis-ready discrete sequences and probability matrices."""
        runs = self._history_runs(history)
        paths: list[Path] = []
        for repeat_index, run in enumerate(runs):
            trajectory = run.get("trajectory", [])
            if not trajectory:
                continue
            component_names = sorted({name for entry in trajectory for name in entry.get("component_losses", {})})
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
            balance_names = (
                "raw_output_loss",
                "raw_edit_loss",
                "output_scale",
                "edit_scale",
                "normalized_output_loss",
                "normalized_edit_loss",
                "weighted_output_contribution",
                "weighted_edit_contribution",
                "final_total_loss",
            )
            for name in balance_names:
                if all(name in entry and f"sampled_{name}" in entry for entry in trajectory):
                    arrays[name] = np.asarray([entry[name] for entry in trajectory], dtype=np.float32)
                    arrays[f"sampled_{name}"] = np.stack(
                        [entry[f"sampled_{name}"].numpy() for entry in trajectory]
                    ).astype(np.float32)
            if all("selection_loss" in entry for entry in trajectory):
                arrays["selection_loss"] = np.asarray(
                    [entry["selection_loss"] for entry in trajectory], dtype=np.float32
                )
                arrays["sampled_selection_loss"] = np.stack(
                    [entry["sampled_selection_loss"].numpy() for entry in trajectory]
                ).astype(np.float32)
                arrays["selection_total_loss"] = np.asarray(
                    [entry["selection_total_loss"] for entry in trajectory], dtype=np.float32
                )
                arrays["sampled_selection_total_loss"] = np.stack(
                    [entry["sampled_selection_total_loss"].numpy() for entry in trajectory]
                ).astype(np.float32)
            state_names = sorted({name for entry in trajectory for name in entry.get("objective_state", {})})
            for name in state_names:
                values = [entry.get("objective_state", {}).get(name) for entry in trajectory]
                if any(value is None for value in values):
                    msg = f"objective state {name!r} is missing from one or more trajectory checkpoints"
                    logger.error(msg)
                    raise ValueError(msg)
                arrays[f"objective_state__{name}"] = np.stack([value.numpy() for value in values])
            for name in component_names:
                arrays[f"component__{name}"] = np.asarray(
                    [entry.get("component_losses", {}).get(name, np.nan) for entry in trajectory],
                    dtype=np.float32,
                )
                arrays[f"sampled_component__{name}"] = np.stack(
                    [entry["sampled_component_losses"][name].numpy() for entry in trajectory]
                ).astype(np.float32)
            suffix = "" if len(runs) == 1 else f"_repeat{repeat_index + 1}"
            output_path = self.output_path / f"optimization_trajectory{suffix}.npz"
            np.savez_compressed(output_path, **cast(dict[str, Any], arrays))
            paths.append(output_path)
            logger.info(f"Saved optimization trajectory to {output_path}")
        return paths

    def _save_sequences(
        self,
        results: dict[str, Any],
    ):
        """Save designed sequences to simple text files.

        Args:
            results: Results dictionary from generate()
        """

        self.output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving sequences to {self.output_path}...")

        # Convert sequences to strings
        original_seq = self._one_hot_to_sequences(results["original_sequences"])[0]
        designed_seqs = self._one_hot_to_sequences(results["designed_sequences"])
        n_designed = len(designed_seqs)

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
            suffix = "" if n_designed == 1 else f"_rank{i + 1}"
            designed_path = self.output_path / f"designed_sequence{suffix}.txt"

            with open(designed_path, "w") as f:
                des_pred = (
                    results["designed_predictions"][i].cpu().numpy()
                    if n_designed > 1
                    else results["designed_predictions"].squeeze().cpu().numpy()
                )
                target_pred = results["target_predictions"].squeeze().cpu().numpy()
                objective_values, objective_label, _, separate_target_groups, has_relative_baseline = (
                    self._objective_reporting_values(results)
                )
                objective_values_np = objective_values.squeeze().cpu().numpy()
                improvements = (
                    results["improvements"][i].cpu().numpy()
                    if n_designed > 1
                    else results["improvements"].squeeze().cpu().numpy()
                )

                f.write(f"# Designed Sequence (Rank {i + 1}/{n_designed})\n")
                f.write(f"# Prediction: {des_pred}\n")
                if has_relative_baseline:
                    f.write(f"# Baseline metadata (relative objective): {target_pred}\n")
                    f.write(f"# {objective_label}: {objective_values_np}\n")
                elif separate_target_groups:
                    f.write(f"# {objective_label}: {objective_values_np}\n")
                else:
                    f.write(f"# Target: {target_pred}\n")
                f.write(f"# Improvement: {improvements}\n")
                f.write(designed_seq + "\n")

            designed_paths.append(designed_path)
            logger.info(f"Saved designed sequence {i + 1}/{n_designed} to {designed_path}")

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
        track_indices = agg_meta["track_indices"]
        sparsity_mode = agg_meta["sparsity_mode"]
        per_model_track_names = self._get_all_track_names()
        all_track_names_flat = [n for names in per_model_track_names for n in names]

        fasta_path = self.output_path / "sequences.fasta"
        with open(fasta_path, "w") as f:
            # Header: all target names from the oracle model
            if all_track_names_flat:
                f.write(f">target names: {', '.join(all_track_names_flat)}\n")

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
                if track_spec and track_names_resolved:
                    # Main header with targeted tracks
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
                        if sparsity_mode == "zero" and track_indices:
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
                    rank_suffix = f" | rank={i + 1}/{n_designed}" if n_designed > 1 else ""
                    header = f"designed{rank_suffix} | prediction={des_pred} | improvement={improvements_vec.numpy()}"
                    f.write(f">{header}\n")

                f.write(designed_seq + "\n")

        logger.info(f"Saved FASTA to {fasta_path}")
        score_path = self._save_candidate_scores(results)
        history_paths = self._save_optimization_histories(results.get("optimization_history"))
        trajectory_paths = self._save_optimization_trajectories(results.get("optimization_history"))
        logger.info("Sequence saving complete!")

        return {
            "original": str(original_path),
            "designed": [str(p) for p in designed_paths],
            "fasta": str(fasta_path),
            "scores": str(score_path) if score_path is not None else None,
            "history": [str(path) for path in history_paths],
            "trajectory": [str(path) for path in trajectory_paths],
            "evolution": str(self.output_path / "sequence_evolution.txt")
            if results.get("sequence_snapshots")
            else None,
        }

    def _log_summary_stats(self, results: dict[str, Any]):
        improvements = results["improvements"].squeeze().cpu().numpy()
        logger.info("Generation Summary:")
        logger.info(f"  Improvement: {improvements}")

    def _log_optimization_history(self, history: dict[str, Any]):
        """Log the complete optimization trajectory to wandb."""

        if not wandb.run or not history:
            return

        logger.info("Logging optimization history to W&B...")

        # Log each iteration's metrics
        mean_edits_list = history.get("mean_edits", [])
        selection_losses = history.get("selection_loss", [])
        selection_total_losses = history.get("selection_total_loss", [])
        component_losses = history.get("component_losses", {})
        balance_names = (
            "raw_output_loss",
            "raw_edit_loss",
            "output_scale",
            "edit_scale",
            "normalized_output_loss",
            "normalized_edit_loss",
            "weighted_output_contribution",
            "weighted_edit_contribution",
            "final_total_loss",
        )
        for i, (input_loss, output_loss, total_loss) in enumerate(
            zip(history["input_loss"], history["output_loss"], history["total_loss"], strict=False)
        ):
            entry = {
                "ledidi/iteration": i + 1,
                "ledidi/input_loss": input_loss,
                "ledidi/output_loss": output_loss,
                "ledidi/total_loss": total_loss,
            }
            if i < len(mean_edits_list):
                entry["ledidi/mean_edits"] = mean_edits_list[i]
            if i < len(selection_losses):
                entry["ledidi/selection_loss"] = selection_losses[i]
            if i < len(selection_total_losses):
                entry["ledidi/selection_total_loss"] = selection_total_losses[i]
            for name in balance_names:
                values = history.get(name, [])
                if i < len(values):
                    entry[f"ledidi__{name}"] = values[i]
            if isinstance(component_losses, dict):
                for name, values in component_losses.items():
                    if i < len(values):
                        entry[f"ledidi/component/{name}"] = values[i]
            wandb.log(entry, step=i + 1)

        logger.info(f"Logged {len(history['input_loss'])} optimization steps")

    def _analyze_sequence_changes(self, original_seq, designed_seq, sequence_snapshots=None):
        """Analyze which positions changed during optimization."""

        # Convert to nucleotide indices
        orig_indices = original_seq.argmax(dim=1).cpu().numpy()[0]  # (L,)
        designed_indices = designed_seq.argmax(dim=1).cpu().numpy()[0]  # (L,)

        # Find changed positions
        changed_mask = orig_indices != designed_indices
        changed_positions = np.where(changed_mask)[0]

        # Nucleotide map

        # Create change summary
        changes = {
            "n_changes": len(changed_positions),
            "positions": changed_positions.tolist(),
            "changes_per_position": changed_mask.astype(int).tolist(),
        }

        # If we have snapshots, track mutation frequency across time
        if sequence_snapshots:
            mutation_frequency = np.zeros(len(orig_indices))
            for snapshot in sequence_snapshots:
                snap_indices = snapshot["sequence"].argmax(dim=0).cpu().numpy()
                mutation_frequency += (snap_indices != orig_indices).astype(int)

            changes["mutation_frequency"] = mutation_frequency.tolist()
            changes["most_mutated_positions"] = np.argsort(mutation_frequency)[-10:].tolist()

        return changes

    def _log_sequence_analysis(self, results: dict[str, Any], sequence_snapshots=None):
        """Log signal heatmaps comparing objective references and designs."""
        del sequence_snapshots
        if not wandb.run:
            return

        logger.info("Creating signal heatmaps for W&B...")

        import matplotlib.pyplot as plt
        import seaborn as sns

        original_pred = np.atleast_1d(results["original_predictions"].squeeze().cpu().numpy())
        objective_values, full_objective_label, on_target_label, separate_target_groups, _ = (
            self._objective_reporting_values(results)
        )
        objective_pred = np.atleast_1d(objective_values.squeeze().cpu().numpy())
        designed_preds = results["designed_predictions"].cpu().numpy()
        if designed_preds.ndim == 1:
            designed_preds = designed_preds[np.newaxis, :]

        target_metadata = results.get("target_metadata", [])
        agg_meta = self._aggregate_metadata(target_metadata)
        track_names_resolved = agg_meta["track_names_resolved"]
        track_indices = agg_meta["track_indices"]
        sparsity_mode = agg_meta["sparsity_mode"]
        n_tracks = len(original_pred)

        model_track_names = [name for names in self._get_all_track_names() for name in names]
        if sparsity_mode == "ignore" and track_names_resolved:
            display_track_names = list(track_names_resolved)
        elif len(model_track_names) == n_tracks:
            display_track_names = model_track_names
        else:
            display_track_names = [f"Track_{index}" for index in range(n_tracks)]

        n_seqs = designed_preds.shape[0]
        n_shown = min(5, n_seqs)
        data_matrix = np.vstack(
            [
                original_pred[np.newaxis, :],
                objective_pred[np.newaxis, :],
                designed_preds[:n_shown],
            ]
        )
        row_labels = ["Original", full_objective_label] + [f"Designed_{index + 1}" for index in range(n_shown)]

        full_order = list(range(n_tracks))
        n_on_targets = 0
        if separate_target_groups and sparsity_mode == "zero" and track_indices:
            on_target_set = set(track_indices)
            full_order = list(track_indices) + [index for index in range(n_tracks) if index not in on_target_set]
            n_on_targets = len(track_indices)
        full_matrix = data_matrix[:, full_order]
        full_track_names = [display_track_names[index] for index in full_order]
        if len(full_track_names) <= 60:
            full_xticklabels: list[str] | bool = full_track_names
        elif n_on_targets:
            full_xticklabels = [name if index < n_on_targets else "" for index, name in enumerate(full_track_names)]
        else:
            full_xticklabels = False

        def finish_heatmap(ax, *, separate_groups: bool) -> None:
            ax.axhline(2, color="white", linewidth=6)
            if separate_groups:
                ax.axvline(n_on_targets, color="white", linewidth=3)
                ax.set_xlabel(
                    f"Tracks (on-targets first: {n_on_targets}; off-targets: {n_tracks - n_on_targets})",
                    fontsize=10,
                )
            else:
                ax.set_xlabel("Tracks", fontsize=10)
            ax.set_ylabel("Sequence", fontsize=10)
            plt.xticks(rotation=90, ha="right", fontsize=8)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()

        heatmap_title = (
            "Signal Comparison: All Tracks"
            if sparsity_mode == "zero"
            else f"Signal Comparison: Selected Tracks ({len(display_track_names)})"
        )
        figure_width = min(30, max(12, len(full_track_names) * 0.3))
        fig, ax = plt.subplots(figsize=(figure_width, len(row_labels) * 0.8))
        sns.heatmap(
            full_matrix,
            xticklabels=full_xticklabels,
            yticklabels=row_labels,
            cmap="RdYlBu_r",
            center=0,
            cbar_kws={"label": "Signal Value"},
            ax=ax,
        )
        ax.set_title(heatmap_title, fontsize=12, fontweight="bold")
        finish_heatmap(ax, separate_groups=n_on_targets > 0)
        wandb.log({"signals/heatmap_all_tracks": wandb.Image(fig)})
        plt.close(fig)

        full_matrix_norm = full_matrix.copy()
        for index in range(full_matrix_norm.shape[0]):
            row = full_matrix_norm[index]
            row_min, row_max = row.min(), row.max()
            if row_max - row_min > 1e-10:
                full_matrix_norm[index] = (row - row_min) / (row_max - row_min)

        normalized_title = (
            "Normalized Signal: All Tracks (Per-Sequence Scaling)"
            if sparsity_mode == "zero"
            else "Normalized Signal: Selected Tracks (Per-Sequence Scaling)"
        )
        fig, ax = plt.subplots(figsize=(figure_width, len(row_labels) * 0.8))
        sns.heatmap(
            full_matrix_norm,
            xticklabels=full_xticklabels,
            yticklabels=row_labels,
            cmap="viridis",
            vmin=0,
            vmax=1,
            cbar_kws={"label": "Normalized Signal (0-1 per sequence)"},
            ax=ax,
        )
        ax.set_title(normalized_title, fontsize=12, fontweight="bold")
        finish_heatmap(ax, separate_groups=n_on_targets > 0)
        wandb.log({"signals/heatmap_all_tracks_normalized": wandb.Image(fig)})
        plt.close(fig)

        if sparsity_mode == "zero" and track_names_resolved and len(track_names_resolved) < n_tracks:
            data_matrix_focused = data_matrix[:, track_indices] if track_indices else data_matrix
            targeted_track_names = track_names_resolved
            focused_row_labels = ["Original", on_target_label] + [f"Designed_{index + 1}" for index in range(n_shown)]
            signal_values = agg_meta["signal_values"]
            center_val = float(np.mean(signal_values)) if signal_values else 0.0
            show_annotations = len(targeted_track_names) <= 12

            fig, ax = plt.subplots(figsize=(max(8, len(targeted_track_names) * 0.8), len(row_labels) * 0.8))
            sns.heatmap(
                data_matrix_focused,
                xticklabels=targeted_track_names,
                yticklabels=focused_row_labels,
                cmap="RdYlBu_r",
                center=center_val,
                annot=show_annotations,
                fmt=".2g",
                annot_kws={"fontsize": 7},
                cbar_kws={"label": "Signal Value"},
                ax=ax,
            )
            ax.axhline(2, color="white", linewidth=6)
            ax.set_xlabel("Targeted Tracks", fontsize=10)
            ax.set_ylabel("Sequence", fontsize=10)
            ax.set_title("Signal Comparison: Targeted Tracks", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()
            wandb.log({"signals/heatmap_targeted_tracks": wandb.Image(fig)})
            plt.close(fig)

            data_matrix_focused_norm = data_matrix_focused.copy()
            for index in range(data_matrix_focused_norm.shape[0]):
                row = data_matrix_focused_norm[index]
                row_min, row_max = row.min(), row.max()
                if row_max - row_min > 1e-10:
                    data_matrix_focused_norm[index] = (row - row_min) / (row_max - row_min)

            fig, ax = plt.subplots(figsize=(max(8, len(targeted_track_names) * 0.8), len(row_labels) * 0.8))
            sns.heatmap(
                data_matrix_focused_norm,
                xticklabels=targeted_track_names,
                yticklabels=focused_row_labels,
                cmap="viridis",
                vmin=0,
                vmax=1,
                annot=show_annotations,
                fmt=".2g",
                annot_kws={"fontsize": 7},
                cbar_kws={"label": "Normalized Signal (0-1 per sequence)"},
                ax=ax,
            )
            ax.axhline(2, color="white", linewidth=6)
            ax.set_xlabel("Targeted Tracks", fontsize=10)
            ax.set_ylabel("Sequence", fontsize=10)
            ax.set_title("Normalized Signal: Targeted Tracks (Per-Sequence Scaling)", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right", fontsize=9)
            plt.yticks(rotation=0, fontsize=10)
            plt.tight_layout()
            wandb.log({"signals/heatmap_targeted_tracks_normalized": wandb.Image(fig)})
            plt.close(fig)

            comparison_data = []
            for index, track_name in enumerate(targeted_track_names):
                prediction_index = track_indices[index] if track_indices else index
                orig_val = original_pred[prediction_index]
                objective_val = objective_pred[prediction_index]
                best_designed_val = designed_preds[0, prediction_index]
                improvement = best_designed_val - orig_val
                comparison_data.append(
                    [
                        track_name,
                        f"{orig_val:.4f}",
                        f"{objective_val:.4f}",
                        f"{best_designed_val:.4f}",
                        f"{improvement:+.4f}",
                    ]
                )

            wandb.log(
                {
                    "signals/track_comparison_table": wandb.Table(
                        columns=["Track", "Original", on_target_label, "Designed (Best)", "Improvement"],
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
        target_pred = results["target_predictions"]
        objective_values, full_objective_label, on_target_label, separate_target_groups, has_relative_baseline = (
            self._objective_reporting_values(results)
        )

        target_metadata = results.get("target_metadata", [])
        agg_meta = self._aggregate_metadata(target_metadata)
        track_names_resolved = agg_meta["track_names_resolved"] or []
        track_indices = agg_meta["track_indices"]
        sparsity_mode = agg_meta["sparsity_mode"]

        # Per-track design table
        design_per_track_rows = []
        if track_names_resolved:
            for j, name in enumerate(track_names_resolved):
                if sparsity_mode == "zero" and track_indices:
                    idx = track_indices[j]
                else:
                    idx = j
                o_val = orig_pred[0, idx].item()
                t_val = objective_values[0, idx].item()
                d_val = des_pred[0, idx].item()
                imp_val = d_val - o_val
                design_per_track_rows.append([name, f"{o_val:.4f}", f"{t_val:.4f}", f"{d_val:.4f}", f"{imp_val:+.4f}"])

        # Design aggregate summary
        mean_improvement = improvements.mean().item()
        design_summary_rows = [
            ["improvement (mean)", f"{mean_improvement:.4f}"],
            ["original_prediction (mean)", f"{orig_pred.mean().item():.4f}"],
            ["designed_prediction (mean)", f"{des_pred.mean().item():.4f}"],
        ]
        if separate_target_groups:
            design_summary_rows.append([f"{full_objective_label} (mean)", f"{objective_values.mean().item():.4f}"])
            if has_relative_baseline:
                design_summary_rows.append(
                    ["Baseline metadata (relative objective; mean)", f"{target_pred.mean().item():.4f}"]
                )
        else:
            design_summary_rows.append(["target_prediction (mean)", f"{target_pred.mean().item():.4f}"])
        design_summary_rows.append(["design_length", str(results["model_info"]["design_length"])])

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

        # --- Ledidi optimization summary table ---
        ledidi_rows = []
        if history and "input_loss" in history:
            ledidi_rows.extend(
                [
                    ["num_iterations", str(len(history["input_loss"]))],
                    ["initial_input_loss", f"{history['input_loss'][0]:.6f}"],
                    ["initial_output_loss", f"{history['output_loss'][0]:.6f}"],
                    ["initial_total_loss", f"{history['total_loss'][0]:.6f}"],
                    ["final_input_loss", f"{history['input_loss'][-1]:.6f}"],
                    ["final_output_loss", f"{history['output_loss'][-1]:.6f}"],
                    ["final_total_loss", f"{history['total_loss'][-1]:.6f}"],
                ]
            )
        if history and "mean_edits" in history and history["mean_edits"]:
            ledidi_rows.extend(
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
            "ledidi/summary": wandb.Table(columns=["Metric", "Value"], data=ledidi_rows),
        }
        if design_per_track_rows:
            tables_to_log["design/per_track"] = wandb.Table(
                columns=["Track", "Original", on_target_label, "Designed (Best)", "Improvement"],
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
            wandb.run.summary["ledidi/num_iterations"] = len(history["input_loss"])
            wandb.run.summary["ledidi/final_total_loss"] = history["total_loss"][-1]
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

                wandb.log_artifact(artifact)
                logger.info("Uploaded sequence files as W&B artifacts")
            except Exception as e:
                logger.warning(f"Could not upload artifacts to W&B: {e}")

        logger.info("W&B logging complete")
