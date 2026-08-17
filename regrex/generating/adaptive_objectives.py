"""Adaptive per-constraint objectives for sequence generation."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from regrex.generating.objectives import AbsoluteBoundsObjective, TargetObjective


def load_normalization_scales(path: str | Path) -> dict[str, float]:
    """Load positive exact-name normalization scales from a TSV artifact."""
    source = Path(path)
    if not source.is_file():
        TargetObjective._raise_value_error(f"normalization scale artifact does not exist: {source}")
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"track_name", "normalization_scale"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            TargetObjective._raise_value_error(
                "normalization scale TSV requires track_name and normalization_scale columns"
            )
        values: dict[str, float] = {}
        for row_number, row in enumerate(reader, start=2):
            name = row["track_name"].strip()
            if not name or name in values:
                TargetObjective._raise_value_error(f"blank or duplicate track_name at {source}:{row_number}: {name!r}")
            try:
                value = float(row["normalization_scale"])
            except (TypeError, ValueError):
                TargetObjective._raise_value_error(f"nonnumeric normalization_scale at {source}:{row_number}")
            if not math.isfinite(value) or value <= 0:
                TargetObjective._raise_value_error(
                    f"normalization_scale must be positive and finite at {source}:{row_number}, got {value}"
                )
            values[name] = value
    if not values:
        TargetObjective._raise_value_error(f"normalization scale artifact is empty: {source}")
    return values


class AdaptiveAbsoluteBoundsObjective(AbsoluteBoundsObjective):
    """Optimize normalized inequalities with per-track adaptive multipliers.

    Constraint residuals are nonpositive when satisfied. The differentiable
    objective uses the Powell-Hestenes-Rockafellar inequality term while the
    fixed selection loss remains independent of the current multipliers.
    """

    def __init__(
        self,
        normalization_scales_path: str,
        penalty_coefficient: float = 1.0,
        dual_learning_rate: float = 0.01,
        initial_multiplier: float = 0.0,
        multiplier_max: float = 100.0,
        dual_update_interval: int = 1,
        selection_temperature: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        numeric = {
            "penalty_coefficient": penalty_coefficient,
            "dual_learning_rate": dual_learning_rate,
            "multiplier_max": multiplier_max,
            "selection_temperature": selection_temperature,
        }
        if any(not math.isfinite(value) or value <= 0 for value in numeric.values()):
            TargetObjective._raise_value_error(f"adaptive objective positive parameters must be finite: {numeric}")
        if not math.isfinite(initial_multiplier) or initial_multiplier < 0:
            TargetObjective._raise_value_error("initial_multiplier must be nonnegative and finite")
        if not isinstance(dual_update_interval, int) or dual_update_interval <= 0:
            TargetObjective._raise_value_error("dual_update_interval must be a positive integer")

        self.normalization_scales_path = str(normalization_scales_path)
        self.normalization_scales_by_name = load_normalization_scales(normalization_scales_path)
        self.penalty_coefficient = float(penalty_coefficient)
        self.dual_learning_rate = float(dual_learning_rate)
        self.initial_multiplier = float(initial_multiplier)
        self.multiplier_max = float(multiplier_max)
        self.dual_update_interval = dual_update_interval
        self.selection_temperature = float(selection_temperature)
        self.track_names: list[str] = []
        self._normalization_scales: torch.Tensor
        self._adaptive_multipliers: torch.Tensor
        self._optimizer_step_count: torch.Tensor
        self._dual_update_count: torch.Tensor
        self.register_buffer("_normalization_scales", torch.empty(0), persistent=False)
        self.register_buffer("_adaptive_multipliers", torch.empty(0), persistent=False)
        self.register_buffer("_optimizer_step_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dual_update_count", torch.zeros((), dtype=torch.long), persistent=False)

    def prepare_targets(
        self,
        baseline: torch.Tensor,
        configured_targets: torch.Tensor | None = None,
        on_target_indices: Sequence[int] | None = None,
        track_names: Sequence[str] | None = None,
    ) -> torch.Tensor:
        targets = super().prepare_targets(
            baseline,
            configured_targets,
            on_target_indices=on_target_indices,
            track_names=track_names,
        )
        if track_names is None:
            TargetObjective._raise_value_error("adaptive objective requires exact oracle track names")
        names = [str(name) for name in track_names]
        unknown = sorted(set(self.normalization_scales_by_name) - set(names))
        missing = [name for name in names if name not in self.normalization_scales_by_name]
        if unknown or missing:
            TargetObjective._raise_value_error(
                f"normalization scale names must match all oracle tracks; unknown={unknown}, missing={missing}"
            )
        self.track_names = names
        self._normalization_scales = torch.tensor(
            [self.normalization_scales_by_name[name] for name in names],
            dtype=baseline.dtype,
            device=baseline.device,
        ).unsqueeze(0)
        self._adaptive_multipliers = torch.full_like(
            self._normalization_scales,
            self.initial_multiplier,
        )
        self._optimizer_step_count.zero_()
        self._dual_update_count.zero_()
        return targets

    def normalization_scales(self) -> torch.Tensor:
        """Return scales in oracle-output order, shaped ``(1, C)``."""
        if self._normalization_scales.numel() == 0:
            TargetObjective._raise_value_error("prepare_targets() must be called before reading normalization scales")
        return self._normalization_scales

    def adaptive_multipliers(self) -> torch.Tensor:
        """Return current nonnegative multipliers in oracle-output order."""
        if self._adaptive_multipliers.numel() == 0:
            TargetObjective._raise_value_error("prepare_targets() must be called before reading adaptive multipliers")
        return self._adaptive_multipliers

    def normalized_constraint_residuals(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized inequalities, with ``g <= 0`` indicating pass."""
        margins = super().per_target_attainment(predictions, targets)
        return -margins / self.normalization_scales()

    def normalized_per_target_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized one-sided hinge violations without changing raw reporting."""
        return torch.relu(self.normalized_constraint_residuals(predictions, targets))

    def normalized_per_target_margin(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return normalized signed margins, with positive values indicating pass."""
        return -self.normalized_constraint_residuals(predictions, targets)

    def reset_optimization_state(self) -> None:
        """Reset adaptive state once at the start of an independent optimization."""
        multipliers = self.adaptive_multipliers()
        multipliers.fill_(self.initial_multiplier)
        self._optimizer_step_count.zero_()
        self._dual_update_count.zero_()

    @torch.no_grad()
    def after_optimizer_step(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        iteration: int,
    ) -> None:
        """Update multipliers exactly once from detached population residuals."""
        expected = int(self._optimizer_step_count.item()) + 1
        if iteration != expected:
            TargetObjective._raise_value_error(f"adaptive update expected iteration {expected}, got {iteration}")
        self._optimizer_step_count.add_(1)
        if iteration % self.dual_update_interval:
            return
        residual = self.normalized_constraint_residuals(
            predictions.detach(),
            targets.detach(),
        ).mean(dim=0, keepdim=True)
        updated = torch.relu(self.adaptive_multipliers() + self.dual_learning_rate * residual).clamp_max(
            self.multiplier_max
        )
        self._adaptive_multipliers.copy_(updated)
        self._dual_update_count.add_(1)

    def per_target_adaptive_terms(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return PHR inequality terms in oracle-output order."""
        residual = self.normalized_constraint_residuals(predictions, targets)
        multipliers = self.adaptive_multipliers()
        rho = self.penalty_coefficient
        shifted = torch.relu(multipliers + rho * residual)
        return (shifted.square() - multipliers.square()) / (2 * rho)

    def per_sequence_selection_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return a fixed multiplier-independent normalized feasibility loss."""
        violations = self.normalized_per_target_loss(predictions, targets)
        n_constraints = violations.shape[-1]
        return self.selection_temperature * (
            torch.logsumexp(violations / self.selection_temperature, dim=-1) - math.log(n_constraints)
        )

    def component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return pure per-sequence diagnostics without updating adaptive state."""
        residuals = self.normalized_constraint_residuals(predictions, targets)
        violations = torch.relu(residuals)
        batch = predictions.shape[0]
        multipliers = self.adaptive_multipliers()
        return {
            "adaptive_bounds": self.per_target_adaptive_terms(predictions, targets).mean(dim=-1),
            "fixed_feasibility": self.per_sequence_selection_loss(predictions, targets),
            "worst_normalized_violation": violations.max(dim=-1).values,
            "minimum_normalized_bound_margin": (-residuals).min(dim=-1).values,
            "mean_multiplier": multipliers.mean().expand(batch),
            "max_multiplier": multipliers.max().expand(batch),
            "mean_on_multiplier": multipliers.index_select(1, self.on_target_indices).mean().expand(batch),
            "max_on_multiplier": multipliers.index_select(1, self.on_target_indices).max().expand(batch),
            "mean_off_multiplier": multipliers.index_select(1, self.off_target_indices).mean().expand(batch),
            "max_off_multiplier": multipliers.index_select(1, self.off_target_indices).max().expand(batch),
            "optimizer_step_count": self._optimizer_step_count.to(predictions.dtype).expand(batch),
            "dual_update_count": self._dual_update_count.to(predictions.dtype).expand(batch),
        }

    def optimization_state_diagnostics(self, top_k: int = 10) -> dict[str, Any]:
        """Return readable, side-effect-free multiplier diagnostics."""
        if not isinstance(top_k, int) or top_k <= 0:
            TargetObjective._raise_value_error("top_k must be a positive integer")
        multipliers = self.adaptive_multipliers().detach().squeeze(0)
        count = min(top_k, multipliers.numel())
        values, indices = torch.topk(multipliers, count)
        names = self.track_names or [f"track_{index}" for index in range(multipliers.numel())]
        on = multipliers.index_select(0, self.on_target_indices)
        off = multipliers.index_select(0, self.off_target_indices)
        return {
            "optimizer_step_count": int(self._optimizer_step_count.item()),
            "dual_update_count": int(self._dual_update_count.item()),
            "mean_multiplier": float(multipliers.mean().item()),
            "max_multiplier": float(multipliers.max().item()),
            "mean_on_multiplier": float(on.mean().item()),
            "max_on_multiplier": float(on.max().item()),
            "mean_off_multiplier": float(off.mean().item()),
            "max_off_multiplier": float(off.max().item()),
            "top_multipliers": [
                {"track_name": names[int(index)], "value": float(value)}
                for value, index in zip(values.cpu(), indices.cpu(), strict=True)
            ],
        }

    def per_sequence_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Return the adaptive PHR training loss for each sequence."""
        return self.per_target_adaptive_terms(predictions, targets).mean(dim=-1)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return mean adaptive training loss across the sampled population."""
        return self.per_sequence_loss(predictions, targets).mean()

    def optimization_state_snapshot(self) -> dict[str, torch.Tensor]:
        """Return a detached post-update state snapshot for trajectory capture."""
        return {
            "adaptive_multipliers": self.adaptive_multipliers().detach().cpu().clone().squeeze(0),
            "optimizer_step_count": self._optimizer_step_count.detach().cpu().clone(),
            "dual_update_count": self._dual_update_count.detach().cpu().clone(),
        }


def load_adaptive_absolute_bounds_objective(
    normalization_scales_path: str,
    off_target_bounds_path: str,
    penalty_coefficient: float = 1.0,
    dual_learning_rate: float = 0.01,
    initial_multiplier: float = 0.0,
    multiplier_max: float = 100.0,
    dual_update_interval: int = 1,
    selection_temperature: float = 0.1,
    log_input: bool | None = None,
    full: bool | None = None,
    reduction: str | None = None,
    **kwargs: Any,
) -> AdaptiveAbsoluteBoundsObjective:
    """Instantiate adaptive bounds while discarding overlaid Poisson keys."""
    del log_input, full, reduction
    return AdaptiveAbsoluteBoundsObjective(
        normalization_scales_path=normalization_scales_path,
        off_target_bounds_path=off_target_bounds_path,
        penalty_coefficient=penalty_coefficient,
        dual_learning_rate=dual_learning_rate,
        initial_multiplier=initial_multiplier,
        multiplier_max=multiplier_max,
        dual_update_interval=dual_update_interval,
        selection_temperature=selection_temperature,
        on_target_bounds_weight=1.0,
        off_target_bounds_weight=1.0,
        min_gap_weight=0.0,
        required_gap=None,
        **kwargs,
    )
