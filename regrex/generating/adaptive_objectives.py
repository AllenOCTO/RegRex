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
        **kwargs,
    )


class CompositeAdaptiveBoundsObjective(AdaptiveAbsoluteBoundsObjective):
    """Experiment-only adaptive bounds with a bounded selected-strength term.

    The exact acceptance policy remains the inherited absolute-bound feasibility
    check. The differentiable output loss has named all-on, selected-strength,
    and all-off components with fixed normalization scales.
    """

    _STRENGTH_MODES = {"bounded_margin", "saturating_log", "continued_strength_comparator"}

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.0,
        gamma: float = 1.0,
        all_on_scale: float = 1.0,
        on_strength_scale: float = 1.0,
        all_off_scale: float = 1.0,
        selected_strength_mode: str = "bounded_margin",
        selected_margin_cap: float = 1.0,
        selected_strength_saturation: float = 3.0,
        strength_eps: float = 1e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        weights = {"alpha": alpha, "beta": beta, "gamma": gamma}
        if any(not math.isfinite(value) or value < 0 for value in weights.values()):
            TargetObjective._raise_value_error(f"composite weights must be finite and nonnegative: {weights}")
        if not any(value > 0 for value in weights.values()):
            TargetObjective._raise_value_error("at least one composite weight must be positive")
        scales = {
            "all_on_scale": all_on_scale,
            "on_strength_scale": on_strength_scale,
            "all_off_scale": all_off_scale,
        }
        if any(not math.isfinite(value) or value <= 0 for value in scales.values()):
            TargetObjective._raise_value_error(f"composite scales must be positive and finite: {scales}")
        TargetObjective._validate_choice("selected_strength_mode", selected_strength_mode, self._STRENGTH_MODES)
        if not math.isfinite(selected_margin_cap) or selected_margin_cap <= 0:
            TargetObjective._raise_value_error("selected_margin_cap must be positive and finite")
        if not math.isfinite(selected_strength_saturation) or selected_strength_saturation <= 0:
            TargetObjective._raise_value_error("selected_strength_saturation must be positive and finite")
        if not math.isfinite(strength_eps) or strength_eps <= 0:
            TargetObjective._raise_value_error("strength_eps must be positive and finite")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.all_on_scale = float(all_on_scale)
        self.on_strength_scale = float(on_strength_scale)
        self.all_off_scale = float(all_off_scale)
        self.selected_strength_mode = selected_strength_mode
        self.selected_margin_cap = float(selected_margin_cap)
        self.selected_strength_saturation = float(selected_strength_saturation)
        self.strength_eps = float(strength_eps)
        self._optimization_baseline: torch.Tensor
        self.register_buffer("_optimization_baseline", torch.empty(0), persistent=False)

    def prepare_targets(
        self,
        baseline: torch.Tensor,
        configured_targets: torch.Tensor | None = None,
        on_target_indices: Sequence[int] | None = None,
        track_names: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Prepare absolute constraints and retain the optimization baseline."""
        targets = super().prepare_targets(
            baseline,
            configured_targets,
            on_target_indices=on_target_indices,
            track_names=track_names,
        )
        self._optimization_baseline = baseline.detach().clone()
        return targets

    def _raw_components(self, predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        adaptive_terms = self.per_target_adaptive_terms(predictions, targets)
        all_on = adaptive_terms.index_select(1, self.on_target_indices).mean(dim=-1)
        all_off = adaptive_terms.index_select(1, self.off_target_indices).mean(dim=-1)
        selected = predictions.index_select(1, self.on_target_indices)
        selected_bounds = targets.expand(predictions.shape[0], -1).index_select(1, self.on_target_indices)
        selected_scales = self.normalization_scales().index_select(1, self.on_target_indices)
        normalized_excess = torch.relu((selected - selected_bounds) / selected_scales)

        if self.selected_strength_mode == "bounded_margin":
            on_strength = torch.relu(self.selected_margin_cap - normalized_excess).mean(dim=-1)
        elif self.selected_strength_mode == "saturating_log":
            denominator = math.log1p(self.selected_strength_saturation)
            progress = torch.log1p(normalized_excess.clamp_max(self.selected_strength_saturation)) / denominator
            on_strength = (1.0 - progress).mean(dim=-1)
        else:
            baseline = self._optimization_baseline.expand(predictions.shape[0], -1).index_select(
                1, self.on_target_indices
            )
            lower = -1.0 + self.strength_eps
            on_strength = -(torch.log1p(selected.clamp_min(lower)) - torch.log1p(baseline.clamp_min(lower))).mean(
                dim=-1
            )
        return {"all_on": all_on, "on_strength": on_strength, "all_off": all_off}

    def normalized_component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return fixed-scale normalized output components."""
        raw = self._raw_components(predictions, targets)
        return {
            "all_on": raw["all_on"] / self.all_on_scale,
            "on_strength": raw["on_strength"] / self.on_strength_scale,
            "all_off": raw["all_off"] / self.all_off_scale,
        }

    def weighted_component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return weighted normalized output components."""
        normalized = self.normalized_component_per_sequence_losses(predictions, targets)
        return {
            "all_on": self.alpha * normalized["all_on"],
            "on_strength": self.beta * normalized["on_strength"],
            "all_off": self.gamma * normalized["all_off"],
        }

    def component_per_sequence_losses(
        self, predictions: torch.Tensor, targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return raw, normalized, and weighted values for every named component."""
        raw = self._raw_components(predictions, targets)
        normalized = self.normalized_component_per_sequence_losses(predictions, targets)
        weighted = self.weighted_component_per_sequence_losses(predictions, targets)
        diagnostics = super().component_per_sequence_losses(predictions, targets)
        return {
            **diagnostics,
            **{f"raw__{name}": value for name, value in raw.items()},
            **{f"normalized__{name}": value for name, value in normalized.items()},
            **{f"weighted__{name}": value for name, value in weighted.items()},
        }

    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return alpha*all-on + beta*strength + gamma*all-off per sequence."""
        weighted = self.weighted_component_per_sequence_losses(predictions, targets)
        return torch.stack(tuple(weighted.values()), dim=0).sum(dim=0)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the mean composite output loss across the population."""
        return self.per_sequence_loss(predictions, targets).mean()


def load_composite_adaptive_bounds_objective(
    normalization_scales_path: str,
    off_target_bounds_path: str,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 1.0,
    all_on_scale: float = 1.0,
    on_strength_scale: float = 1.0,
    all_off_scale: float = 1.0,
    selected_strength_mode: str = "bounded_margin",
    selected_margin_cap: float = 1.0,
    selected_strength_saturation: float = 3.0,
    strength_eps: float = 1e-6,
    log_input: bool | None = None,
    full: bool | None = None,
    reduction: str | None = None,
    **kwargs: Any,
) -> CompositeAdaptiveBoundsObjective:
    """Instantiate the experiment-only composite adaptive-bounds objective."""
    del log_input, full, reduction
    return CompositeAdaptiveBoundsObjective(
        normalization_scales_path=normalization_scales_path,
        off_target_bounds_path=off_target_bounds_path,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        all_on_scale=all_on_scale,
        on_strength_scale=on_strength_scale,
        all_off_scale=all_off_scale,
        selected_strength_mode=selected_strength_mode,
        selected_margin_cap=selected_margin_cap,
        selected_strength_saturation=selected_strength_saturation,
        strength_eps=strength_eps,
        on_target_bounds_weight=1.0,
        off_target_bounds_weight=1.0,
        **kwargs,
    )


class PartialSelectedAdaptiveBoundsObjective(AdaptiveAbsoluteBoundsObjective):
    """Enforce all off-targets and a dynamic subset of selected constraints.

    Mandatory selected tracks are always constrained. Optional selected tracks are
    never constrained. For every sequence, the remaining required constraints are
    the selected tracks with the smallest normalized hinge violations. Raw per-track
    bound diagnostics retain :class:`AbsoluteBoundsObjective` semantics.
    """

    def __init__(
        self,
        mandatory_selected_tracks: Sequence[str],
        optional_selected_tracks: Sequence[str],
        minimum_selected_passes: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        mandatory = [str(name) for name in mandatory_selected_tracks]
        optional = [str(name) for name in optional_selected_tracks]
        if not mandatory or len(mandatory) != len(set(mandatory)):
            TargetObjective._raise_value_error("mandatory_selected_tracks must contain unique track names")
        if len(optional) != len(set(optional)):
            TargetObjective._raise_value_error("optional_selected_tracks must contain unique track names")
        overlap = sorted(set(mandatory) & set(optional))
        if overlap:
            TargetObjective._raise_value_error(f"mandatory and optional selected tracks overlap: {overlap}")
        if not isinstance(minimum_selected_passes, int) or minimum_selected_passes <= 0:
            TargetObjective._raise_value_error("minimum_selected_passes must be a positive integer")
        self.mandatory_selected_tracks = mandatory
        self.optional_selected_tracks = optional
        self.minimum_selected_passes = minimum_selected_passes
        self.required_flexible_selected = 0
        self.register_buffer("_mandatory_selected_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_optional_selected_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_flexible_selected_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_last_active_constraint_mask", torch.empty(0, dtype=torch.bool), persistent=False)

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
        on_indices = self.on_target_indices.detach().cpu().tolist()
        selected = {self.track_names[index] for index in on_indices}
        unknown_mandatory = sorted(set(self.mandatory_selected_tracks) - selected)
        unknown_optional = sorted(set(self.optional_selected_tracks) - selected)
        if unknown_mandatory or unknown_optional:
            TargetObjective._raise_value_error(
                "partial selected track names must be configured on-targets; "
                f"unknown mandatory={unknown_mandatory}, unknown optional={unknown_optional}"
            )
        mandatory = [self.track_names.index(name) for name in self.mandatory_selected_tracks]
        optional = [self.track_names.index(name) for name in self.optional_selected_tracks]
        excluded = set(mandatory) | set(optional)
        flexible = [index for index in on_indices if index not in excluded]
        required_flexible = self.minimum_selected_passes - len(mandatory)
        maximum_passes = len(mandatory) + len(flexible)
        if required_flexible < 0 or required_flexible > len(flexible):
            TargetObjective._raise_value_error(
                "minimum_selected_passes must be between the mandatory count and the number of "
                f"non-optional selected tracks, got {self.minimum_selected_passes} outside "
                f"[{len(mandatory)}, {maximum_passes}]"
            )
        device = baseline.device
        self._mandatory_selected_indices = torch.tensor(mandatory, dtype=torch.long, device=device)
        self._optional_selected_indices = torch.tensor(optional, dtype=torch.long, device=device)
        self._flexible_selected_indices = torch.tensor(flexible, dtype=torch.long, device=device)
        self.required_flexible_selected = required_flexible
        initial_mask = torch.zeros(baseline.shape[1], dtype=torch.bool, device=device)
        initial_mask[self.off_target_indices] = True
        initial_mask[self._mandatory_selected_indices] = True
        self._last_active_constraint_mask = initial_mask
        self._adaptive_multipliers[:, ~initial_mask] = 0
        return targets

    def _active_constraint_mask(self, residuals: torch.Tensor) -> torch.Tensor:
        """Return the active inequality mask for each sequence, shaped ``(B, C)``."""
        mask = torch.zeros_like(residuals, dtype=torch.bool)
        mask[:, self.off_target_indices] = True
        mask[:, self._mandatory_selected_indices] = True
        if self.required_flexible_selected:
            flexible_residuals = residuals.index_select(1, self._flexible_selected_indices)
            easiest = torch.topk(
                torch.relu(flexible_residuals),
                self.required_flexible_selected,
                dim=-1,
                largest=False,
            ).indices
            flexible_mask = torch.zeros_like(flexible_residuals, dtype=torch.bool)
            flexible_mask.scatter_(1, easiest, True)
            mask[:, self._flexible_selected_indices] = flexible_mask
        return mask

    def reset_optimization_state(self) -> None:
        super().reset_optimization_state()
        self._adaptive_multipliers[:, self._optional_selected_indices] = 0
        self._adaptive_multipliers[:, self._flexible_selected_indices] = 0
        active = torch.zeros_like(self._last_active_constraint_mask)
        active[self.off_target_indices] = True
        active[self._mandatory_selected_indices] = True
        self._last_active_constraint_mask = active

    @torch.no_grad()
    def after_optimizer_step(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        iteration: int,
    ) -> None:
        expected = int(self._optimizer_step_count.item()) + 1
        if iteration != expected:
            TargetObjective._raise_value_error(f"adaptive update expected iteration {expected}, got {iteration}")
        self._optimizer_step_count.add_(1)
        if iteration % self.dual_update_interval:
            return
        residual = self.normalized_constraint_residuals(predictions.detach(), targets.detach()).mean(
            dim=0,
            keepdim=True,
        )
        active = self._active_constraint_mask(residual)
        updated = torch.relu(self.adaptive_multipliers() + self.dual_learning_rate * residual).clamp_max(
            self.multiplier_max
        )
        self._adaptive_multipliers.copy_(torch.where(active, updated, torch.zeros_like(updated)))
        self._last_active_constraint_mask = active.squeeze(0)
        self._dual_update_count.add_(1)

    def per_target_adaptive_terms(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.normalized_constraint_residuals(predictions, targets)
        active = self._active_constraint_mask(residual)
        multipliers = self.adaptive_multipliers()
        rho = self.penalty_coefficient
        shifted = torch.relu(multipliers + rho * residual)
        terms = (shifted.square() - multipliers.square()) / (2 * rho)
        return torch.where(active, terms, torch.zeros_like(terms))

    def _effective_residuals(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        residuals = self.normalized_constraint_residuals(predictions, targets)
        active = self._active_constraint_mask(residuals)
        count = self.off_target_indices.numel() + len(self.mandatory_selected_tracks) + self.required_flexible_selected
        return residuals.masked_select(active).reshape(predictions.shape[0], count)

    def per_sequence_selection_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        violations = torch.relu(self._effective_residuals(predictions, targets))
        count = violations.shape[-1]
        return self.selection_temperature * (
            torch.logsumexp(violations / self.selection_temperature, dim=-1) - math.log(count)
        )

    def component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        components = super().component_per_sequence_losses(predictions, targets)
        residuals = self.normalized_constraint_residuals(predictions, targets)
        effective = self._effective_residuals(predictions, targets)
        selected_residuals = residuals.index_select(1, self.on_target_indices)
        mandatory_residuals = residuals.index_select(1, self._mandatory_selected_indices)
        flexible_residuals = residuals.index_select(1, self._flexible_selected_indices)
        selected_passes = (selected_residuals <= 0).sum(dim=-1)
        flexible_passes = (flexible_residuals <= 0).sum(dim=-1)
        mandatory_pass = (mandatory_residuals <= 0).all(dim=-1)
        partial_feasible = mandatory_pass & (flexible_passes >= self.required_flexible_selected)
        off_target_pass = (residuals.index_select(1, self.off_target_indices) <= 0).all(dim=-1)
        components.update(
            {
                "worst_normalized_violation": torch.relu(effective).max(dim=-1).values,
                "minimum_normalized_bound_margin": (-effective).min(dim=-1).values,
                "selected_pass_count": selected_passes.to(predictions.dtype),
                "partial_selected_feasible": partial_feasible.to(predictions.dtype),
                "partial_bounds_feasible": (partial_feasible & off_target_pass).to(predictions.dtype),
                "required_selected_pass_count": predictions.new_full(
                    (predictions.shape[0],),
                    float(self.minimum_selected_passes),
                ),
            }
        )
        return components

    def optimization_state_snapshot(self) -> dict[str, torch.Tensor]:
        snapshot = super().optimization_state_snapshot()
        snapshot["active_constraint_mask"] = self._last_active_constraint_mask.detach().cpu().clone()
        return snapshot


def load_partial_selected_adaptive_bounds_objective(
    normalization_scales_path: str,
    off_target_bounds_path: str,
    mandatory_selected_tracks: Sequence[str],
    optional_selected_tracks: Sequence[str],
    minimum_selected_passes: int,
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
) -> PartialSelectedAdaptiveBoundsObjective:
    """Instantiate the opt-in partial-selected adaptive bounds objective."""
    del log_input, full, reduction
    return PartialSelectedAdaptiveBoundsObjective(
        normalization_scales_path=normalization_scales_path,
        off_target_bounds_path=off_target_bounds_path,
        mandatory_selected_tracks=mandatory_selected_tracks,
        optional_selected_tracks=optional_selected_tracks,
        minimum_selected_passes=minimum_selected_passes,
        penalty_coefficient=penalty_coefficient,
        dual_learning_rate=dual_learning_rate,
        initial_multiplier=initial_multiplier,
        multiplier_max=multiplier_max,
        dual_update_interval=dual_update_interval,
        selection_temperature=selection_temperature,
        on_target_bounds_weight=1.0,
        off_target_bounds_weight=1.0,
        **kwargs,
    )
