"""Scale-aware prediction objectives for sequence generation."""

import math
from collections.abc import Sequence
from typing import NoReturn

import torch

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class TargetObjective(torch.nn.Module):
    """Compute a configurable, scale-aware objective across selected tracks.

    Args:
        goal_mode: How goals are obtained: ``"fixed"``, ``"relative"``,
            or target-free ``"maximize"``.
        loss: Per-target loss for goal-based modes: ``"threshold"``,
            ``"mse"``, or ``"mae"``.
        aggregation: Target reduction: ``"mean"``, ``"max"``,
            ``"smoothmax"``, or ``"cvar"``.
        normalization: Prediction normalization: ``"auto"``, ``"none"``,
            ``"target_gap"``, ``"baseline"``, or ``"log1p"``.
        relative_change: Baseline-relative goal size. A value of ``1.0``
            requests a change equal to the baseline scale.
        direction: Direction used by relative goals: ``"increase"`` or
            ``"decrease"``.
        baseline_floor: Minimum scale for baseline-relative normalization.
        temperature: Temperature for smooth-max aggregation.
        tail_fraction: Fraction of worst targets included by CVaR.
        eps: Numerical stability constant.
    """

    _GOAL_MODES = {"fixed", "relative", "maximize"}
    _LOSSES = {"threshold", "mse", "mae"}
    _AGGREGATIONS = {"mean", "max", "smoothmax", "cvar"}
    _NORMALIZATIONS = {"auto", "none", "target_gap", "baseline", "log1p"}
    _DIRECTIONS = {"increase", "decrease"}

    def __init__(
        self,
        goal_mode: str = "fixed",
        loss: str = "threshold",
        aggregation: str = "mean",
        normalization: str = "auto",
        relative_change: float = 1.0,
        direction: str = "increase",
        baseline_floor: float = 1e-4,
        temperature: float = 0.1,
        tail_fraction: float = 0.25,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self._validate_choice("goal_mode", goal_mode, self._GOAL_MODES)
        self._validate_choice("loss", loss, self._LOSSES)
        self._validate_choice("aggregation", aggregation, self._AGGREGATIONS)
        self._validate_choice("normalization", normalization, self._NORMALIZATIONS)
        self._validate_choice("direction", direction, self._DIRECTIONS)
        if relative_change <= 0:
            self._raise_value_error("relative_change must be positive")
        if baseline_floor <= 0:
            self._raise_value_error("baseline_floor must be positive")
        if temperature <= 0:
            self._raise_value_error("temperature must be positive")
        if not 0 < tail_fraction <= 1:
            self._raise_value_error("tail_fraction must be in (0, 1]")
        if eps <= 0:
            self._raise_value_error("eps must be positive")

        self.goal_mode = goal_mode
        self.loss = loss
        self.aggregation = aggregation
        self.normalization = normalization
        self.relative_change = relative_change
        self.direction = direction
        self.baseline_floor = baseline_floor
        self.temperature = temperature
        self.tail_fraction = tail_fraction
        self.eps = eps
        self.register_buffer("_baseline", torch.empty(0), persistent=False)

    @staticmethod
    def _raise_value_error(message: str) -> NoReturn:
        logger.error(message)
        raise ValueError(message)

    @classmethod
    def _validate_choice(cls, name: str, value: str, choices: set[str]) -> None:
        if value not in choices:
            cls._raise_value_error(f"{name} must be one of {sorted(choices)}, got {value!r}")

    @property
    def baseline(self) -> torch.Tensor:
        """Return the detached baseline predictions shaped ``(1, C)``."""
        if self._baseline.numel() == 0:
            self._raise_value_error("prepare_targets() must be called before evaluating TargetObjective")
        return self._baseline

    def prepare_targets(
        self,
        baseline: torch.Tensor,
        configured_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Store model baselines and construct optimization goals.

        Args:
            baseline: Original-sequence predictions shaped ``(1, C)``.
            configured_targets: Fixed goals shaped ``(1, C)``.

        Returns:
            Goal tensor shaped ``(1, C)``. In maximize mode this equals the
            baseline and is used only for result metadata.

        Raises:
            ValueError: If tensors have invalid shapes or fixed goals are absent.
        """
        if baseline.ndim != 2 or baseline.shape[0] != 1:
            self._raise_value_error(f"baseline must have shape (1, C), got {tuple(baseline.shape)}")
        self._baseline = baseline.detach().clone()

        if self.goal_mode == "fixed":
            if configured_targets is None:
                self._raise_value_error("configured_targets are required when goal_mode='fixed'")
            if configured_targets.shape != baseline.shape:
                self._raise_value_error(
                    "configured_targets must match baseline shape "
                    f"{tuple(baseline.shape)}, got {tuple(configured_targets.shape)}"
                )
            return configured_targets.detach().clone()

        if self.goal_mode == "maximize":
            return self._baseline.clone()

        scale = self._baseline.abs().clamp_min(self.baseline_floor)
        sign = 1.0 if self.direction == "increase" else -1.0
        return self._baseline + sign * self.relative_change * scale

    def _expand_reference(self, reference: torch.Tensor, predictions: torch.Tensor, name: str) -> torch.Tensor:
        if predictions.ndim != 2:
            self._raise_value_error(f"predictions must have shape (B, C), got {tuple(predictions.shape)}")
        if reference.ndim != 2 or reference.shape[-1] != predictions.shape[-1]:
            self._raise_value_error(
                f"{name} must have shape (1|B, C) matching predictions, got {tuple(reference.shape)}"
            )
        if reference.shape[0] == 1:
            return reference.expand(predictions.shape[0], -1)
        if reference.shape[0] != predictions.shape[0]:
            self._raise_value_error(
                f"{name} batch dimension must be 1 or {predictions.shape[0]}, got {reference.shape[0]}"
            )
        return reference

    def _transform(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        baseline: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        normalization = self.normalization
        if normalization == "auto":
            normalization = "log1p" if self.goal_mode == "maximize" else "target_gap"
        if normalization == "log1p":
            lower = -1.0 + self.eps
            return (
                torch.log1p(predictions.clamp_min(lower)),
                torch.log1p(targets.clamp_min(lower)),
                torch.log1p(baseline.clamp_min(lower)),
                normalization,
            )
        return predictions, targets, baseline, normalization

    def per_target_attainment(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return dimensionless progress for each sequence and selected target.

        For goal-based modes, zero is the baseline and one reaches the goal.
        In maximize mode, values are normalized gains from baseline.

        Args:
            predictions: Oracle predictions shaped (B, C).
            targets: Prepared goals shaped (1|B, C).

        Returns:
            Attainment tensor shaped (B, C).
        """
        targets = self._expand_reference(targets, predictions, "targets")
        baseline = self._expand_reference(self.baseline, predictions, "baseline")
        predictions, targets, baseline, normalization = self._transform(predictions, targets, baseline)

        if self.goal_mode == "maximize":
            gain = predictions - baseline
            if normalization == "baseline":
                gain = gain / baseline.abs().clamp_min(self.baseline_floor)
            return gain

        goal_delta = targets - baseline
        scale = torch.where(
            goal_delta == 0,
            torch.full_like(goal_delta, self.baseline_floor),
            goal_delta.abs(),
        )
        return torch.sign(goal_delta) * (predictions - baseline) / scale

    def per_target_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return losses shaped (B, C) without reducing targets."""
        if self.goal_mode == "maximize":
            return -self.per_target_attainment(predictions, targets)

        targets = self._expand_reference(targets, predictions, "targets")
        baseline = self._expand_reference(self.baseline, predictions, "baseline")
        predictions, targets, baseline, normalization = self._transform(predictions, targets, baseline)

        if normalization in {"auto", "target_gap", "log1p"}:
            target_gap = (targets - baseline).abs()
            scale = torch.where(
                target_gap == 0,
                torch.full_like(target_gap, self.baseline_floor),
                target_gap,
            )
        elif normalization == "baseline":
            scale = baseline.abs().clamp_min(self.baseline_floor)
        else:
            scale = torch.ones_like(targets)

        normalized_error = (predictions - targets) / scale
        if self.loss == "threshold":
            direction = torch.sign(targets - baseline)
            return torch.where(
                direction == 0,
                normalized_error.abs(),
                torch.relu(-direction * normalized_error),
            )
        if self.loss == "mae":
            return normalized_error.abs()
        return torch.square(normalized_error)

    def _aggregate(self, losses: torch.Tensor) -> torch.Tensor:
        if losses.shape[-1] == 0:
            self._raise_value_error("at least one target is required")
        if self.aggregation == "mean":
            return losses.mean(dim=-1)
        if self.aggregation == "max":
            return losses.max(dim=-1).values
        if self.aggregation == "smoothmax":
            n_targets = losses.shape[-1]
            return self.temperature * (torch.logsumexp(losses / self.temperature, dim=-1) - math.log(n_targets))

        n_targets = losses.shape[-1]
        n_worst = max(1, math.ceil(self.tail_fraction * n_targets))
        return losses.topk(n_worst, dim=-1).values.mean(dim=-1)

    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the target-aggregated loss for each sequence, shaped ``(B,)``."""
        return self._aggregate(self.per_target_loss(predictions, targets))

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return mean loss across sequences as a differentiable scalar."""
        return self.per_sequence_loss(predictions, targets).mean()


class CompositeTargetObjective(torch.nn.Module):
    """Combine scale-aware target activation, strength, and specificity losses.

    The three components are normalized so their weights describe their desired
    trade-off rather than the raw scale of model predictions. On-target indices
    are supplied by :meth:`prepare_targets`; all remaining oracle outputs are
    treated as off-targets.

    Args:
        all_targets_on_weight: Weight for the worst on-target goal shortfall.
        target_strength_weight: Weight for mean on-target log-signal gain.
        off_targets_off_weight: Weight for off-target signal above the allowed
            fraction of its original-sequence prediction.
        on_relative_change: Required on-target increase relative to baseline.
        off_target_max_fraction: Allowed off-target log-signal fraction relative
            to baseline, in the interval ``[0, 1)``.
        all_targets_on_aggregation: Reduction for on-target shortfalls.
        off_targets_off_aggregation: Reduction for off-target excesses.
        temperature: Temperature used by smooth-max aggregation.
        tail_fraction: Fraction of worst tracks included by CVaR aggregation.
        baseline_floor: Minimum normalization scale.
        eps: Numerical stability constant.
    """

    _AGGREGATIONS = TargetObjective._AGGREGATIONS

    def __init__(
        self,
        all_targets_on_weight: float = 1.0,
        target_strength_weight: float = 1.0,
        off_targets_off_weight: float = 1.0,
        on_relative_change: float = 1.0,
        off_target_max_fraction: float = 0.1,
        all_targets_on_aggregation: str = "smoothmax",
        off_targets_off_aggregation: str = "mean",
        temperature: float = 0.1,
        tail_fraction: float = 0.25,
        baseline_floor: float = 1e-4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        weights = {
            "all_targets_on_weight": all_targets_on_weight,
            "target_strength_weight": target_strength_weight,
            "off_targets_off_weight": off_targets_off_weight,
        }
        if any(value < 0 for value in weights.values()):
            TargetObjective._raise_value_error("composite objective weights must be non-negative")
        if not any(value > 0 for value in weights.values()):
            TargetObjective._raise_value_error("at least one composite objective weight must be positive")
        if on_relative_change <= 0:
            TargetObjective._raise_value_error("on_relative_change must be positive")
        if not 0 <= off_target_max_fraction < 1:
            TargetObjective._raise_value_error("off_target_max_fraction must be in [0, 1)")
        TargetObjective._validate_choice(
            "all_targets_on_aggregation",
            all_targets_on_aggregation,
            self._AGGREGATIONS,
        )
        TargetObjective._validate_choice(
            "off_targets_off_aggregation",
            off_targets_off_aggregation,
            self._AGGREGATIONS,
        )
        if temperature <= 0:
            TargetObjective._raise_value_error("temperature must be positive")
        if not 0 < tail_fraction <= 1:
            TargetObjective._raise_value_error("tail_fraction must be in (0, 1]")
        if baseline_floor <= 0:
            TargetObjective._raise_value_error("baseline_floor must be positive")
        if eps <= 0:
            TargetObjective._raise_value_error("eps must be positive")

        self.all_targets_on_weight = all_targets_on_weight
        self.target_strength_weight = target_strength_weight
        self.off_targets_off_weight = off_targets_off_weight
        self.on_relative_change = on_relative_change
        self.off_target_max_fraction = off_target_max_fraction
        self.all_targets_on_aggregation = all_targets_on_aggregation
        self.off_targets_off_aggregation = off_targets_off_aggregation
        self.temperature = temperature
        self.tail_fraction = tail_fraction
        self.baseline_floor = baseline_floor
        self.eps = eps
        self.register_buffer("_baseline", torch.empty(0), persistent=False)
        self.register_buffer("_on_target_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_off_target_indices", torch.empty(0, dtype=torch.long), persistent=False)

    @property
    def baseline(self) -> torch.Tensor:
        """Return detached baseline predictions shaped ``(1, C)``."""
        if self._baseline.numel() == 0:
            TargetObjective._raise_value_error("prepare_targets() must be called before evaluating the objective")
        return self._baseline

    @property
    def on_target_indices(self) -> torch.Tensor:
        """Return selected on-target indices shaped ``(num_on_targets,)``."""
        if self._on_target_indices.numel() == 0:
            TargetObjective._raise_value_error("prepare_targets() must be called before evaluating the objective")
        return self._on_target_indices

    @property
    def off_target_indices(self) -> torch.Tensor:
        """Return off-target indices shaped ``(num_off_targets,)``."""
        return self._off_target_indices

    def prepare_targets(
        self,
        baseline: torch.Tensor,
        configured_targets: torch.Tensor | None = None,
        on_target_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Store baseline predictions and the on/off target partition.

        Args:
            baseline: Original-sequence predictions shaped ``(1, C)``.
            configured_targets: Ignored placeholder for compatibility with the
                generator objective interface.
            on_target_indices: Indices of outputs that should be activated.
                All other outputs are treated as off-targets.

        Returns:
            Baseline tensor shaped ``(1, C)`` used as target metadata.
        """
        del configured_targets
        if baseline.ndim != 2 or baseline.shape[0] != 1:
            TargetObjective._raise_value_error(f"baseline must have shape (1, C), got {tuple(baseline.shape)}")
        if not on_target_indices:
            TargetObjective._raise_value_error("on_target_indices must contain at least one target")

        indices = [int(index) for index in on_target_indices]
        if len(set(indices)) != len(indices):
            TargetObjective._raise_value_error("on_target_indices must be unique")
        if min(indices) < 0 or max(indices) >= baseline.shape[1]:
            TargetObjective._raise_value_error(
                f"on_target_indices must be within [0, {baseline.shape[1] - 1}], got {indices}"
            )

        device = baseline.device
        on_indices = torch.tensor(indices, dtype=torch.long, device=device)
        on_mask = torch.zeros(baseline.shape[1], dtype=torch.bool, device=device)
        on_mask[on_indices] = True
        off_indices = torch.arange(baseline.shape[1], device=device)[~on_mask]
        if self.off_targets_off_weight > 0 and off_indices.numel() == 0:
            TargetObjective._raise_value_error(
                "off_targets_off_weight is positive but the oracle exposes no off-target outputs"
            )

        self._baseline = baseline.detach().clone()
        self._on_target_indices = on_indices
        self._off_target_indices = off_indices
        return self._baseline.clone()

    def objective_thresholds(self) -> torch.Tensor:
        """Return raw signal thresholds for reporting, shaped ``(1, C)``.

        On-target values are lower bounds and off-target values are upper
        bounds. This method is display-only and does not participate in loss or
        attainment calculations.
        """
        thresholds = self.baseline.clone()
        on_baseline = self.baseline.index_select(1, self.on_target_indices)
        thresholds[:, self.on_target_indices] = on_baseline + self.on_relative_change * on_baseline.abs()

        if self.off_target_indices.numel() > 0:
            off_baseline = self.baseline.index_select(1, self.off_target_indices).clamp_min(0)
            thresholds[:, self.off_target_indices] = torch.expm1(
                self.off_target_max_fraction * torch.log1p(off_baseline)
            )
        return thresholds

    def _aggregate(self, losses: torch.Tensor, aggregation: str) -> torch.Tensor:
        if losses.shape[-1] == 0:
            return torch.zeros(losses.shape[0], dtype=losses.dtype, device=losses.device)
        if aggregation == "mean":
            return losses.mean(dim=-1)
        if aggregation == "max":
            return losses.max(dim=-1).values
        if aggregation == "smoothmax":
            num_targets = losses.shape[-1]
            return self.temperature * (torch.logsumexp(losses / self.temperature, dim=-1) - math.log(num_targets))
        num_targets = losses.shape[-1]
        num_worst = max(1, math.ceil(self.tail_fraction * num_targets))
        return losses.topk(num_worst, dim=-1).values.mean(dim=-1)

    def _attainment(self, predictions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if predictions.ndim != 2 or predictions.shape[1] != self.baseline.shape[1]:
            TargetObjective._raise_value_error(
                f"predictions must have shape (B, {self.baseline.shape[1]}), got {tuple(predictions.shape)}"
            )
        baseline = self.baseline.expand(predictions.shape[0], -1)
        on_predictions = predictions.index_select(1, self.on_target_indices)
        on_baseline = baseline.index_select(1, self.on_target_indices)
        on_scale = on_baseline.abs().clamp_min(self.baseline_floor)
        on_attainment = (on_predictions - on_baseline) / (self.on_relative_change * on_scale)

        if self.off_target_indices.numel() == 0:
            return on_attainment, predictions.new_empty((predictions.shape[0], 0))

        off_predictions = predictions.index_select(1, self.off_target_indices).clamp_min(0)
        off_baseline = baseline.index_select(1, self.off_target_indices).clamp_min(0)
        transformed_predictions = torch.log1p(off_predictions)
        transformed_baseline = torch.log1p(off_baseline)
        remaining_fraction = transformed_predictions / transformed_baseline.clamp_min(self.baseline_floor)
        off_attainment = (1 - remaining_fraction) / (1 - self.off_target_max_fraction)
        return on_attainment, off_attainment

    def component_per_sequence_losses(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return unweighted component losses for each sequence.

        Args:
            predictions: Oracle predictions shaped ``(B, C)``.
            targets: Prepared metadata targets shaped ``(1|B, C)``.

        Returns:
            Mapping from component name to losses shaped ``(B,)``.
        """
        del targets
        on_attainment, off_attainment = self._attainment(predictions)
        all_targets_on = self._aggregate(
            torch.relu(1 - on_attainment),
            self.all_targets_on_aggregation,
        )

        baseline = self.baseline.expand(predictions.shape[0], -1)
        on_predictions = predictions.index_select(1, self.on_target_indices)
        on_baseline = baseline.index_select(1, self.on_target_indices)
        lower = -1 + self.eps
        target_strength = -(
            torch.log1p(on_predictions.clamp_min(lower)) - torch.log1p(on_baseline.clamp_min(lower))
        ).mean(dim=-1)
        off_targets_off = self._aggregate(
            torch.relu(1 - off_attainment),
            self.off_targets_off_aggregation,
        )
        return {
            "all_targets_on": all_targets_on,
            "target_strength": target_strength,
            "off_targets_off": off_targets_off,
        }

    def per_target_attainment(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return dimensionless on/off attainment in oracle-output order."""
        del targets
        on_attainment, off_attainment = self._attainment(predictions)
        attainment = torch.empty_like(predictions)
        attainment[:, self.on_target_indices] = on_attainment
        if self.off_target_indices.numel() > 0:
            attainment[:, self.off_target_indices] = off_attainment
        return attainment

    def per_target_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return threshold losses in oracle-output order, shaped ``(B, C)``."""
        return torch.relu(1 - self.per_target_attainment(predictions, targets))

    def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return the weighted composite loss for each sequence, shaped ``(B,)``."""
        components = self.component_per_sequence_losses(predictions, targets)
        return (
            self.all_targets_on_weight * components["all_targets_on"]
            + self.target_strength_weight * components["target_strength"]
            + self.off_targets_off_weight * components["off_targets_off"]
        )

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return mean composite loss across sequences as a differentiable scalar."""
        return self.per_sequence_loss(predictions, targets).mean()
