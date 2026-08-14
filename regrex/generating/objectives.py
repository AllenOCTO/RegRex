"""Scale-aware prediction objectives for sequence generation."""

import math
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
        return torch.sign(goal_delta) * (predictions - baseline) / goal_delta.abs().clamp_min(self.baseline_floor)

    def per_target_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return losses shaped (B, C) without reducing targets."""
        if self.goal_mode == "maximize":
            return -self.per_target_attainment(predictions, targets)

        targets = self._expand_reference(targets, predictions, "targets")
        baseline = self._expand_reference(self.baseline, predictions, "baseline")
        predictions, targets, baseline, normalization = self._transform(predictions, targets, baseline)

        if normalization in {"auto", "target_gap", "log1p"}:
            scale = (targets - baseline).abs().clamp_min(self.baseline_floor)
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
