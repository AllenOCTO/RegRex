"""Composable, scale-aware output objectives for sequence generation."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import NoReturn, cast

import torch

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_AGGREGATIONS = {"mean", "max", "smoothmax", "cvar"}


def _raise_value_error(message: str) -> NoReturn:
    logger.error(message)
    raise ValueError(message)


def _validate_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        _raise_value_error(f"{name} must be finite and positive")


def _aggregate(
    losses: torch.Tensor,
    method: str,
    temperature: float,
    tail_fraction: float,
) -> torch.Tensor:
    if losses.shape[-1] == 0:
        _raise_value_error("cannot aggregate an empty set of targets")
    if method == "mean":
        return losses.mean(dim=-1)
    if method == "max":
        return losses.max(dim=-1).values
    if method == "smoothmax":
        num_targets = losses.shape[-1]
        return temperature * (torch.logsumexp(losses / temperature, dim=-1) - math.log(num_targets))
    num_targets = losses.shape[-1]
    num_worst = max(1, math.ceil(tail_fraction * num_targets))
    return losses.topk(num_worst, dim=-1).values.mean(dim=-1)


class ObjectiveComponent(torch.nn.Module, ABC):
    """Base class for one dimensionless term in an output objective.

    Subclasses implement :meth:`per_sequence_loss`. If a term needs a scale,
    derive and store it in :meth:`prepare`; preparation runs once per design
    stage so the objective does not drift during optimization.
    """

    def __init__(self, name: str, weight: float = 1.0) -> None:
        super().__init__()
        if not name:
            _raise_value_error("component name must not be empty")
        if not math.isfinite(weight) or weight < 0:
            _raise_value_error("component weight must be finite and non-negative")
        self.name = name
        self.weight = weight
        self.register_buffer("_baseline", torch.empty(0), persistent=False)
        self.register_buffer("_on_target_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_off_target_indices", torch.empty(0, dtype=torch.long), persistent=False)

    @property
    def baseline(self) -> torch.Tensor:
        """Return frozen baseline predictions shaped ``(1, C)``."""
        if self._baseline.numel() == 0:
            _raise_value_error("prepare() must be called before evaluating an objective component")
        return self._baseline

    @property
    def on_target_indices(self) -> torch.Tensor:
        """Return on-target output indices."""
        if self._on_target_indices.numel() == 0:
            _raise_value_error("prepare() must be called before evaluating an objective component")
        return self._on_target_indices

    @property
    def off_target_indices(self) -> torch.Tensor:
        """Return off-target output indices, which may be empty."""
        if self._baseline.numel() == 0:
            _raise_value_error("prepare() must be called before evaluating an objective component")
        return self._off_target_indices

    def prepare(
        self,
        baseline: torch.Tensor,
        on_target_indices: torch.Tensor,
        off_target_indices: torch.Tensor,
    ) -> None:
        """Freeze stage-start predictions and the on/off output partition."""
        self._baseline = baseline.detach().clone()
        self._on_target_indices = on_target_indices.detach().clone()
        self._off_target_indices = off_target_indices.detach().clone()

    def _validate_predictions(self, predictions: torch.Tensor) -> None:
        if predictions.ndim != 2 or predictions.shape[1] != self.baseline.shape[1]:
            _raise_value_error(
                f"predictions must have shape (B, {self.baseline.shape[1]}), got {tuple(predictions.shape)}"
            )

    @abstractmethod
    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return a dimensionless loss for each sequence.

        Args:
            predictions: Oracle outputs shaped ``(B, C)``, where ``C`` is the
                number of oracle output tracks exposed to the objective.

        Returns:
            Losses shaped ``(B,)``.
        """

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return mean loss across sequences as a differentiable scalar."""
        return self.per_sequence_loss(predictions).mean()


class _AggregatedComponent(ObjectiveComponent):
    def __init__(
        self,
        name: str,
        weight: float,
        aggregation: str,
        temperature: float,
        tail_fraction: float,
    ) -> None:
        super().__init__(name=name, weight=weight)
        if aggregation not in _AGGREGATIONS:
            _raise_value_error(f"aggregation must be one of {sorted(_AGGREGATIONS)}, got {aggregation!r}")
        _validate_positive("temperature", temperature)
        if not math.isfinite(tail_fraction) or not 0 < tail_fraction <= 1:
            _raise_value_error("tail_fraction must be in (0, 1]")
        self.aggregation = aggregation
        self.temperature = temperature
        self.tail_fraction = tail_fraction

    def _aggregate(self, losses: torch.Tensor) -> torch.Tensor:
        return _aggregate(losses, self.aggregation, self.temperature, self.tail_fraction)


class MeanOnStrength(ObjectiveComponent):
    """Reward mean log-signal gain across on-target outputs."""

    def __init__(self, weight: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__(name="mean_on_strength", weight=weight)
        _validate_positive("eps", eps)
        self.eps = eps

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return negative mean on-target log-signal gain."""
        self._validate_predictions(predictions)
        baseline = self.baseline.index_select(1, self.on_target_indices)
        on_predictions = predictions.index_select(1, self.on_target_indices)
        lower = -1 + self.eps
        return -(torch.log1p(on_predictions.clamp_min(lower)) - torch.log1p(baseline.clamp_min(lower))).mean(dim=-1)


class AllOn(_AggregatedComponent):
    """Penalize on-target outputs that miss a baseline-relative increase."""

    def __init__(
        self,
        weight: float = 1.0,
        relative_change: float = 1.0,
        aggregation: str = "max",
        baseline_floor: float = 1e-4,
        temperature: float = 0.1,
        tail_fraction: float = 0.25,
    ) -> None:
        super().__init__("all_on", weight, aggregation, temperature, tail_fraction)
        _validate_positive("relative_change", relative_change)
        _validate_positive("baseline_floor", baseline_floor)
        self.relative_change = relative_change
        self.baseline_floor = baseline_floor

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return aggregated, target-gap-normalized shortfall."""
        self._validate_predictions(predictions)
        baseline = self.baseline.index_select(1, self.on_target_indices)
        on_predictions = predictions.index_select(1, self.on_target_indices)
        scale = self.relative_change * baseline.abs().clamp_min(self.baseline_floor)
        attainment = (on_predictions - baseline) / scale
        return self._aggregate(torch.relu(1 - attainment))


class QuietOff(_AggregatedComponent):
    """Penalize off-target log signal above a baseline-relative allowance."""

    def __init__(
        self,
        weight: float = 1.0,
        max_fraction: float = 0.1,
        aggregation: str = "mean",
        baseline_floor: float = 1e-4,
        temperature: float = 0.1,
        tail_fraction: float = 0.25,
    ) -> None:
        super().__init__("quiet_off", weight, aggregation, temperature, tail_fraction)
        if not math.isfinite(max_fraction) or not 0 <= max_fraction < 1:
            _raise_value_error("max_fraction must be in [0, 1)")
        _validate_positive("baseline_floor", baseline_floor)
        self.max_fraction = max_fraction
        self.baseline_floor = baseline_floor

    def prepare(
        self,
        baseline: torch.Tensor,
        on_target_indices: torch.Tensor,
        off_target_indices: torch.Tensor,
    ) -> None:
        """Freeze stage context and require at least one off-target output."""
        super().prepare(baseline, on_target_indices, off_target_indices)
        if off_target_indices.numel() == 0:
            _raise_value_error("QuietOff requires at least one off-target output")

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return normalized excess above the allowed off-target fraction."""
        self._validate_predictions(predictions)
        baseline = self.baseline.index_select(1, self.off_target_indices).clamp_min(0)
        off_predictions = predictions.index_select(1, self.off_target_indices).clamp_min(0)
        baseline_log = torch.log1p(baseline)
        remaining_fraction = torch.log1p(off_predictions) / baseline_log.clamp_min(self.baseline_floor)
        excess = torch.relu((remaining_fraction - self.max_fraction) / (1 - self.max_fraction))
        return self._aggregate(excess)


class MinGap(ObjectiveComponent):
    """Penalize a small log-signal gap between weakest on and strongest off target."""

    def __init__(
        self,
        minimum_gap: float,
        weight: float = 1.0,
        gap_scale: float | None = None,
        baseline_floor: float = 1e-4,
    ) -> None:
        super().__init__(name="min_gap", weight=weight)
        if not math.isfinite(minimum_gap):
            _raise_value_error("minimum_gap must be finite")
        if gap_scale is not None:
            _validate_positive("gap_scale", gap_scale)
        _validate_positive("baseline_floor", baseline_floor)
        self.minimum_gap = minimum_gap
        self.gap_scale = gap_scale
        self.baseline_floor = baseline_floor
        self.register_buffer("_prepared_gap_scale", torch.empty(0), persistent=False)

    def prepare(
        self,
        baseline: torch.Tensor,
        on_target_indices: torch.Tensor,
        off_target_indices: torch.Tensor,
    ) -> None:
        """Freeze the explicit or baseline-derived gap normalization scale."""
        super().prepare(baseline, on_target_indices, off_target_indices)
        if off_target_indices.numel() == 0:
            _raise_value_error("MinGap requires at least one off-target output")
        if self.gap_scale is not None:
            scale = baseline.new_tensor(self.gap_scale)
        else:
            baseline_gap = self._log_gap(baseline).squeeze(0)
            scale = (baseline_gap - self.minimum_gap).abs().clamp_min(self.baseline_floor)
        self._prepared_gap_scale = scale.detach().clone()

    def _log_gap(self, predictions: torch.Tensor) -> torch.Tensor:
        on_signal = torch.log1p(predictions.index_select(1, self.on_target_indices).clamp_min(0))
        off_signal = torch.log1p(predictions.index_select(1, self.off_target_indices).clamp_min(0))
        return on_signal.min(dim=-1).values - off_signal.max(dim=-1).values

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return target-gap-normalized minimum-gap shortfall."""
        self._validate_predictions(predictions)
        shortfall = torch.relu(self.minimum_gap - self._log_gap(predictions))
        return shortfall / self._prepared_gap_scale


class WeightedCompositeObjective(torch.nn.Module):
    """Combine pluggable, dimensionless objective components by relative weight."""

    def __init__(self, components: Sequence[ObjectiveComponent]) -> None:
        super().__init__()
        if not components:
            _raise_value_error("components must contain at least one objective component")
        names = [component.name for component in components]
        if len(set(names)) != len(names):
            _raise_value_error("objective component names must be unique")
        if not any(component.weight > 0 for component in components):
            _raise_value_error("at least one objective component weight must be positive")
        self.components = torch.nn.ModuleList(components)
        self.register_buffer("_baseline", torch.empty(0), persistent=False)
        self.register_buffer("_on_target_indices", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_off_target_indices", torch.empty(0, dtype=torch.long), persistent=False)

    def _iter_components(self) -> Iterator[ObjectiveComponent]:
        for component in self.components:
            yield cast(ObjectiveComponent, component)

    def prepare(self, baseline: torch.Tensor, on_target_indices: Sequence[int]) -> None:
        """Freeze stage-start predictions and prepare every component.

        Args:
            baseline: Stage-start predictions shaped ``(1, C)``.
            on_target_indices: Unique output indices to activate; remaining
                outputs are treated as off-targets.
        """
        if baseline.ndim != 2 or baseline.shape[0] != 1:
            _raise_value_error(f"baseline must have shape (1, C), got {tuple(baseline.shape)}")
        indices = [int(index) for index in on_target_indices]
        if not indices:
            _raise_value_error("on_target_indices must contain at least one target")
        if len(set(indices)) != len(indices):
            _raise_value_error("on_target_indices must be unique")
        if min(indices) < 0 or max(indices) >= baseline.shape[1]:
            _raise_value_error(f"on_target_indices must be within [0, {baseline.shape[1] - 1}], got {indices}")

        device = baseline.device
        on_indices = torch.tensor(indices, dtype=torch.long, device=device)
        on_mask = torch.zeros(baseline.shape[1], dtype=torch.bool, device=device)
        on_mask[on_indices] = True
        off_indices = torch.arange(baseline.shape[1], device=device)[~on_mask]
        self._baseline = baseline.detach().clone()
        self._on_target_indices = on_indices
        self._off_target_indices = off_indices
        for component in self._iter_components():
            if component.weight > 0:
                component.prepare(self._baseline, on_indices, off_indices)

    def component_per_sequence_losses(self, predictions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return unweighted component losses, each shaped ``(B,)``."""
        if self._baseline.numel() == 0:
            _raise_value_error("prepare() must be called before evaluating the objective")
        if predictions.ndim != 2 or predictions.shape[1] != self._baseline.shape[1]:
            _raise_value_error(
                f"predictions must have shape (B, {self._baseline.shape[1]}), got {tuple(predictions.shape)}"
            )
        losses = {
            component.name: component.per_sequence_loss(predictions)
            for component in self._iter_components()
            if component.weight > 0
        }
        for name, loss in losses.items():
            if loss.shape != (predictions.shape[0],):
                _raise_value_error(f"component {name!r} must return shape (B,), got {tuple(loss.shape)}")
        return losses

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return the weighted-mean output loss for each sequence."""
        losses = self.component_per_sequence_losses(predictions)
        active_components = [component for component in self._iter_components() if component.weight > 0]
        total_weight = sum(component.weight for component in active_components)
        weighted_losses = [component.weight * losses[component.name] for component in active_components]
        return torch.stack(weighted_losses, dim=0).sum(dim=0) / total_weight

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """Return mean composite loss across sequences as a differentiable scalar."""
        return self.per_sequence_loss(predictions).mean()
