"""Tests for composable generation objectives."""

import math

import pytest
import torch

from regrex.generating.objectives import (
    AllOn,
    MeanOnStrength,
    MinGap,
    ObjectiveComponent,
    QuietOff,
    WeightedCompositeObjective,
)


class _BespokeSquaredOnGain(ObjectiveComponent):
    def __init__(self, weight: float = 1.0) -> None:
        super().__init__(name="bespoke_squared_on_gain", weight=weight)

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        self._validate_predictions(predictions)
        baseline = self.baseline.index_select(1, self.on_target_indices)
        on_predictions = predictions.index_select(1, self.on_target_indices)
        return -torch.square(on_predictions - baseline).mean(dim=-1)


def test_composite_weights_dimensionless_components_and_preserves_gradients() -> None:
    objective = WeightedCompositeObjective(
        [
            AllOn(weight=2.0, aggregation="mean"),
            MeanOnStrength(weight=3.0),
            QuietOff(weight=4.0, max_fraction=0.0),
        ]
    )
    objective.prepare(torch.tensor([[1.0, 10.0, 3.0]]), on_target_indices=[0, 1])
    predictions = torch.tensor([[1.5, 15.0, 0.0]], requires_grad=True)

    components = objective.component_per_sequence_losses(predictions)
    loss = objective(predictions)

    torch.testing.assert_close(components["all_on"], torch.tensor([0.5]))
    torch.testing.assert_close(components["quiet_off"], torch.zeros(1))
    expected_strength = -(torch.log1p(torch.tensor([1.5, 15.0])) - torch.log1p(torch.tensor([1.0, 10.0]))).mean()
    torch.testing.assert_close(components["mean_on_strength"], expected_strength.unsqueeze(0))
    expected = (2 * components["all_on"] + 3 * components["mean_on_strength"] + 4 * components["quiet_off"]) / 9
    torch.testing.assert_close(loss, expected.mean())

    loss.backward()
    assert predictions.grad is not None


def test_all_on_uses_weakest_target_by_default() -> None:
    objective = WeightedCompositeObjective([AllOn()])
    objective.prepare(torch.tensor([[1.0, 10.0]]), on_target_indices=[0, 1])

    losses = objective.component_per_sequence_losses(torch.tensor([[2.0, 15.0]]))

    torch.testing.assert_close(losses["all_on"], torch.tensor([0.5]))


def test_quiet_off_reaches_zero_at_allowed_log_signal_fraction() -> None:
    objective = WeightedCompositeObjective([QuietOff(max_fraction=0.25)])
    baseline = torch.tensor([[2.0, 8.0]])
    objective.prepare(baseline, on_target_indices=[0])
    allowed_signal = torch.expm1(0.25 * torch.log1p(baseline[:, 1:]))
    predictions = torch.cat([baseline[:, :1], allowed_signal], dim=1)

    losses = objective.component_per_sequence_losses(predictions)

    torch.testing.assert_close(losses["quiet_off"], torch.zeros(1), atol=1e-6, rtol=0)


def test_min_gap_freezes_baseline_derived_scale() -> None:
    objective = WeightedCompositeObjective([MinGap(minimum_gap=1.0)])
    baseline = torch.tensor([[2.0, 1.0]])
    objective.prepare(baseline, on_target_indices=[0])

    baseline_loss = objective.per_sequence_loss(baseline)
    improved_loss = objective.per_sequence_loss(torch.tensor([[4.0, 1.0]]))

    torch.testing.assert_close(baseline_loss, torch.ones(1))
    assert improved_loss.item() < baseline_loss.item()


def test_bespoke_component_composes_without_composite_changes() -> None:
    objective = WeightedCompositeObjective([_BespokeSquaredOnGain()])
    objective.prepare(torch.tensor([[1.0, 4.0]]), on_target_indices=[0])

    loss = objective(torch.tensor([[3.0, 4.0]]))

    torch.testing.assert_close(loss, torch.tensor(-4.0))


def test_zero_weight_component_is_disabled() -> None:
    objective = WeightedCompositeObjective([AllOn(), QuietOff(weight=0.0)])
    objective.prepare(torch.tensor([[1.0]]), on_target_indices=[0])

    losses = objective.component_per_sequence_losses(torch.tensor([[2.0]]))

    assert set(losses) == {"all_on"}


@pytest.mark.parametrize("aggregation", ["smoothmax", "cvar"])
def test_tail_aggregations_are_numerical_and_differentiable(aggregation: str) -> None:
    objective = WeightedCompositeObjective([AllOn(aggregation=aggregation, temperature=0.5, tail_fraction=0.5)])
    objective.prepare(torch.ones(1, 4), on_target_indices=[0, 1, 2, 3])
    predictions = torch.tensor([[2.0, 1.5, 1.0, 0.5]], requires_grad=True)

    loss = objective(predictions)

    shortfalls = torch.tensor([0.0, 0.5, 1.0, 1.5])
    expected = (
        0.5 * (torch.logsumexp(shortfalls / 0.5, dim=0) - math.log(4))
        if aggregation == "smoothmax"
        else torch.tensor(1.25)
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert predictions.grad is not None
