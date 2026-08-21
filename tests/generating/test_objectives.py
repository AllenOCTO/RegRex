"""Tests for scale-aware generation target objectives."""

import pytest
import torch

from regrex.generating.objectives import CompositeTargetObjective, TargetObjective


class TestTargetPreparation:
    def test_fixed_targets_are_preserved(self) -> None:
        objective = TargetObjective(goal_mode="fixed")
        baseline = torch.tensor([[1.0, 2.0]])
        targets = torch.tensor([[3.0, 4.0]])

        prepared = objective.prepare_targets(baseline, targets)

        torch.testing.assert_close(prepared, targets)
        assert prepared.data_ptr() != targets.data_ptr()

    def test_relative_targets_derive_from_model_baseline(self) -> None:
        objective = TargetObjective(goal_mode="relative", relative_change=0.5)
        baseline = torch.tensor([[2.0, 4.0]])

        prepared = objective.prepare_targets(baseline)

        torch.testing.assert_close(prepared, torch.tensor([[3.0, 6.0]]))

    def test_relative_decrease_uses_model_baseline(self) -> None:
        objective = TargetObjective(goal_mode="relative", relative_change=0.25, direction="decrease")
        baseline = torch.tensor([[4.0, 8.0]])

        prepared = objective.prepare_targets(baseline)

        torch.testing.assert_close(prepared, torch.tensor([[3.0, 6.0]]))

    def test_maximize_requires_no_configured_values(self) -> None:
        objective = TargetObjective(goal_mode="maximize")
        baseline = torch.tensor([[0.5, 2.0]])

        prepared = objective.prepare_targets(baseline)

        torch.testing.assert_close(prepared, baseline)


class TestTargetNormalization:
    def test_target_gap_makes_different_scales_comparable(self) -> None:
        objective = TargetObjective(
            goal_mode="fixed",
            loss="threshold",
            normalization="target_gap",
        )
        targets = objective.prepare_targets(
            baseline=torch.tensor([[1.0, 10.0]]),
            configured_targets=torch.tensor([[2.0, 20.0]]),
        )

        losses = objective.per_target_loss(torch.tensor([[1.5, 15.0]]), targets)

        torch.testing.assert_close(losses, torch.tensor([[0.5, 0.5]]))

    def test_nonzero_small_goal_reaches_full_attainment(self) -> None:
        objective = TargetObjective(goal_mode="relative", relative_change=0.5)
        targets = objective.prepare_targets(torch.zeros(1, 1))

        attainment = objective.per_target_attainment(targets, targets)
        loss = objective.per_target_loss(targets, targets)

        torch.testing.assert_close(attainment, torch.ones(1, 1))
        torch.testing.assert_close(loss, torch.zeros(1, 1))

    def test_threshold_does_not_penalize_overshoot(self) -> None:
        objective = TargetObjective(goal_mode="fixed", loss="threshold")
        targets = objective.prepare_targets(
            baseline=torch.tensor([[1.0, 4.0]]),
            configured_targets=torch.tensor([[2.0, 2.0]]),
        )

        losses = objective.per_target_loss(torch.tensor([[3.0, 1.0]]), targets)

        torch.testing.assert_close(losses, torch.zeros(1, 2))

    def test_maximize_log_gain_preserves_gradients(self) -> None:
        objective = TargetObjective(goal_mode="maximize", normalization="log1p")
        targets = objective.prepare_targets(torch.tensor([[1.0, 3.0]]))
        predictions = torch.tensor([[2.0, 5.0]], requires_grad=True)

        loss = objective(predictions, targets)
        loss.backward()

        assert predictions.grad is not None
        assert torch.all(predictions.grad < 0)


class TestTargetAggregation:
    def test_smoothmax_is_invariant_to_duplicate_equal_targets(self) -> None:
        one_target = TargetObjective(aggregation="smoothmax", temperature=0.2)
        one_goal = one_target.prepare_targets(torch.tensor([[0.0]]), torch.tensor([[1.0]]))
        duplicated = TargetObjective(aggregation="smoothmax", temperature=0.2)
        duplicated_goals = duplicated.prepare_targets(
            torch.tensor([[0.0, 0.0, 0.0]]),
            torch.tensor([[1.0, 1.0, 1.0]]),
        )

        one_loss = one_target.per_sequence_loss(torch.tensor([[0.25]]), one_goal)
        duplicated_loss = duplicated.per_sequence_loss(
            torch.tensor([[0.25, 0.25, 0.25]]),
            duplicated_goals,
        )

        torch.testing.assert_close(one_loss, duplicated_loss)

    def test_cvar_uses_worst_target_fraction(self) -> None:
        objective = TargetObjective(
            goal_mode="maximize",
            aggregation="cvar",
            normalization="none",
            tail_fraction=0.5,
        )
        targets = objective.prepare_targets(torch.zeros(1, 4))

        loss = objective.per_sequence_loss(torch.tensor([[-1.0, -4.0, -2.0, -3.0]]), targets)

        torch.testing.assert_close(loss, torch.tensor([3.5]))

    def test_max_uses_weakest_target(self) -> None:
        objective = TargetObjective(aggregation="max")
        targets = objective.prepare_targets(
            torch.zeros(1, 3),
            torch.ones(1, 3),
        )

        loss = objective.per_sequence_loss(torch.tensor([[0.8, 0.2, 0.5]]), targets)

        torch.testing.assert_close(loss, torch.tensor([0.8]))


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("goal_mode", "unknown"),
        ("aggregation", "median"),
        ("normalization", "zscore"),
        ("direction", "both"),
    ],
)
def test_invalid_choices_raise(keyword: str, value: str) -> None:
    with pytest.raises(ValueError, match=keyword):
        TargetObjective(**{keyword: value})


def test_generate_config_composes_generation_objective_preset() -> None:
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=[
                "generation_objective@generator.ledidi_params.output_loss=maximize_cvar",
            ],
        )

    objective = cfg.generator.ledidi_params.output_loss
    assert objective._target_ == "regrex.generating.objectives.TargetObjective"
    assert objective.goal_mode == "maximize"
    assert objective.aggregation == "cvar"


class TestCompositeTargetObjective:
    def test_components_are_scale_normalized_and_weighted(self) -> None:
        objective = CompositeTargetObjective(
            all_targets_on_weight=2.0,
            target_strength_weight=3.0,
            off_targets_off_weight=4.0,
            on_relative_change=1.0,
            off_target_max_fraction=0.0,
            all_targets_on_aggregation="mean",
        )
        targets = objective.prepare_targets(
            torch.tensor([[1.0, 10.0, 3.0]]),
            on_target_indices=[0, 1],
        )
        predictions = torch.tensor([[1.5, 15.0, 0.0]], requires_grad=True)

        components = objective.component_per_sequence_losses(predictions, targets)
        loss = objective(predictions, targets)

        torch.testing.assert_close(components["all_targets_on"], torch.tensor([0.5]))
        torch.testing.assert_close(components["off_targets_off"], torch.tensor([0.0]))
        expected_strength = -(torch.log1p(torch.tensor([1.5, 15.0])) - torch.log1p(torch.tensor([1.0, 10.0]))).mean()
        torch.testing.assert_close(components["target_strength"], expected_strength.unsqueeze(0))
        torch.testing.assert_close(loss, (2 * components["all_targets_on"] + 3 * components["target_strength"]).mean())

        loss.backward()
        assert predictions.grad is not None

    def test_all_targets_on_component_uses_weakest_target(self) -> None:
        objective = CompositeTargetObjective(
            target_strength_weight=0.0,
            off_targets_off_weight=0.0,
            all_targets_on_aggregation="max",
        )
        targets = objective.prepare_targets(torch.tensor([[1.0, 10.0]]), on_target_indices=[0, 1])

        components = objective.component_per_sequence_losses(torch.tensor([[2.0, 15.0]]), targets)

        torch.testing.assert_close(components["all_targets_on"], torch.tensor([0.5]))

    def test_off_target_component_rewards_suppression_below_allowed_fraction(self) -> None:
        objective = CompositeTargetObjective(
            all_targets_on_weight=0.0,
            target_strength_weight=0.0,
            off_targets_off_weight=1.0,
            off_target_max_fraction=0.25,
        )
        baseline = torch.tensor([[2.0, 8.0]])
        targets = objective.prepare_targets(baseline, on_target_indices=[0])
        allowed_signal = torch.expm1(0.25 * torch.log1p(baseline[:, 1:]))
        predictions = torch.cat([baseline[:, :1], allowed_signal], dim=1)

        components = objective.component_per_sequence_losses(predictions, targets)

        torch.testing.assert_close(components["off_targets_off"], torch.zeros(1), atol=1e-6, rtol=0)

    def test_reporting_thresholds_match_objective_goals_without_changing_scores(self) -> None:
        objective = CompositeTargetObjective(
            on_relative_change=1.0,
            off_target_max_fraction=0.25,
            all_targets_on_aggregation="mean",
            off_targets_off_aggregation="mean",
        )
        baseline = torch.tensor([[2.0, 8.0, 3.0]])
        targets = objective.prepare_targets(baseline, on_target_indices=[0, 2])
        predictions = torch.tensor([[3.0, 1.0, 5.0]])
        loss_before = objective(predictions, targets)
        attainment_before = objective.per_target_attainment(predictions, targets)

        thresholds = objective.objective_thresholds()

        expected = torch.tensor(
            [
                [
                    4.0,
                    torch.expm1(0.25 * torch.log1p(torch.tensor(8.0))).item(),
                    6.0,
                ]
            ]
        )
        torch.testing.assert_close(thresholds, expected)
        torch.testing.assert_close(objective(predictions, targets), loss_before)
        torch.testing.assert_close(objective.per_target_attainment(predictions, targets), attainment_before)

    def test_per_target_attainment_preserves_oracle_order(self) -> None:
        objective = CompositeTargetObjective(off_target_max_fraction=0.0)
        targets = objective.prepare_targets(torch.tensor([[1.0, 3.0, 2.0]]), on_target_indices=[0, 2])

        attainment = objective.per_target_attainment(torch.tensor([[2.0, 0.0, 3.0]]), targets)

        torch.testing.assert_close(attainment, torch.tensor([[1.0, 1.0, 0.5]]))

    def test_positive_off_target_weight_requires_off_target_outputs(self) -> None:
        objective = CompositeTargetObjective()

        with pytest.raises(ValueError, match="no off-target outputs"):
            objective.prepare_targets(torch.tensor([[1.0, 2.0]]), on_target_indices=[0, 1])


def test_generate_config_composes_composite_objective_preset() -> None:
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    config_dir = str(Path(__file__).parents[2] / "conf")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=[
                "generation_objective@generator.ledidi_params.output_loss=composite_specificity",
            ],
        )

    objective = cfg.generator.ledidi_params.output_loss
    assert objective._target_ == "regrex.generating.objectives.CompositeTargetObjective"
    assert objective.all_targets_on_weight == 1.0
    assert objective.off_targets_off_weight == 1.0
