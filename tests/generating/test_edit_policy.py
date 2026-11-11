"""Tests for optimizer-neutral edit accounting."""

import pytest
import torch

from regrex.generating.edit_policy import (
    EditAccounting,
    frozen_positions,
    hard_edit_allowance,
    validate_edit_fraction,
    window_from_frozen,
)
from regrex.utils.sequence_encoding import NUM_BASES, ONEHOT_PAD


def _sequence(indices: list[int]) -> torch.Tensor:
    sequence = torch.zeros(1, NUM_BASES, len(indices))
    for position, index in enumerate(indices):
        sequence[0, index, position] = 1
    return sequence


def _sequence_with_padding(indices: list[int | None]) -> torch.Tensor:
    sequence = torch.zeros(1, NUM_BASES, len(indices))
    for position, index in enumerate(indices):
        if index is None:
            sequence[0, :, position] = torch.tensor(ONEHOT_PAD)
        else:
            sequence[0, index, position] = 1
    return sequence


def test_reports_cumulative_and_stage_edits_separately() -> None:
    original = _sequence([0, 0, 0, 0])
    initialization = _sequence([1, 1, 0, 0])
    candidates = torch.cat([_sequence([1, 2, 0, 0]), _sequence([0, 1, 3, 0])])

    diagnostics = EditAccounting(original).diagnostics(initialization, candidates)

    assert diagnostics.cumulative_counts.tolist() == [2, 2]
    assert diagnostics.stage_counts.tolist() == [1, 2]
    torch.testing.assert_close(diagnostics.cumulative_fractions, torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(diagnostics.stage_fractions, torch.tensor([0.25, 0.5]))


def test_accounting_keeps_a_persistent_copy_of_the_original() -> None:
    original = _sequence([0, 0])
    accounting = EditAccounting(original)
    original[0, 0, 0] = 0
    original[0, 1, 0] = 1

    assert accounting.edit_counts(_sequence([0, 0])).tolist() == [0]


def test_budget_is_always_measured_against_original_reference() -> None:
    original = _sequence([0, 0, 0, 0])
    initialization = _sequence([1, 1, 0, 0])
    candidates = torch.cat([initialization, _sequence([1, 1, 2, 0])])
    accounting = EditAccounting(original)

    filtered, budget = accounting.apply_hard_budget(candidates, 0.5)

    assert budget is not None
    assert budget.candidate_counts.tolist() == [2]
    assert budget.feasible.tolist() == [True]
    assert budget.retained_indices.tolist() == [0]
    torch.testing.assert_close(filtered, initialization)


def test_hard_budget_floors_allowance_and_preserves_candidate_order() -> None:
    original = _sequence([0] * 9)
    candidates = torch.cat(
        [
            _sequence([1, 0, 0, 0, 0, 0, 0, 0, 0]),
            _sequence([1, 1, 0, 0, 0, 0, 0, 0, 0]),
            _sequence([0] * 9),
        ]
    )

    filtered, budget = EditAccounting(original).apply_hard_budget(candidates, 0.2)

    assert budget is not None
    assert budget.allowance == 1
    assert budget.feasible.tolist() == [True, True]
    assert budget.retained_indices.tolist() == [0, 2]
    assert budget.candidate_counts.tolist() == [1, 0]
    torch.testing.assert_close(filtered, candidates[[0, 2]])


def test_none_budget_leaves_candidates_unmodified() -> None:
    candidates = torch.cat([_sequence([0, 0]), _sequence([1, 0])])

    filtered, budget = EditAccounting(_sequence([0, 0])).apply_hard_budget(candidates, None)

    assert filtered is candidates
    assert budget is None


def test_hard_budget_raises_when_no_candidate_is_feasible() -> None:
    candidates = torch.cat([_sequence([1, 0]), _sequence([1, 1])])

    with pytest.raises(ValueError, match="allowance=0; best observed edit count=1"):
        EditAccounting(_sequence([0, 0])).apply_hard_budget(candidates, 0.25)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.1"])
def test_fraction_validation_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match="finite number in \\[0, 1\\]"):
        validate_edit_fraction(value)


def test_decimal_fraction_produces_expected_floor() -> None:
    assert hard_edit_allowance(0.1, 10) == 1
    assert hard_edit_allowance(0.1, 9) == 0


def test_reference_and_initialization_require_matching_padding_masks() -> None:
    original = _sequence_with_padding([0, 0, None])
    accounting = EditAccounting(original)

    with pytest.raises(ValueError, match="initialization.*valid-position mask"):
        accounting.diagnostics(_sequence([0, 0, 0]), original)


@pytest.mark.parametrize("candidate_base", [0, 2])
def test_canonical_n_to_concrete_base_is_an_edit(candidate_base: int) -> None:
    original = torch.zeros(1, NUM_BASES, 1)

    assert EditAccounting(original).edit_counts(_sequence([candidate_base])).tolist() == [1]


def test_concrete_base_to_canonical_n_is_an_edit() -> None:
    original = _sequence([0])
    candidate = torch.zeros(1, NUM_BASES, 1)

    assert EditAccounting(original).edit_counts(candidate).tolist() == [1]


def test_canonical_n_is_content_for_sampled_ledidi_candidates() -> None:
    original = torch.zeros(1, NUM_BASES, 3)
    original[0, 0, 0] = 1
    original[0, 1, 2] = 1
    candidate = _sequence([1, 2, 1])

    assert EditAccounting(original).edit_counts(candidate).tolist() == [2]


def test_padding_is_excluded_when_candidate_probabilities_sum_to_one() -> None:
    original = _sequence_with_padding([0, None, 0])
    candidate = _sequence([1, 2, 0])

    assert EditAccounting(original).edit_counts(candidate).tolist() == [1]


class TestProjectionWithinBudget:
    """Reverting the least preferred edits is what makes a capped search feasible."""

    def test_the_preferred_edits_are_the_ones_that_survive(self) -> None:
        original = _sequence([0, 0, 0, 0])
        candidates = torch.cat([_sequence([1, 1, 1, 0]), _sequence([2, 0, 0, 2])])
        priority = torch.tensor([[0.1, 0.9, 0.5, 0.0], [0.4, 0.0, 0.0, 0.8]])

        projected = EditAccounting(original).project_within_budget(candidates, 2, priority=priority)

        # Row 0 keeps its two best edits (positions 1 and 2) and reverts position 0;
        # row 1 is already inside the allowance and is left alone.
        torch.testing.assert_close(projected, torch.cat([_sequence([0, 1, 1, 0]), _sequence([2, 0, 0, 2])]))

    def test_equal_preference_keeps_the_earliest_position(self) -> None:
        original = _sequence([0, 0, 0])
        candidates = _sequence([1, 1, 1])

        projected = EditAccounting(original).project_within_budget(candidates, 1, priority=torch.zeros(1, 3))

        torch.testing.assert_close(projected, _sequence([1, 0, 0]))

    def test_a_zero_allowance_returns_the_reference(self) -> None:
        original = _sequence([0, 0, 0])
        candidates = _sequence([1, 2, 3])

        projected = EditAccounting(original).project_within_budget(candidates, 0, priority=torch.rand(1, 3))

        torch.testing.assert_close(projected, original)

    def test_edits_the_projection_may_not_revert_still_spend_the_allowance(self) -> None:
        """Frozen positions hold their value, so the rest of the allowance shrinks."""
        original = _sequence([0, 0, 0, 0])
        candidates = _sequence([1, 1, 1, 1])
        revertible = torch.tensor([False, True, True, True])

        projected = EditAccounting(original).project_within_budget(
            candidates,
            2,
            priority=torch.tensor([[0.0, 0.1, 0.9, 0.5]]),
            revertible=revertible,
        )

        # Position 0 is frozen and keeps its edit, leaving room for one more: the
        # best revertible edit at position 2.
        torch.testing.assert_close(projected, _sequence([1, 0, 1, 0]))

    def test_uncounted_positions_are_neither_counted_nor_reverted(self) -> None:
        original = _sequence_with_padding([0, None, 0])
        candidates = _sequence([1, 2, 1])

        projected = EditAccounting(original).project_within_budget(
            candidates, 1, priority=torch.tensor([[0.9, 0.9, 0.1]])
        )

        assert EditAccounting(original).edit_counts(projected).tolist() == [1]
        # The padded position is not a counted edit, so the projection leaves it.
        torch.testing.assert_close(projected, _sequence([1, 2, 0]))

    def test_the_gradient_still_reaches_every_sampled_position(self) -> None:
        """The optimizer has to keep the signal that proposed a reverted edit."""
        original = _sequence([0, 0, 0])
        candidates = _sequence([1, 1, 1].copy()).requires_grad_(True)

        projected = EditAccounting(original).project_within_budget(
            candidates, 1, priority=torch.tensor([[0.1, 0.2, 0.3]])
        )
        projected.sum().backward()

        torch.testing.assert_close(projected.detach(), _sequence([0, 0, 1]))
        assert candidates.grad is not None
        torch.testing.assert_close(candidates.grad, torch.ones_like(candidates))

    def test_an_allowance_no_projection_can_reach_is_left_to_the_final_check(self) -> None:
        """Frozen edits alone can exceed the cap; only the hard budget may refuse that."""
        original = _sequence([0, 0])
        candidates = _sequence([1, 1])

        projected = EditAccounting(original).project_within_budget(
            candidates,
            0,
            priority=torch.zeros(1, 2),
            revertible=torch.tensor([False, True]),
        )

        assert EditAccounting(original).edit_counts(projected).tolist() == [1]
        with pytest.raises(ValueError, match="No generated candidate"):
            EditAccounting(original).apply_hard_budget(projected, None, max_edits=0)

    @pytest.mark.parametrize("allowance", [-1, 1.0, True, "1"])
    def test_an_allowance_that_is_not_a_count_is_refused(self, allowance: object) -> None:
        with pytest.raises(ValueError, match="allowance must be a nonnegative integer"):
            EditAccounting(_sequence([0])).project_within_budget(_sequence([1]), allowance, priority=torch.zeros(1, 1))

    def test_a_priority_that_does_not_describe_the_candidates_is_refused(self) -> None:
        accounting = EditAccounting(_sequence([0, 0]))
        with pytest.raises(ValueError, match=r"priority must have shape \(1, 2\)"):
            accounting.project_within_budget(_sequence([1, 1]), 1, priority=torch.zeros(1, 3))
        with pytest.raises(ValueError, match="priority must be finite"):
            accounting.project_within_budget(_sequence([1, 1]), 1, priority=torch.tensor([[0.0, float("-inf")]]))

    def test_a_revertible_mask_that_does_not_fit_the_design_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"revertible must be boolean with shape \(2,\)"):
            EditAccounting(_sequence([0, 0])).project_within_budget(
                _sequence([1, 1]),
                1,
                priority=torch.zeros(1, 2),
                revertible=torch.tensor([True, True, True]),
            )


def test_shapes_are_validated() -> None:
    with pytest.raises(ValueError, match=r"shape \(1, 4, L\)"):
        EditAccounting(torch.zeros(2, NUM_BASES, 3))

    accounting = EditAccounting(_sequence([0, 0, 0]))
    with pytest.raises(ValueError, match=r"shape \(B, 4, 3\)"):
        accounting.edit_counts(torch.zeros(1, 3, 3))


class TestDesignWindowGeometry:
    """A design window and the positions it freezes are one statement from either end."""

    def test_the_window_and_its_frozen_complement_round_trip(self):
        assert frozen_positions((2, 5), 8) == [0, 1, 6, 7]
        assert window_from_frozen([0, 1, 6, 7], 8) == (2, 5)

    def test_an_all_editable_design_names_no_window(self):
        assert frozen_positions((0, 7), 8) == []
        assert window_from_frozen([], 8) is None
        assert window_from_frozen(None, 8) is None

    def test_ranges_are_accepted_the_way_a_config_writes_them(self):
        assert window_from_frozen({"ranges": [[0, 1], [6, 7]]}, 8) == (2, 5)

    def test_a_recorded_mask_outside_the_design_names_the_offending_positions(self):
        """The reader and the engine refuse the same mask with the same message."""
        with pytest.raises(ValueError, match=r"out-of-range indices.*\[9\]"):
            window_from_frozen([0, 9], 8)

    @pytest.mark.parametrize("frozen", [[0, 4], list(range(8))])
    def test_a_mask_no_single_window_can_express_is_refused(self, frozen):
        with pytest.raises(ValueError, match="one design_window"):
            window_from_frozen(frozen, 8)
