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
